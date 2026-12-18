"""Depthwise causal convolution over packed or independent requests."""

import sys
from pathlib import Path

import triton
import triton.language as tl
from ninetoothed.backends.materializers.triton import build_gpu_aot_module

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from target_config import causal_conv_schedule

sys.path.pop(0)


@triton.jit
def _index(ptr, batch, width):
    if width == 8:
        return tl.load(ptr.to(tl.pointer_type(tl.int64)) + batch)
    if width == 4:
        return tl.load(ptr + batch).to(tl.int64)
    return batch.to(tl.int64)


@triton.jit
def _history(state, x, pos, history, sw, xt, valid):
    if pos < history:
        sample = tl.load(state + pos * sw, valid, 0.0)
    else:
        sample = tl.load(x + (pos - history) * xt, valid, 0.0)
    return sample


@triton.jit
def _causal_conv(
    X,
    Weight,
    State,
    Bias,
    Cu,
    Read,
    Write,
    Out,
    Final,
    xb,
    xt,
    xc,
    wc,
    ww,
    sb,
    sc,
    sw,
    bc,
    ob,
    ot,
    oc,
    fb,
    fc,
    fw,
    tokens,
    channels,
    width,
    pool,
    has_bias,
    cu_width,
    read_width,
    write_width,
    BLOCK: tl.constexpr,
    VECTOR: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start = tl.full((), 0, tl.int64)
    end = tokens
    if cu_width != 0:
        start = _index(Cu, b, cu_width)
        end = _index(Cu, b + 1, cu_width)
    src = _index(Read, b, read_width)
    dst = _index(Write, b, write_width)
    if (start < 0) | (end < start) | (end > tokens) | (src < 0) | (src >= pool):
        return
    if (write_width != 0) & ((dst < 0) | (dst >= pool)):
        return
    row = tl.where(cu_width != 0, 0, b)
    valid = c < channels
    state = State + src * sb + c * sc
    weight = Weight + c * wc
    final = Final + dst * fb + c * fc
    bias = tl.zeros((BLOCK,), tl.float32)
    if has_bias != 0:
        bias = tl.load(Bias + c * bc, valid, 0.0).to(tl.float32)

    # One program owns a channel tile until commit, even for an in-place
    # update. Keep the four taps and rolling history live across tokens.
    if VECTOR:
        x = X + row * xb + start * xt + c
        y = Out + row * ob + start * ot + c
        oldest = tl.load(state, valid, 0.0)
        middle = tl.load(state + sw, valid, 0.0)
        latest = tl.load(state + 2 * sw, valid, 0.0)
        w0 = tl.load(weight, valid, 0.0).to(tl.float32)
        w1 = tl.load(weight + ww, valid, 0.0).to(tl.float32)
        w2 = tl.load(weight + 2 * ww, valid, 0.0).to(tl.float32)
        w3 = tl.load(weight + 3 * ww, valid, 0.0).to(tl.float32)
        for t in range(end - start):
            value = tl.load(x + t * xt, valid, 0.0)
            acc = oldest.to(tl.float32) * w0 + middle.to(tl.float32) * w1
            acc += latest.to(tl.float32) * w2
            acc += value.to(tl.float32) * w3
            tl.store(y + t * ot, acc + bias, valid)
            oldest, middle, latest = middle, latest, value
        tl.store(final, oldest, valid)
        tl.store(final + fw, middle, valid)
        tl.store(final + 2 * fw, latest, valid)
    else:
        x = X + row * xb + start * xt + c * xc
        y = Out + row * ob + start * ot + c * oc
        history = width - 1
        for t in range(end - start):
            acc = tl.zeros((BLOCK,), tl.float32)
            for tap in range(width):
                v = _history(state, x, t + tap, history, sw, xt, valid)
                w = tl.load(weight + tap * ww, valid, 0.0)
                acc += v.to(tl.float32) * w.to(tl.float32)
            tl.store(y + t * ot, acc + bias, valid)
        # Ascending order preserves unread samples for short sequences.
        for tap in range(history):
            tail = _history(state, x, end - start + tap, history, sw, xt, valid)
            tl.store(final + tap * fw, tail, valid)


_OP = "causal_conv1d"
_DECL = """extern "C" int launch_infini_ops_ninetoothed_causal_conv1d(
    void* stream, CausalConvArgs args, int dtype, int batch, bool vectorized)"""
_HEADER = (
    """#pragma once
#include <cstdint>

struct CausalConvArgs {
  void *x, *weight, *state, *bias, *cu, *read, *write, *out, *final_state;
  int64_t xb, xt, xc, wc, ww, sb, sc, sw, bc, ob, ot, oc, fb, fc, fw;
  int64_t tokens, channels, width, pool;
  int32_t has_bias, cu_width, read_width, write_width;
};
"""
    + _DECL
    + ";\n"
)


def _variants(block, warps):
    for dtype, ptr in ((8, "*fp16"), (9, "*bf16"), (10, "*fp32")):
        for vector in (True, False):
            args = (
                [ptr] * 4
                + ["*i32"] * 3
                + [ptr] * 2
                + ["i64"] * 19
                + ["i32"] * 4
                + ["constexpr"] * 2
            )
            aligned = ("X", "Out", "xb", "xt", "ob", "ot", "channels")
            yield {
                "signature": dict(zip(_causal_conv.arg_names, args, strict=True)),
                "constants": {"BLOCK": block, "VECTOR": vector},
                "dispatch_cond": f"dtype == {dtype} && vectorized == {int(vector)}",
                "divisible_by_16": aligned if vector else (),
                "num_warps": warps,
                "num_stages": 1,
            }


def build(output_dir):
    block, warps = causal_conv_schedule()
    launch = (
        _DECL
        + """
{{
  int variant_idx = -1;
{dispatch_cases}
  if (variant_idx < 0) return -1;
  void* params[] = {{
    &args.x, &args.weight, &args.state, &args.bias, &args.cu,
    &args.read, &args.write, &args.out, &args.final_state,
    &args.xb, &args.xt, &args.xc, &args.wc, &args.ww,
    &args.sb, &args.sc, &args.sw, &args.bc,
    &args.ob, &args.ot, &args.oc, &args.fb, &args.fc, &args.fw,
    &args.tokens, &args.channels, &args.width, &args.pool,
    &args.has_bias, &args.cu_width, &args.read_width, &args.write_width,
  }};
  constexpr int block = {block};
  return LaunchVariant(variant_idx, stream, batch,
                       (args.channels + block - 1) / block, 1,
                       params, sizeof(params) / sizeof(params[0]));
}}"""
    )
    build_gpu_aot_module(
        output_dir=output_dir,
        op_name=_OP,
        header_code=_HEADER
        + f"inline constexpr int kCausalConvChannelBlock = {block};\n",
        stub_cpp_code=f'#include "{_OP}/infini_ops_ninetoothed_{_OP}.h"\n'
        + _DECL
        + " { return -1; }\n",
        kernel_fn=_causal_conv,
        variants=list(_variants(block, warps)),
        launch_fn_code=launch.replace("{block}", str(block)),
    )
