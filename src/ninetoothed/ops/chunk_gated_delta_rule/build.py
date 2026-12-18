"""Chunkwise WY prefill. The state tile is [key, value] internally."""

import sys
from pathlib import Path

import triton
import triton.language as tl
from ninetoothed.backends.materializers.triton import build_gpu_aot_module

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from target_config import chunk_delta_schedule

sys.path.pop(0)


@triton.jit
def _index(ptr, batch, width):
    if width == 8:
        return tl.load(ptr.to(tl.pointer_type(tl.int64)) + batch)
    if width == 4:
        return tl.load(ptr + batch).to(tl.int64)
    return batch.to(tl.int64)


@triton.jit
def _solve(lower, rhs):
    # L is strictly lower triangular: L^32 = 0. Applying (I + L)^-1
    # by repeated squaring avoids a sequential forward solve per row.
    power = -lower
    result = rhs
    for i in tl.static_range(5):
        result = tl.dot(power, result, result, input_precision="ieee")
        if i < 4:
            power = tl.dot(power, power, input_precision="ieee")
    return result


@triton.jit
def _chunk_wy(
    Q,
    K,
    V,
    G,
    Beta,
    Initial,
    Cu,
    Read,
    Write,
    Out,
    Final,
    qb,
    qt,
    qh,
    kb,
    kt,
    kh,
    vb,
    vt,
    vh,
    gb,
    gt,
    gh,
    bb,
    bt,
    bh,
    sb,
    sh,
    sv,
    sk,
    ob,
    ot,
    oh,
    fb,
    fh,
    fv,
    fk,
    tokens,
    pool,
    ratio,
    cu_width,
    read_width,
    write_width,
    norm,
    D: tl.constexpr,
    BV: tl.constexpr,
    C: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    hk = h // ratio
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
    d = tl.arange(0, D)
    j = tl.program_id(2) * BV + tl.arange(0, BV)
    state = tl.load(Initial + src * sb + h * sh + d[:, None] * sk + j[None, :] * sv).to(
        tl.float32
    )
    # Block forward substitution on two panels keeps the C=64 WY solve
    # within shared-memory limits. The first panel updates the on-chip
    # state consumed by the second (equivalent to the off-diagonal block).
    P: tl.constexpr = C // 2
    r = tl.arange(0, P)
    for chunk in range(start, end, C):
        for first in range(chunk, tl.minimum(chunk + C, end), P):
            t = first + r
            valid = t < end
            q = tl.load(
                Q + row * qb + hk * qh + t[:, None] * qt + d[None, :],
                valid[:, None],
                0.0,
            ).to(tl.float32)
            k = tl.load(
                K + row * kb + hk * kh + t[:, None] * kt + d[None, :],
                valid[:, None],
                0.0,
            ).to(tl.float32)
            v = tl.load(
                V + row * vb + h * vh + t[:, None] * vt + j[None, :],
                valid[:, None],
                0.0,
            ).to(tl.float32)
            g = tl.load(G + row * gb + h * gh + t * gt, valid, 0.0).to(tl.float32)
            beta = tl.load(Beta + row * bb + h * bh + t * bt, valid, 0.0).to(tl.float32)
            if norm != 0:
                q = q * tl.rsqrt(tl.sum(q * q, 1) + 1.0e-6)[:, None]
                k = k * tl.rsqrt(tl.sum(k * k, 1) + 1.0e-6)[:, None]
            q = q * (D**-0.5)
            prefix = tl.cumsum(g, 0)
            decay = tl.exp(prefix)
            distance = prefix[:, None] - prefix[None, :]
            # Mask before exponentiation. Upper entries may overflow otherwise.
            causal = tl.exp(tl.where(r[:, None] >= r[None, :], distance, -float("inf")))
            gram = tl.dot(k, tl.trans(k), input_precision="ieee")
            lower = tl.where(
                r[:, None] > r[None, :], gram * causal * beta[:, None], 0.0
            )
            rhs = (
                v - decay[:, None] * tl.dot(k, state, input_precision="ieee")
            ) * beta[:, None]
            update = _solve(lower, rhs)
            scores = tl.dot(q, tl.trans(k), input_precision="ieee") * causal
            base = decay[:, None] * tl.dot(q, state, input_precision="ieee")
            output = tl.dot(scores, update, base, input_precision="ieee")
            tl.store(
                Out + row * ob + h * oh + t[:, None] * ot + j[None, :],
                output,
                valid[:, None],
            )
            total = tl.sum(tl.where(r == P - 1, prefix, 0.0), 0)
            tail = tl.exp(total - prefix)[:, None] * update
            state = tl.dot(
                tl.trans(k), tail, tl.exp(total) * state, input_precision="ieee"
            )
    tl.store(Final + dst * fb + h * fh + d[:, None] * fk + j[None, :] * fv, state)


_TYPES = {8: "*fp16", 9: "*bf16", 10: "*fp32"}
_OP = "chunk_gated_delta_rule"
_LAUNCH = f"launch_infini_ops_ninetoothed_{_OP}"
_SIGNATURE = f"""int {_LAUNCH}(
    void* stream, ChunkDeltaArgs args, int data, int gate,
    int batch, int heads, int dim)"""
_HEADER = (
    """#pragma once
#include <cstdint>

// All arguments are passed by value to the kernel. No device metadata upload.
struct ChunkDeltaArgs {
  void *q, *k, *v, *g, *beta, *initial, *cu, *read, *write, *out, *final_state;
  int64_t q_stride[3], k_stride[3], v_stride[3], g_stride[3], beta_stride[3];
  int64_t initial_stride[4], out_stride[3], final_stride[4];
  int64_t tokens, pool;
  int32_t group_size, cu_width, read_width, write_width, norm;
};
"""
    + 'extern "C" '
    + _SIGNATURE
    + ";\n"
)


def _variants():
    # Keep independent gate types: e.g. BF16 activations with FP32 gates.
    warps, tile = chunk_delta_schedule()
    for data, data_ptr in _TYPES.items():
        for gate, gate_ptr in _TYPES.items():
            for dim in (64, 128):
                args = (
                    [data_ptr] * 3
                    + [gate_ptr] * 2
                    + [data_ptr]
                    + ["*i32"] * 3
                    + [data_ptr] * 2
                    + ["i64"] * 28
                    + ["i32"] * 5
                    + ["constexpr"] * 3
                )
                yield {
                    "signature": dict(zip(_chunk_wy.arg_names, args, strict=True)),
                    "constants": {"D": dim, "BV": tile, "C": 64},
                    "dispatch_cond": f"data == {data} && gate == {gate} && dim == {dim}",
                    "num_warps": warps,
                    "num_stages": 1,
                }


def build(output_dir):
    _, tile = chunk_delta_schedule()
    preamble = 'extern "C" ' + _SIGNATURE
    launch = (
        preamble
        + """
{{
  int variant_idx = -1;
{dispatch_cases}
  if (variant_idx < 0) return -1;
  void* params[] = {{
      &args.q, &args.k, &args.v, &args.g, &args.beta, &args.initial,
      &args.cu, &args.read, &args.write, &args.out, &args.final_state,
      {strides},
      &args.tokens, &args.pool, &args.group_size,
      &args.cu_width, &args.read_width, &args.write_width, &args.norm,
  }};
  return LaunchVariant(variant_idx, stream, batch, heads, dim / {tile},
                       params, sizeof(params) / sizeof(params[0]));
}}"""
    )
    strides = ",\n      ".join(
        ", ".join(f"&args.{name}_stride[{i}]" for i in range(rank))
        for name, rank in (
            ("q", 3),
            ("k", 3),
            ("v", 3),
            ("g", 3),
            ("beta", 3),
            ("initial", 4),
            ("out", 3),
            ("final", 4),
        )
    )
    build_gpu_aot_module(
        output_dir=output_dir,
        op_name=_OP,
        header_code=_HEADER,
        stub_cpp_code=f'#include "{_OP}/infini_ops_ninetoothed_{_OP}.h"\n'
        + preamble
        + " { return -1; }\n",
        kernel_fn=_chunk_wy,
        variants=list(_variants()),
        launch_fn_code=launch.replace("{tile}", str(tile)).replace(
            "{strides}", strides
        ),
    )
