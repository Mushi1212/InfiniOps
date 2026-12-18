"""Single-token gated delta update with channel-contiguous state I/O."""

import sys
from pathlib import Path

import triton
import triton.language as tl
from ninetoothed.backends.materializers.triton import build_gpu_aot_module

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from target_config import recurrent_delta_schedule

sys.path.pop(0)


@triton.jit
def _index(ptr, batch, width):
    if width == 8:
        return tl.load(ptr.to(tl.pointer_type(tl.int64)) + batch)
    if width == 4:
        return tl.load(ptr + batch).to(tl.int64)
    return batch.to(tl.int64)


@triton.jit
def _recurrent_delta(
    Q,
    K,
    V,
    G,
    Beta,
    Initial,
    Read,
    Write,
    Out,
    Final,
    qb,
    qh,
    kb,
    kh,
    vb,
    vh,
    gb,
    gh,
    bb,
    bh,
    sb,
    sh,
    sv,
    sk,
    ob,
    oh,
    fb,
    fh,
    fv,
    fk,
    pool,
    ratio,
    read_width,
    write_width,
    norm,
    D: tl.constexpr,
    BV: tl.constexpr,
    VECTOR: tl.constexpr,
):
    batch = tl.program_id(0)
    head = tl.program_id(1)
    hk = head // ratio
    rows = tl.program_id(2) * BV + tl.arange(0, BV)
    cols = tl.arange(0, D)
    out = Out + batch * ob + head * oh + rows
    src = _index(Read, batch, read_width)
    dst = _index(Write, batch, write_width)
    # Preserve the native padding convention. An invalid slot produces
    # zeros and leaves all state rows untouched.
    if (src < 0) | (src >= pool) | ((write_width != 0) & ((dst < 0) | (dst >= pool))):
        tl.store(out, 0.0)
        return

    initial = Initial + src * sb + head * sh + rows[:, None] * sv
    final = Final + dst * fb + head * fh + rows[:, None] * fv
    if VECTOR:
        state = tl.load(initial + cols[None, :]).to(tl.float32)
    else:
        state = tl.load(initial + cols[None, :] * sk).to(tl.float32)
    q = tl.load(Q + batch * qb + hk * qh + cols).to(tl.float32)
    k = tl.load(K + batch * kb + hk * kh + cols).to(tl.float32)
    v = tl.load(V + batch * vb + head * vh + rows).to(tl.float32)
    decay = tl.exp(tl.load(G + batch * gb + head * gh).to(tl.float32))
    beta = tl.load(Beta + batch * bb + head * bh).to(tl.float32)
    # Both reductions are shared by the whole tile of value rows.
    if norm != 0:
        # Reduce the two norms together without a cross-warp barrier.
        norms = tl.sum(tl.join(q * q, k * k), 0)
        inv_q, inv_k = tl.split(tl.rsqrt(norms + 1.0e-6))
        q = q * inv_q
        k = k * inv_k
    q = q * (D**-0.5)
    decayed = state * decay
    residual = (v - tl.sum(decayed * k[None, :], 1)) * beta
    updated = decayed + residual[:, None] * k[None, :]
    tl.store(out, tl.sum(updated * q[None, :], 1))
    if VECTOR:
        tl.store(final + cols[None, :], updated)
    else:
        tl.store(final + cols[None, :] * fk, updated)


_OP = "recurrent_gated_delta_rule"
_DECL = """extern "C" int launch_infini_ops_ninetoothed_recurrent_gated_delta_rule(
    void* stream, RecurrentDeltaArgs args, int data, int gate, int batch,
    int heads, int dim, bool vectorized)"""
_HEADER = (
    """#pragma once
#include <cstdint>

struct RecurrentDeltaArgs {
  void *q, *k, *v, *g, *beta, *initial, *read, *write, *out, *final_state;
  int64_t qb, qh, kb, kh, vb, vh, gb, gh, bb, bh;
  int64_t sb, sh, sv, sk, ob, oh, fb, fh, fv, fk;
  int64_t pool;
  int32_t ratio, read_width, write_width, norm;
};
"""
    + _DECL
    + ";\n"
)
_TYPES = {8: "*fp16", 9: "*bf16", 10: "*fp32"}


def _variants(tile, warps):
    aligned = ("Initial", "Final", "sb", "sh", "sv", "fb", "fh", "fv")
    for data, ptr in _TYPES.items():
        for gate, gate_ptr in _TYPES.items():
            args = (
                [ptr] * 3
                + [gate_ptr] * 2
                + [ptr]
                + ["*i32"] * 2
                + [ptr] * 2
                + ["i64"] * 21
                + ["i32"] * 4
                + ["constexpr"] * 3
            )
            for dim in (64, 128):
                for vector in (True, False):
                    yield {
                        "signature": dict(
                            zip(_recurrent_delta.arg_names, args, strict=True)
                        ),
                        "constants": {"D": dim, "BV": tile, "VECTOR": vector},
                        "dispatch_cond": (
                            f"data == {data} && gate == {gate} && dim == {dim}"
                            f" && vectorized == {int(vector)}"
                        ),
                        "divisible_by_16": aligned if vector else (),
                        "num_warps": warps,
                        "num_stages": 1,
                    }


def build(output_dir):
    tile, warps = recurrent_delta_schedule()
    launch = (
        _DECL
        + """
{{
  int variant_idx = -1;
{dispatch_cases}
  if (variant_idx < 0) return -1;
  void* params[] = {{
    &args.q, &args.k, &args.v, &args.g, &args.beta, &args.initial,
    &args.read, &args.write, &args.out, &args.final_state,
    &args.qb, &args.qh, &args.kb, &args.kh, &args.vb, &args.vh,
    &args.gb, &args.gh, &args.bb, &args.bh,
    &args.sb, &args.sh, &args.sv, &args.sk, &args.ob, &args.oh,
    &args.fb, &args.fh, &args.fv, &args.fk,
    &args.pool, &args.ratio, &args.read_width, &args.write_width, &args.norm,
  }};
  return LaunchVariant(variant_idx, stream, batch, heads, dim / {tile},
                       params, sizeof(params) / sizeof(params[0]));
}}"""
    )
    build_gpu_aot_module(
        output_dir=output_dir,
        op_name=_OP,
        header_code=_HEADER,
        stub_cpp_code=f'#include "{_OP}/infini_ops_ninetoothed_{_OP}.h"\n'
        + _DECL
        + " { return -1; }\n",
        kernel_fn=_recurrent_delta,
        variants=list(_variants(tile, warps)),
        launch_fn_code=launch.replace("{tile}", str(tile)),
    )
