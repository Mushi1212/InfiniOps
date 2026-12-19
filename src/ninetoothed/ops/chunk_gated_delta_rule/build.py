"""Two-stage WY prefill with FP32 accumulation.

Factor the block triangular system once per head and panel. Keep the
sequential state on chip and fuse the output with each state update."""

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
def _inverse(lower, P: tl.constexpr):
    tl.static_assert(P == 32)
    # Invert diagonal 2x2 blocks first. Merge adjacent triangular blocks
    # using the exact lower-left block -inv(D) @ C @ inv(A). Repeated
    # powers of L can grow very large for collinear keys despite L^P = 0.
    r = tl.arange(0, P)
    row, col = r[:, None], r[None, :]
    inv = (row == col).to(tl.float32) - tl.where(row // 2 == col // 2, lower, 0.0)
    for level in tl.static_range(1, 5):
        merge = (row // (2 << level) == col // (2 << level)) & (
            row // (1 << level) != col // (1 << level)
        )
        cross = tl.where(merge, -lower, 0.0)
        left = tl.dot(inv, cross, input_precision="ieee")
        inv = tl.dot(left, inv, inv, input_precision="ieee")
    return inv


@triton.jit
def _wy_factors(
    Q,
    K,
    G,
    Beta,
    Cu,
    Work,
    qb,
    qt,
    qh,
    kb,
    kt,
    kh,
    gb,
    gt,
    gh,
    bb,
    bt,
    bh,
    tokens,
    ratio,
    cu_width,
    norm,
    batch,
    D: tl.constexpr,
    P: tl.constexpr,
):
    # Reserve floor(cu[b]/P) + b as the first tile for each packed
    # request. Neighboring ranges never overlap, even with empty rows.
    tile = tl.program_id(1).to(tl.int64)
    h = tl.program_id(0)
    hk = h // ratio
    r = tl.arange(0, P)
    if cu_width != 0:
        lo = 0
        hi = batch
        while lo + 1 < hi:
            mid = lo + (hi - lo) // 2
            before = _index(Cu, mid, cu_width) // P + mid <= tile
            lo = tl.where(before, mid, lo)
            hi = tl.where(before, hi, mid)
        start = _index(Cu, lo, cu_width)
        end = _index(Cu, lo + 1, cu_width)
        if (start < 0) | (end > tokens) | (end < start):
            return
        row = tl.full((), 0, tl.int64)
        first = start + (tile - (start // P + lo)) * P
    else:
        count = tl.cdiv(tokens, P)
        row = tile // count
        first = (tile % count) * P
        end = tokens
    if first >= end:
        return
    t = first + r
    d = tl.arange(0, D)
    mask = t < end
    q = tl.load(
        Q + row * qb + hk * qh + t[:, None] * qt + d[None, :], mask[:, None], 0.0
    )
    k = tl.load(
        K + row * kb + hk * kh + t[:, None] * kt + d[None, :], mask[:, None], 0.0
    )
    g = tl.load(G + row * gb + h * gh + t * gt, mask, 0.0).to(tl.float32)
    beta = tl.load(Beta + row * bb + h * bh + t * bt, mask, 0.0).to(tl.float32)
    # The inverse and the attention coefficients are reused for every
    # value tile. Round neither the Gram products nor the stored factors.
    q = q.to(tl.float32)
    k = k.to(tl.float32)
    nk = tl.full((P,), 1.0, tl.float32)
    nq = tl.full((P,), 1.0, tl.float32)
    if norm != 0:
        nk = tl.rsqrt(tl.sum(k * k, 1) + 1e-6)
        nq = tl.rsqrt(tl.sum(q * q, 1) + 1e-6)
    nq = nq * (D**-0.5)
    prefix = tl.cumsum(g, 0)
    diff = prefix[:, None] - prefix[None, :]
    causal = tl.exp(tl.where(r[:, None] >= r[None, :], diff, -float("inf")))
    gram = tl.dot(k, tl.trans(k), input_precision="ieee")
    scores = tl.dot(q, tl.trans(k), input_precision="ieee")
    lower = tl.where(
        r[:, None] > r[None, :], gram * causal * (nk * beta)[:, None] * nk[None, :], 0.0
    )
    inv = _inverse(lower, P)
    total = tl.sum(tl.where(r == P - 1, prefix, 0.0), 0)
    panel = Work + (tile * tl.num_programs(0) + h) * (2 * P + 4) * P
    # Each panel stores two FP32 matrices and four FP32 vectors.
    # A = (I + L)^-1 diag(beta), B = causal(Q K^T). Each is shared by
    # all value tiles, and neither depends on the incoming state.
    ij = r[:, None] * P + r[None, :]
    tl.store(panel + ij, inv * beta[None, :])
    tl.store(panel + P * P + ij, scores * causal * nk[None, :] * nq[:, None])
    vectors = panel + 2 * P * P + r
    tl.store(vectors, nk * tl.exp(prefix))
    tl.store(vectors + 2 * P, nk * tl.exp(total - prefix))
    tl.store(vectors + 3 * P, nq * tl.exp(prefix))
    tl.store(vectors + P, tl.exp(prefix))


@triton.jit
def _wy_apply(
    Q,
    K,
    V,
    Initial,
    Cu,
    Read,
    Write,
    Out,
    Final,
    Work,
    qb,
    qt,
    qh,
    kb,
    kt,
    kh,
    vb,
    vt,
    vh,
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
    D: tl.constexpr,
    P: tl.constexpr,
    BV: tl.constexpr,
):
    b = tl.program_id(1)
    h = tl.program_id(0) // (D // BV)
    hk = h // ratio
    start = tl.full((), 0, tl.int64)
    end = tokens
    tile = b * tl.cdiv(tokens, P)
    if cu_width != 0:
        start = _index(Cu, b, cu_width)
        end = _index(Cu, b + 1, cu_width)
        tile = start // P + b
    src = _index(Read, b, read_width)
    dst = _index(Write, b, write_width)
    if (start < 0) | (end < start) | (end > tokens) | (src < 0) | (src >= pool):
        return
    if (write_width != 0) & ((dst < 0) | (dst >= pool)):
        return
    row = tl.where(cu_width != 0, 0, b)
    d = tl.arange(0, D)
    j = (tl.program_id(0) % (D // BV)) * BV + tl.arange(0, BV)
    r = tl.arange(0, P)
    ij = r[:, None] * P + r[None, :]
    state = tl.load(Initial + src * sb + h * sh + j[None, :] * sv + d[:, None] * sk).to(
        tl.float32
    )
    dtype: tl.constexpr = Q.dtype.element_ty
    for first in range(start, end, P):
        t = first + r
        mask = t < end
        panel = Work + (tile * (tl.num_programs(0) // (D // BV)) + h) * (2 * P + 4) * P
        transform = tl.load(panel + ij)
        scores = tl.load(panel + P * P + ij)
        vectors = panel + 2 * P * P + r
        proj = tl.load(vectors)
        tail = tl.load(vectors + 2 * P)
        q_scale = tl.load(vectors + 3 * P)
        k = tl.load(
            K + row * kb + hk * kh + t[:, None] * kt + d[None, :], mask[:, None], 0.0
        )
        v = tl.load(
            V + row * vb + h * vh + t[:, None] * vt + j[None, :], mask[:, None], 0.0
        ).to(tl.float32)
        # Apply A to (V - diag(proj) K S), equivalent to U - W S,
        # avoiding materialization of W, U and every intermediate state.
        # Only the right operand of the large products originates in
        # FP32. Reuse its BF16 high and residual parts in both projections.
        st = state.to(dtype)
        kv = tl.dot(k, st, input_precision="ieee")
        if dtype == tl.bfloat16:
            low = (state - st.to(tl.float32)).to(dtype)
            kv = tl.dot(k, low, kv, input_precision="ieee")
        rhs = v - kv * proj[:, None]
        update = tl.dot(transform, rhs, input_precision="ieee")
        q = tl.load(
            Q + row * qb + hk * qh + t[:, None] * qt + d[None, :], mask[:, None], 0.0
        )
        qv = tl.dot(q, st, input_precision="ieee")
        if dtype == tl.bfloat16:
            qv = tl.dot(q, low, qv, input_precision="ieee")
        acc = tl.dot(scores, update, qv * q_scale[:, None], input_precision="ieee")
        tl.store(
            Out + row * ob + h * oh + t[:, None] * ot + j[None, :], acc, mask[:, None]
        )
        scale = tl.load(panel + 2 * P * P + 2 * P - 1)
        # Keep the recurrence in FP32. Compensate the weighted update
        # before its rounding error is carried into subsequent panels.
        weighted = update * tail[:, None]
        high = weighted.to(dtype)
        state = tl.dot(tl.trans(k), high, state * scale, input_precision="ieee")
        if dtype == tl.bfloat16:
            residual = (weighted - high.to(tl.float32)).to(dtype)
            state = tl.dot(tl.trans(k), residual, state, input_precision="ieee")
        tile += 1
    tl.store(Final + dst * fb + h * fh + j[None, :] * fv + d[:, None] * fk, state)


_TYPES = {8: "*fp16", 9: "*bf16", 10: "*fp32"}
_OP = "chunk_gated_delta_rule"
_LAUNCH = f"launch_infini_ops_ninetoothed_{_OP}"
_SIGNATURE = f"""int {_LAUNCH}(
    void* stream, ChunkDeltaArgs args, int data, int gate,
    int batch, int heads, int dim, int panels, bool aligned)"""
_HEADER = (
    """#pragma once
#include <cstdint>

// All arguments are passed by value to the kernel. No device metadata upload.
struct ChunkDeltaArgs {
  void *q, *k, *v, *g, *beta, *initial, *cu, *read, *write, *out, *final_state;
  void* workspace;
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


_PANEL = 32
_DATA_STRIDES = ("qb", "qt", "qh", "kb", "kt", "kh")
_APPLY_STRIDES = (
    "vb",
    "vt",
    "vh",
    "ob",
    "ot",
    "oh",
    "sb",
    "sh",
    "sv",
    "fb",
    "fh",
    "fv",
)


def _variants():
    factor_warps, apply_warps, tile = chunk_delta_schedule()
    for data, ptr in _TYPES.items():
        for dim in (64, 128):
            for aligned in (True, False):
                cond = f"data == {data} && dim == {dim} && aligned == {int(aligned)}"
                common = ("Work", "Q", "K", *_DATA_STRIDES) if aligned else ("Work",)
                for gate, gate_ptr in _TYPES.items():
                    types = (
                        [ptr] * 2
                        + [gate_ptr] * 2
                        + ["*i32", "*fp32"]
                        + ["i64"] * 13
                        + ["i32"] * 4
                        + ["constexpr"] * 2
                    )
                    yield {
                        "kernel_fn": _wy_factors,
                        "signature": dict(
                            zip(_wy_factors.arg_names, types, strict=True)
                        ),
                        "constants": {"D": dim, "P": _PANEL},
                        "dispatch_var": "factors",
                        "dispatch_cond": cond + f" && gate == {gate}",
                        "divisible_by_16": common,
                        "num_warps": factor_warps,
                        "num_stages": 1,
                    }
                # The second kernel consumes precomputed factors, not gates.
                types = (
                    [ptr] * 4
                    + ["*i32"] * 3
                    + [ptr] * 2
                    + ["*fp32"]
                    + ["i64"] * 22
                    + ["i32"] * 4
                    + ["constexpr"] * 3
                )
                yield {
                    "kernel_fn": _wy_apply,
                    "signature": dict(zip(_wy_apply.arg_names, types, strict=True)),
                    "constants": {"D": dim, "P": _PANEL, "BV": tile},
                    "dispatch_var": "apply",
                    "dispatch_cond": cond,
                    "divisible_by_16": common
                    + ("V", "Out", "Initial", "Final", *_APPLY_STRIDES)
                    if aligned
                    else common,
                    "num_warps": apply_warps,
                    "num_stages": 1,
                }


def _strides(*names):
    return ",\n      ".join(
        ", ".join(
            f"&args.{name}_stride[{i}]"
            for i in range(4 if name in ("initial", "final") else 3)
        )
        for name in names
    )


def build(output_dir):
    _, _, tile = chunk_delta_schedule()
    preamble = 'extern "C" ' + _SIGNATURE
    launch = (
        preamble
        + """
{{
  int factors = -1, apply = -1;
{dispatch_cases}
  if (factors < 0 || apply < 0) return -1;
  void* prepare_args[] = {{
      &args.q, &args.k, &args.g, &args.beta, &args.cu, &args.workspace,
      {factor_strides},
      &args.tokens, &args.group_size, &args.cu_width, &args.norm, &batch,
  }};
  const int status = LaunchVariant(factors, stream, heads, panels, 1,
                                    prepare_args, sizeof(prepare_args) / sizeof(void*));
  if (status != 0) return status;
  void* apply_args[] = {{
      &args.q, &args.k, &args.v, &args.initial, &args.cu, &args.read,
      &args.write, &args.out, &args.final_state, &args.workspace,
      {apply_strides},
      &args.tokens, &args.pool, &args.group_size,
      &args.cu_width, &args.read_width, &args.write_width,
  }};
  return LaunchVariant(apply, stream, heads * (dim / {tile}), batch, 1,
                       apply_args, sizeof(apply_args) / sizeof(void*));
}}"""
    )
    build_gpu_aot_module(
        output_dir=output_dir,
        op_name=_OP,
        header_code=_HEADER + f"inline constexpr int kChunkDeltaPanel = {_PANEL};\n",
        stub_cpp_code=f'#include "{_OP}/infini_ops_ninetoothed_{_OP}.h"\n'
        + preamble
        + " { return -1; }\n",
        variants=list(_variants()),
        launch_fn_code=launch.replace("{tile}", str(tile))
        .replace("{factor_strides}", _strides("q", "k", "g", "beta"))
        .replace("{apply_strides}", _strides("q", "k", "v", "initial", "out", "final")),
    )
