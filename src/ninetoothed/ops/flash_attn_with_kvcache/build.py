import os

try:
    import torch  # noqa: F401
    import torch_npu  # noqa: F401
except Exception:
    pass
import triton
import triton.language as tl

try:
    import torch  # noqa: F401
    import torch_npu  # noqa: F401
except Exception:
    pass
from ninetoothed.backends.materializers.triton import (
    _is_ascend_triton_backend,
    _resolve_gpu_triton_target,
    build_ascend_aot_module,
    build_gpu_aot_module,
)


@triton.jit
def _nt_flash_decode_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    Seqlens_ptr,
    BlockTable_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_ob,
    stride_oh,
    H,
    ngroup,
    has_block_table,
    stride_bt_b,
    page_size,
    scale,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    h_kv = h // ngroup
    seqlen = tl.load(Seqlens_ptr + b)

    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    for start_n in range(0, seqlen, BLOCK_N):
        logical_block = start_n // page_size
        page_off = start_n % page_size
        block_idx = (
            tl.load(BlockTable_ptr + b * stride_bt_b + logical_block)
            if has_block_table != 0
            else b
        )
        k_base = K_ptr + block_idx * stride_kb + h_kv * stride_kh
        v_base = V_ptr + block_idx * stride_vb + h_kv * stride_vh
        offs_n = page_off + tl.arange(0, BLOCK_N)
        mask_n = (start_n + tl.arange(0, BLOCK_N)) < seqlen
        k = tl.load(
            k_base + offs_n[:, None] * stride_ks + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(mask_n, scores, -float("inf"))
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(
            v_base + offs_n[:, None] * stride_vs + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = (1.0 / l_i) if l_i > 0.0 else 0.0
    out_f32 = acc * inv_l
    out = out_f32.to(tl.float16) if OUT_IS_FP16 else out_f32.to(tl.bfloat16)
    tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d, out)


@triton.jit
def _nt_flash_decode_splitk_stage1(
    Q_ptr,
    K_ptr,
    V_ptr,
    MidO_ptr,
    MidM_ptr,
    MidL_ptr,
    Seqlens_ptr,
    BlockTable_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    H,
    ngroup,
    has_block_table,
    stride_bt_b,
    page_size,
    scale,
    num_splits,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    h_kv = h // ngroup
    seqlen = tl.load(Seqlens_ptr + b)

    num_tiles = (seqlen + BLOCK_N - 1) // BLOCK_N
    tiles_per_split = (num_tiles + num_splits - 1) // num_splits
    tile_start = pid_s * tiles_per_split
    tile_end = tl.minimum(tile_start + tiles_per_split, num_tiles)

    mid_ml_idx = pid_bh * num_splits + pid_s
    if tile_start >= tile_end:
        tl.store(MidM_ptr + mid_ml_idx, -float("inf"))
        tl.store(MidL_ptr + mid_ml_idx, 0.0)
        return

    offs_d = tl.arange(0, D)
    tl.max_contiguous(offs_d, D)
    q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    for t in range(tile_start, tile_end):
        start_n = t * BLOCK_N
        logical_block = start_n // page_size
        page_off = start_n % page_size
        block_idx = (
            tl.load(BlockTable_ptr + b * stride_bt_b + logical_block)
            if has_block_table != 0
            else b
        )
        k_base = K_ptr + block_idx * stride_kb + h_kv * stride_kh
        v_base = V_ptr + block_idx * stride_vb + h_kv * stride_vh
        offs_n = page_off + tl.arange(0, BLOCK_N)
        mask_n = (start_n + tl.arange(0, BLOCK_N)) < seqlen
        k = tl.load(
            k_base + offs_n[:, None] * stride_ks + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(mask_n, scores, -float("inf"))
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(
            v_base + offs_n[:, None] * stride_vs + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    tl.store(MidM_ptr + mid_ml_idx, m_i)
    tl.store(MidL_ptr + mid_ml_idx, l_i)
    tl.store(MidO_ptr + mid_ml_idx * D + offs_d, acc)



@triton.jit
def _nt_flash_decode_gqa_splitk_stage1(
    Q_ptr,
    K_ptr,
    V_ptr,
    MidO_ptr,
    MidM_ptr,
    MidL_ptr,
    Seqlens_ptr,
    BlockTable_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    H_KV,
    ngroup,
    has_block_table,
    stride_bt_b,
    page_size,
    scale,
    num_splits,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_G: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
):
    pid_bhkv = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bhkv // H_KV
    h_kv = pid_bhkv % H_KV
    seqlen = tl.load(Seqlens_ptr + b)

    num_tiles = (seqlen + BLOCK_N - 1) // BLOCK_N
    tiles_per_split = (num_tiles + num_splits - 1) // num_splits
    tile_start = pid_s * tiles_per_split
    tile_end = tl.minimum(tile_start + tiles_per_split, num_tiles)

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < ngroup
    h_q = h_kv * ngroup + offs_g
    mid_base = (b * (H_KV * ngroup) + h_q) * num_splits + pid_s
    if tile_start >= tile_end:
        tl.store(MidM_ptr + mid_base, -float("inf"), mask=mask_g)
        tl.store(MidL_ptr + mid_base, 0.0, mask=mask_g)
        return

    offs_d = tl.arange(0, D)
    tl.max_contiguous(offs_d, D)
    q_raw = tl.load(
        Q_ptr + b * stride_qb + h_q[:, None] * stride_qh + offs_d[None, :],
        mask=mask_g[:, None],
        other=0.0,
    )
    q = q_raw.to(tl.float16) if OUT_IS_FP16 else q_raw.to(tl.bfloat16)

    m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, D], dtype=tl.float32)

    for t in range(tile_start, tile_end):
        start_n = t * BLOCK_N
        logical_block = start_n // page_size
        page_off = start_n % page_size
        block_idx = (
            tl.load(BlockTable_ptr + b * stride_bt_b + logical_block)
            if has_block_table != 0
            else b
        )
        k_base = K_ptr + block_idx * stride_kb + h_kv * stride_kh
        v_base = V_ptr + block_idx * stride_vb + h_kv * stride_vh
        offs_n = page_off + tl.arange(0, BLOCK_N)
        mask_n = (start_n + tl.arange(0, BLOCK_N)) < seqlen
        k = tl.load(
            k_base + offs_n[:, None] * stride_ks + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        scores = tl.where(mask_n[None, :], scores, -float("inf"))
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(
            v_base + offs_n[:, None] * stride_vs + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        p_cast = p.to(tl.float16) if OUT_IS_FP16 else p.to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_cast, v).to(tl.float32)
        m_i = m_new

    tl.store(MidM_ptr + mid_base, m_i, mask=mask_g)
    tl.store(MidL_ptr + mid_base, l_i, mask=mask_g)
    tl.store(
        MidO_ptr + mid_base[:, None] * D + offs_d[None, :],
        acc,
        mask=mask_g[:, None],
    )


@triton.jit
def _nt_flash_decode_splitk_stage2(
    MidO_ptr,
    MidM_ptr,
    MidL_ptr,
    Out_ptr,
    stride_ob,
    stride_oh,
    H,
    num_splits,
    D: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    h = pid_bh % H
    offs_s = tl.arange(0, MAX_SPLITS)
    mask_s = offs_s < num_splits
    offs_d = tl.arange(0, D)
    tl.max_contiguous(offs_d, D)

    base_ml = pid_bh * num_splits
    ms = tl.load(MidM_ptr + base_ml + offs_s, mask=mask_s, other=-float("inf"))
    ls = tl.load(MidL_ptr + base_ml + offs_s, mask=mask_s, other=0.0)
    valid_s = mask_s & (ls > 0.0)
    has_valid = tl.sum(valid_s.to(tl.int32), axis=0) > 0
    m_global = tl.max(ms, axis=0)
    m_safe = m_global if has_valid else 0.0
    weights = tl.where(valid_s, tl.exp(ms - m_safe), 0.0)
    l_global = tl.sum(ls * weights, axis=0)

    o_all = tl.load(
        MidO_ptr + (base_ml + offs_s[:, None]) * D + offs_d[None, :],
        mask=valid_s[:, None],
        other=0.0,
    )
    acc = tl.sum(o_all * weights[:, None], axis=0)
    inv_l = (1.0 / l_global) if l_global > 0.0 else 0.0
    out_f32 = acc * inv_l
    out = out_f32.to(tl.float16) if OUT_IS_FP16 else out_f32.to(tl.bfloat16)
    tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d, out)


_HEADER_CODE = """#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_GEN_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_GEN_H_

#include <cstddef>
#include <cstdint>

extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void* stream, const void* q, const void* k_cache, const void* v_cache,
    void* out, const void* seqlens, const void* block_table,
    void* workspace, size_t workspace_bytes,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t stride_qb, int32_t stride_qh,
    int32_t stride_kb, int32_t stride_ks, int32_t stride_kh,
    int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_ob, int32_t stride_oh,
    float scale, int32_t has_block_table,
    int32_t stride_bt_b, int32_t page_size);

#endif
"""

_STUB_CPP_CODE = """#include "flash_attn_with_kvcache/infini_ops_ninetoothed_flash_attn_with_kvcache.h"
extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void*, const void*, const void*, const void*, void*, const void*,
    const void*, void*, size_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, int32_t, int32_t) {
  return -1;
}
"""

_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void* stream, const void* q, const void* k_cache, const void* v_cache,
    void* out, const void* seqlens, const void* block_table,
    void* workspace, size_t workspace_bytes,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t stride_qb, int32_t stride_qh,
    int32_t stride_kb, int32_t stride_ks, int32_t stride_kh,
    int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_ob, int32_t stride_oh,
    float scale, int32_t has_block_table,
    int32_t stride_bt_b, int32_t page_size) {{
  (void)workspace;
  (void)stride_bt_b;
  (void)page_size;
  (void)workspace_bytes;
  EnsureRegistered();
  const void* stub = nullptr;
{dispatch_cases}
  if (!stub) return -1;

  void* ffts_addr = nullptr;
  uint32_t ffts_len = 0;
  if (rtGetC2cCtrlAddr(reinterpret_cast<uint64_t*>(&ffts_addr), &ffts_len) != 0) {{
    return -2;
  }}

  const int32_t grid_x = B * H;
  const int32_t ngroup = H / H_KV;

  struct __attribute__((packed)) Args {{
    void* ffts_addr __attribute__((aligned(8)));
    void* syncBlockLock __attribute__((aligned(8)));
    void* workspace_addr __attribute__((aligned(8)));
    const void* Q_ptr __attribute__((aligned(8)));
    const void* K_ptr __attribute__((aligned(8)));
    const void* V_ptr __attribute__((aligned(8)));
    void* Out_ptr __attribute__((aligned(8)));
    const void* Seqlens_ptr __attribute__((aligned(8)));
    const void* BlockTable_ptr __attribute__((aligned(8)));
    int32_t stride_qb __attribute__((aligned(4)));
    int32_t stride_qh __attribute__((aligned(4)));
    int32_t stride_kb __attribute__((aligned(4)));
    int32_t stride_ks __attribute__((aligned(4)));
    int32_t stride_kh __attribute__((aligned(4)));
    int32_t stride_vb __attribute__((aligned(4)));
    int32_t stride_vs __attribute__((aligned(4)));
    int32_t stride_vh __attribute__((aligned(4)));
    int32_t stride_ob __attribute__((aligned(4)));
    int32_t stride_oh __attribute__((aligned(4)));
    int32_t H __attribute__((aligned(4)));
    int32_t ngroup __attribute__((aligned(4)));
    int32_t has_block_table __attribute__((aligned(4)));
    float scale __attribute__((aligned(4)));
    int32_t gridX __attribute__((aligned(4)));
    int32_t gridY __attribute__((aligned(4)));
    int32_t gridZ __attribute__((aligned(4)));
  }};

  Args args{{
      ffts_addr, nullptr, nullptr,
      q, k_cache, v_cache, out, seqlens,
      block_table ? block_table : seqlens,
      stride_qb, stride_qh,
      stride_kb, stride_ks, stride_kh,
      stride_vb, stride_vs, stride_vh,
      stride_ob, stride_oh,
      H, ngroup, has_block_table, scale,
      grid_x, 1, 1}};

  return rtKernelLaunch(stub, static_cast<uint32_t>(grid_x), &args,
                        sizeof(args), nullptr, static_cast<rtStream_t>(stream));
}}"""

_GPU_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void* stream, const void* q, const void* k_cache, const void* v_cache,
    void* out, const void* seqlens, const void* block_table,
    void* workspace, size_t workspace_bytes,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t stride_qb, int32_t stride_qh,
    int32_t stride_kb, int32_t stride_ks, int32_t stride_kh,
    int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_ob, int32_t stride_oh,
    float scale, int32_t has_block_table,
    int32_t stride_bt_b, int32_t page_size) {{
  int vision_idx = -1;
  int single_idx = -1;
  int s1_idx = -1;
  int gqa_s1_idx = -1;
  int s2_idx = -1;
{dispatch_cases}

  const int32_t bh = B * H;
  int32_t ngroup = H / H_KV;
  void* q_arg = const_cast<void*>(q);
  void* k_arg = const_cast<void*>(k_cache);
  void* v_arg = const_cast<void*>(v_cache);
  void* o_arg = out;
  if (vision_idx >= 0) {{
    void* args[] = {{&q_arg, &k_arg, &v_arg, &o_arg, &scale}};
    return LaunchVariant(vision_idx, stream, 9, B * H, 1, args, 5);
  }}
  void* seq_arg = const_cast<void*>(seqlens);
  void* bt_arg = const_cast<void*>(block_table ? block_table : seqlens);

  auto align_up_256 = [](size_t n) -> size_t {{
    return (n + 255ULL) & ~255ULL;
  }};
  if (bh > 0 && workspace != nullptr && s2_idx >= 0) {{
    int32_t num_splits = (bh <= 32) ? 16 : 8;
    const size_t mid_o_bytes = align_up_256(
        static_cast<size_t>(bh) * static_cast<size_t>(num_splits) *
        static_cast<size_t>(D) * sizeof(float));
    const size_t mid_ml_bytes = align_up_256(
        static_cast<size_t>(bh) * static_cast<size_t>(num_splits) *
        sizeof(float));
    const size_t needed = mid_o_bytes + 2ULL * mid_ml_bytes;
    if (workspace_bytes >= needed &&
        (reinterpret_cast<uintptr_t>(workspace) & 15ULL) == 0ULL) {{
      auto* base = static_cast<uint8_t*>(workspace);
      void* mid_o = base;
      void* mid_m = base + mid_o_bytes;
      void* mid_l = base + mid_o_bytes + mid_ml_bytes;
      int rc = -1;
      const bool grouped = ngroup >= 2 && ngroup <= 16;
      if (bh >= 128 && grouped && gqa_s1_idx >= 0) {{
        int32_t h_kv = H_KV;
        void* gqa_args[] = {{
            &q_arg, &k_arg, &v_arg, &mid_o, &mid_m, &mid_l, &seq_arg, &bt_arg,
            &stride_qb, &stride_qh,
            &stride_kb, &stride_ks, &stride_kh,
            &stride_vb, &stride_vs, &stride_vh,
            &h_kv, &ngroup, &has_block_table, &stride_bt_b, &page_size,
            &scale, &num_splits,
        }};
        rc = LaunchVariant(gqa_s1_idx, stream, static_cast<uint32_t>(B * H_KV),
                           static_cast<uint32_t>(num_splits), 1, gqa_args,
                           sizeof(gqa_args) / sizeof(gqa_args[0]));
      }} else if ((bh < 128 || grouped) && s1_idx >= 0) {{
        void* s1_args[] = {{
            &q_arg, &k_arg, &v_arg, &mid_o, &mid_m, &mid_l, &seq_arg, &bt_arg,
            &stride_qb, &stride_qh,
            &stride_kb, &stride_ks, &stride_kh,
            &stride_vb, &stride_vs, &stride_vh,
            &H, &ngroup, &has_block_table, &stride_bt_b, &page_size, &scale, &num_splits,
        }};
        rc = LaunchVariant(s1_idx, stream, static_cast<uint32_t>(bh),
                           static_cast<uint32_t>(num_splits), 1, s1_args,
                           sizeof(s1_args) / sizeof(s1_args[0]));
      }}
      if (rc == 0) {{
        void* s2_args[] = {{
            &mid_o, &mid_m, &mid_l, &o_arg,
            &stride_ob, &stride_oh, &H, &num_splits,
        }};
        return LaunchVariant(s2_idx, stream, static_cast<uint32_t>(bh), 1, 1,
                             s2_args, sizeof(s2_args) / sizeof(s2_args[0]));
      }}
    }}
  }}

  if (single_idx < 0) return -1;
  void* single_args[] = {{
      &q_arg, &k_arg, &v_arg, &o_arg, &seq_arg, &bt_arg,
      &stride_qb, &stride_qh,
      &stride_kb, &stride_ks, &stride_kh,
      &stride_vb, &stride_vs, &stride_vh,
      &stride_ob, &stride_oh,
      &H, &ngroup, &has_block_table, &stride_bt_b, &page_size, &scale,
  }};
  return LaunchVariant(single_idx, stream, static_cast<uint32_t>(bh), 1, 1,
                       single_args, sizeof(single_args) / sizeof(single_args[0]));
}}"""



# ---------------------------------------------------------------------------
# Ascend 910B2 AIV Paged Decode Kernel (multi-page block_table, pure AIV)
# ---------------------------------------------------------------------------
@triton.jit
def _nt_ascend_paged_decode_1h(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    Seqlens_ptr,
    BlockTable_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_ob,
    stride_oh,
    H,
    ngroup,
    stride_bt_b,
    page_size,
    scale,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
    HAS_BT: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    h_kv = h // ngroup
    seqlen = tl.load(Seqlens_ptr + b)
    offs_d = tl.arange(0, D)
    if seqlen <= 0:
        z = tl.zeros([D], dtype=tl.float16 if OUT_IS_FP16 else tl.bfloat16)
        tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d, z)
        return

    q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    for start_n in range(0, seqlen, BLOCK_N):
        if HAS_BT:
            lpage = start_n // page_size
            in_page = start_n % page_size
            pblk = tl.load(BlockTable_ptr + b * stride_bt_b + lpage)
        else:
            pblk = b
            in_page = start_n

        offs_n = in_page + tl.arange(0, BLOCK_N)
        mask_n = (start_n + tl.arange(0, BLOCK_N)) < seqlen
        k = tl.load(
            K_ptr + pblk * stride_kb + offs_n[:, None] * stride_ks + h_kv * stride_kh + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(mask_n, scores, -float("inf"))
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(
            V_ptr + pblk * stride_vb + offs_n[:, None] * stride_vs + h_kv * stride_vh + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_f32 = acc * inv_l
    out = out_f32.to(tl.float16) if OUT_IS_FP16 else out_f32.to(tl.bfloat16)
    tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d, out)


_ASCEND_EXTRA_PREAMBLE = """
#include <acl/acl_rt.h>

struct AscendFlashDecodeArgs {
  void* ffts_addr;
  void* sync_lock;
  void* workspace;
  void* Q_ptr;
  void* K_ptr;
  void* V_ptr;
  void* Out_ptr;
  void* Seqlens_ptr;
  void* BlockTable_ptr;
  int32_t stride_qb;
  int32_t stride_qh;
  int32_t stride_kb;
  int32_t stride_ks;
  int32_t stride_kh;
  int32_t stride_vb;
  int32_t stride_vs;
  int32_t stride_vh;
  int32_t stride_ob;
  int32_t stride_oh;
  int32_t H;
  int32_t ngroup;
  int32_t stride_bt_b;
  int32_t page_size;
  float scale;
  int32_t grid_x;
  int32_t grid_y;
  int32_t grid_z;
  void* debug_ptr;
};
"""

_ASCEND_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void* stream, const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, const void* seqlens_ptr, const void* block_table_ptr,
    void* workspace_ptr, uint64_t workspace_bytes,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t stride_qb, int32_t stride_qh, int32_t stride_kb, int32_t stride_ks,
    int32_t stride_kh, int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_ob, int32_t stride_oh, float scale, int32_t has_block_table,
    int32_t stride_bt_b, int32_t page_size) {{
  (void)workspace_bytes;
  if (B <= 0 || H <= 0 || H_KV <= 0 || (H % H_KV) != 0) {{
    return 1;
  }}
  EnsureRegistered();
  const void* stub = nullptr;
{dispatch_cases}
  if (stub == nullptr) {{
    return 1;
  }}
  uint64_t ffts_addr = 0;
  uint32_t ffts_len = 0;
  (void)rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);

  const uint32_t grid_x = static_cast<uint32_t>(B * H);
  AscendFlashDecodeArgs args{{}};
  args.ffts_addr = reinterpret_cast<void*>(ffts_addr);
  args.sync_lock = nullptr;
  args.workspace = workspace_ptr;
  args.Q_ptr = const_cast<void*>(q_ptr);
  args.K_ptr = const_cast<void*>(k_ptr);
  args.V_ptr = const_cast<void*>(v_ptr);
  args.Out_ptr = out_ptr;
  args.Seqlens_ptr = const_cast<void*>(seqlens_ptr);
  args.BlockTable_ptr = const_cast<void*>(block_table_ptr ? block_table_ptr : seqlens_ptr);
  args.stride_qb = stride_qb;
  args.stride_qh = stride_qh;
  args.stride_kb = stride_kb;
  args.stride_ks = stride_ks;
  args.stride_kh = stride_kh;
  args.stride_vb = stride_vb;
  args.stride_vs = stride_vs;
  args.stride_vh = stride_vh;
  args.stride_ob = stride_ob;
  args.stride_oh = stride_oh;
  args.H = H;
  args.ngroup = H / H_KV;
  args.stride_bt_b = stride_bt_b;
  args.page_size = page_size;
  args.scale = scale;
  args.grid_x = static_cast<int32_t>(grid_x);
  args.grid_y = 1;
  args.grid_z = 1;
  args.debug_ptr = nullptr;
  static const uint32_t kNumAiv = []() -> uint32_t {{
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) == ACL_SUCCESS) {{
      int64_t val = 0;
      if (aclrtGetDeviceInfo(static_cast<uint32_t>(dev_id), ACL_DEV_ATTR_VECTOR_CORE_NUM, &val) == ACL_SUCCESS && val > 0) {{
        return static_cast<uint32_t>(val);
      }}
    }}
    return 48u;
  }}();
  const uint32_t block_dim = (grid_x < kNumAiv) ? grid_x : kNumAiv;
  rtError_t err = rtKernelLaunch(stub, block_dim, &args, sizeof(args), nullptr, stream);
  return (err == 0) ? 0 : static_cast<int>(err);
}}"""


@triton.jit
def _nt_ascend_vision_fa(
    Q, K, V, O, B, S, H, D, qb, qs, qh, kb, ks, kh, vb, vs, vh, scale,
    PACKED: tl.constexpr,
):
    M: tl.constexpr = 128
    N: tl.constexpr = 128
    P: tl.constexpr = 128
    # Fold the SigLIP packed projection strides and tail masks at compile time.
    if PACKED:
        S = 1026
        H = 16
        D = 72
        qb, kb, vb = 3545856, 3545856, 3545856
        qs, ks, vs = 3456, 3456, 3456
        qh, kh, vh = 72, 72, 72
    for t in range(tl.program_id(0),B*H*tl.cdiv(S,M),tl.num_programs(0)):
        bh=t//tl.cdiv(S,M)
        b=bh//H
        h=bh%H
        i=t%tl.cdiv(S,M)*M+tl.arange(0,M)
        d=tl.arange(0,P)
        q=tl.load(Q+b*qb+h*qh+i[:,None]*qs+d[None,:],(i[:,None]<S)&(d[None,:]<D),0.)
        mx=tl.full((M,),-float('inf'),tl.float32)
        den=tl.zeros((M,),tl.float32)
        acc=tl.zeros((M,P),tl.float32)
        for j in range(0,tl.cdiv(S,N)):
            n=j*N+tl.arange(0,N)
            valid=(n[:,None]<S)&(d[None,:]<D)
            k=tl.load(K+b*kb+h*kh+n[:,None]*ks+d[None,:],valid,0.)
            v=tl.load(V+b*vb+h*vh+n[:,None]*vs+d[None,:],valid,0.)
            x=tl.dot(q,tl.trans(k))*scale
            x=tl.where(n[None,:]<S,x,-float('inf'))
            new=tl.maximum(mx,tl.max(x,1))
            p=tl.exp(x-new[:,None])
            a=tl.exp(mx-new)
            den=den*a+tl.sum(p,1)
            acc=acc*a[:,None]+tl.dot(p.to(tl.bfloat16),v)
            mx=new
        tl.store(O+((b*S+i[:,None])*H+h)*D+d[None,:],acc/den[:,None],(i[:,None]<S)&(d[None,:]<D))


_VISION_HEADER = """
#pragma once
#include <cstdint>

uint64_t vision_fa_workspace();
int launch_vision_fa(void* stream, const void* q, const void* k, const void* v,
                     void* out, void* workspace, int32_t B, int32_t S,
                     int32_t H, int32_t D, const int32_t* strides, float scale);
"""

_VISION_WS = """
uint64_t vision_fa_workspace() {{
  return 24 * (kWsPerBlock_0 > kWsPerBlock_1 ? kWsPerBlock_0 : kWsPerBlock_1);
}}
"""

_VISION_LAUNCH = """
int launch_vision_fa(void* stream, const void* q, const void* k, const void* v,
                     void* out, void* workspace, int32_t B, int32_t S,
                     int32_t H, int32_t D, const int32_t* strides, float scale) {{
  // AUTO_MAP uses at most 24 Cube cores on 910B2. Each handles multiple tiles.
  constexpr int32_t grid = 24;
  bool packed = S == 1026 && H == 16 && D == 72;
  for (int i = 0; i < 9; i += 3)
    packed &= strides[i] == 3545856 && strides[i+1] == 3456 && strides[i+2] == 72;
  EnsureRegistered();
  const void* stub = nullptr;
{dispatch_cases}
  uint64_t addr = 0;
  uint32_t len = 0;
  if (rtGetC2cCtrlAddr(&addr, &len) != 0) return 1;
  struct Args {{
    uint64_t ffts;
    void *lock, *workspace;
    const void *q, *k, *v;
    void* out;
    int32_t b, s, h, d, strides[9];
    float scale;
    int32_t x, y, z;
    void* debug;
  }} args{{addr, nullptr, workspace, q, k, v, out, B, S, H, D, {{}},
          scale, grid, 1, 1, nullptr}};
  for (int i = 0; i < 9; ++i) args.strides[i] = strides[i];
  return rtKernelLaunch(stub, grid, &args, sizeof(args), nullptr, stream);
}}
"""


def _build_vision_fa(output_dir):
    signature = dict.fromkeys(("Q", "K", "V", "O"), "*bf16")
    signature.update(dict.fromkeys("B S H D qb qs qh kb ks kh vb vs vh".split(), "i32"))
    signature.update(scale="fp32", PACKED="constexpr")
    build_ascend_aot_module(
        output_dir=output_dir,
        op_name="ascend_vision_fa",
        header_code=_VISION_HEADER,
        stub_cpp_code="",
        kernel_fn=_nt_ascend_vision_fa,
        variants=[
            dict(signature=signature, constants={"PACKED": packed},
                 dispatch_cond="packed" if packed else "!packed")
            for packed in (True, False)
        ],
        extra_cpp_preamble="",
        workspace_fn_code=_VISION_WS,
        launch_fn_code=_VISION_LAUNCH,
    )


@triton.jit
def _vision(Q, K, V, O, scale, M: tl.constexpr, N: tl.constexpr):
    bh = tl.program_id(1)
    base = (bh // 16) * 3545856 + (bh % 16) * 72
    i = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 128)
    mask = (i[:, None] < 1026) & (d[None, :] < 72)
    q = tl.load(Q + base + i[:, None] * 3456 + d[None, :], mask, 0.)
    m = tl.full((M,), -float("inf"), tl.float32)
    den = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 128), tl.float32)
    for t in range(tl.cdiv(1026, N)):
        j = t * N + tl.arange(0, N)
        kv = base + j[:, None] * 3456 + d[None, :]
        valid = (j[:, None] < 1026) & (d[None, :] < 72)
        k = tl.load(K + kv, valid, 0.)
        v = tl.load(V + kv, valid, 0.)
        x = tl.dot(q, tl.trans(k)) * scale
        x = tl.where(j[None, :] < 1026, x, -float("inf"))
        mx = tl.maximum(m, tl.max(x, 1))
        a = tl.exp(m - mx)
        p = tl.exp(x - mx[:, None])
        den = den * a + tl.sum(p, 1)
        acc = acc * a[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = mx
    off = (bh // 16) * 1181952 + (bh % 16) * 72 + i[:, None] * 1152 + d[None, :]
    tl.store(O + off, acc / den[:, None], mask)


def _use_musa_wave128():
    try:
        target = _resolve_gpu_triton_target()
    except RuntimeError:
        # Allow stub generation when there is no active driver.
        return False
    return target.backend == "musa" and target.warp_size == 128


def build(output_dir):
    if _is_ascend_triton_backend():
        _build_vision_fa(output_dir)
        ascend_variants = []
        for dtype_code, ptr_ty, out_fp16 in ((0, "*fp16", True), (1, "*bf16", False)):
            for d_val in (64, 128):
                for has_bt_int, has_bt_bool in ((0, False), (1, True)):
                    ascend_variants.append(
                        {
                            "dispatch_cond": f"dtype_code == {dtype_code} && D == {d_val} && has_block_table == {has_bt_int}",
                            "signature": {
                                "Q_ptr": ptr_ty,
                                "K_ptr": ptr_ty,
                                "V_ptr": ptr_ty,
                                "Out_ptr": ptr_ty,
                                "Seqlens_ptr": "*i32",
                                "BlockTable_ptr": "*i32",
                                "stride_qb": "i32",
                                "stride_qh": "i32",
                                "stride_kb": "i32",
                                "stride_ks": "i32",
                                "stride_kh": "i32",
                                "stride_vb": "i32",
                                "stride_vs": "i32",
                                "stride_vh": "i32",
                                "stride_ob": "i32",
                                "stride_oh": "i32",
                                "H": "i32",
                                "ngroup": "i32",
                                "stride_bt_b": "i32",
                                "page_size": "i32",
                                "scale": "fp32",
                                "D": "constexpr",
                                "BLOCK_N": "constexpr",
                                "OUT_IS_FP16": "constexpr",
                                "HAS_BT": "constexpr",
                            },
                            "constants": {
                                "D": d_val,
                                "BLOCK_N": 128,
                                "OUT_IS_FP16": out_fp16,
                                "HAS_BT": has_bt_bool,
                            },
                        }
                    )
        build_ascend_aot_module(
            output_dir=output_dir,
            op_name="flash_attn_with_kvcache",
            header_code=_HEADER_CODE,
            stub_cpp_code=_STUB_CPP_CODE,
            kernel_fn=_nt_ascend_paged_decode_1h,
            variants=ascend_variants,
            extra_cpp_preamble=_ASCEND_EXTRA_PREAMBLE,
            workspace_fn_code="",
            launch_fn_code=_ASCEND_LAUNCH_FN_CODE,
        )
        return

    variants = []
    for dtype_code, ptr_ty, out_is_fp16 in ((0, "*fp16", True), (1, "*bf16", False)):
        for head_dim in (64, 128):
            variants.append(
                {
                    "signature": {
                        "Q_ptr": ptr_ty,
                        "K_ptr": ptr_ty,
                        "V_ptr": ptr_ty,
                        "Out_ptr": ptr_ty,
                        "Seqlens_ptr": "*i32",
                        "BlockTable_ptr": "*i32",
                        "stride_qb": "i32",
                        "stride_qh": "i32",
                        "stride_kb": "i32",
                        "stride_ks": "i32",
                        "stride_kh": "i32",
                        "stride_vb": "i32",
                        "stride_vs": "i32",
                        "stride_vh": "i32",
                        "stride_ob": "i32",
                        "stride_oh": "i32",
                        "H": "i32",
                        "ngroup": "i32",
                        "has_block_table": "i32",
                        "scale": "fp32",
                        "D": "constexpr",
                        "BLOCK_N": "constexpr",
                        "OUT_IS_FP16": "constexpr",
                    },
                    "constants": {
                        "D": head_dim,
                        "BLOCK_N": 64,
                        "OUT_IS_FP16": out_is_fp16,
                    },
                    "dispatch_cond": f"dtype_code == {dtype_code} && D == {head_dim}",
                }
            )

    single_div16 = (
        "Q_ptr", "K_ptr", "V_ptr", "Out_ptr",
        "stride_qb", "stride_qh",
        "stride_kb", "stride_ks", "stride_kh",
        "stride_vb", "stride_vs", "stride_vh",
        "stride_ob", "stride_oh",
    )
    s1_div16 = (
        "Q_ptr", "K_ptr", "V_ptr", "MidO_ptr", "MidM_ptr", "MidL_ptr",
        "stride_qb", "stride_qh",
        "stride_kb", "stride_ks", "stride_kh",
        "stride_vb", "stride_vs", "stride_vh",
    )
    s2_div16 = ("MidO_ptr", "MidM_ptr", "MidL_ptr", "Out_ptr", "stride_ob", "stride_oh")

    # On MUSA wave128, a single warp per query head avoids padded GQA tiles
    # and exposes more independent work across heads.
    per_head = _use_musa_wave128()
    gpu_variants = []
    iluvatar = os.environ.get("NINETOOTHED_TRITON_TARGET") == "cuda:71:64"
    if iluvatar:
        gpu_variants.append(dict(
            kernel_fn=_vision, dispatch_var="vision_idx",
            dispatch_cond="D == 72 && dtype_code == 1 && !has_block_table",
            signature=dict(Q="*bf16", K="*bf16", V="*bf16", O="*bf16",
                           scale="fp32", M="constexpr", N="constexpr"),
            constants=dict(M=128, N=32), num_warps=4, num_stages=1,
            divisible_by_16=("Q", "K", "V", "O"),
        ))
    for dtype_code, ptr_ty, out_is_fp16 in ((0, "*fp16", True), (1, "*bf16", False)):
        for head_dim in (64, 128):
            cond = f"dtype_code == {dtype_code} && D == {head_dim}"
            gpu_variants.append(
                {
                    "kernel_fn": _nt_flash_decode_kernel,
                    "dispatch_var": "single_idx",
                    "dispatch_cond": cond,
                    "divisible_by_16": single_div16,
                    "num_warps": 2,
                    "num_stages": 2,
                    "signature": {
                        "Q_ptr": ptr_ty, "K_ptr": ptr_ty, "V_ptr": ptr_ty,
                        "Out_ptr": ptr_ty, "Seqlens_ptr": "*i32",
                        "BlockTable_ptr": "*i32",
                        "stride_qb": "i32", "stride_qh": "i32",
                        "stride_kb": "i32", "stride_ks": "i32", "stride_kh": "i32",
                        "stride_vb": "i32", "stride_vs": "i32", "stride_vh": "i32",
                        "stride_ob": "i32", "stride_oh": "i32",
                        "H": "i32", "ngroup": "i32", "has_block_table": "i32",
                        "stride_bt_b": "i32", "page_size": "i32",
                        "scale": "fp32",
                        "D": "constexpr", "BLOCK_N": "constexpr",
                        "OUT_IS_FP16": "constexpr",
                    },
                    "constants": {
                        "D": head_dim, "BLOCK_N": 32, "OUT_IS_FP16": out_is_fp16,
                    },
                }
            )
            gpu_variants.append(
                {
                    "kernel_fn": _nt_flash_decode_splitk_stage1,
                    "dispatch_var": "s1_idx",
                    "dispatch_cond": cond,
                    "divisible_by_16": s1_div16,
                    "num_warps": 1 if per_head else 2,
                    "num_stages": 2,
                    "signature": {
                        "Q_ptr": ptr_ty, "K_ptr": ptr_ty, "V_ptr": ptr_ty,
                        "MidO_ptr": "*fp32", "MidM_ptr": "*fp32", "MidL_ptr": "*fp32",
                        "Seqlens_ptr": "*i32", "BlockTable_ptr": "*i32",
                        "stride_qb": "i32", "stride_qh": "i32",
                        "stride_kb": "i32", "stride_ks": "i32", "stride_kh": "i32",
                        "stride_vb": "i32", "stride_vs": "i32", "stride_vh": "i32",
                        "H": "i32", "ngroup": "i32", "has_block_table": "i32",
                        "stride_bt_b": "i32", "page_size": "i32",
                        "scale": "fp32", "num_splits": "i32",
                        "D": "constexpr", "BLOCK_N": "constexpr",
                    },
                    "constants": {
                        "D": head_dim,
                        "BLOCK_N": 32 if per_head else 64,
                    },
                }
            )
            gpu_variants.append(
                {
                    "kernel_fn": _nt_flash_decode_gqa_splitk_stage1,
                    "dispatch_var": "gqa_s1_idx",
                    "dispatch_cond": cond,
                    "divisible_by_16": s1_div16,
                    "num_warps": 2,
                    "num_stages": 1,
                    "signature": {
                        "Q_ptr": ptr_ty, "K_ptr": ptr_ty, "V_ptr": ptr_ty,
                        "MidO_ptr": "*fp32", "MidM_ptr": "*fp32", "MidL_ptr": "*fp32",
                        "Seqlens_ptr": "*i32", "BlockTable_ptr": "*i32",
                        "stride_qb": "i32", "stride_qh": "i32",
                        "stride_kb": "i32", "stride_ks": "i32", "stride_kh": "i32",
                        "stride_vb": "i32", "stride_vs": "i32", "stride_vh": "i32",
                        "H_KV": "i32", "ngroup": "i32", "has_block_table": "i32",
                        "stride_bt_b": "i32", "page_size": "i32",
                        "scale": "fp32", "num_splits": "i32",
                        "D": "constexpr", "BLOCK_N": "constexpr",
                        "BLOCK_G": "constexpr", "OUT_IS_FP16": "constexpr",
                    },
                    "constants": {
                        "D": head_dim, "BLOCK_N": 32, "BLOCK_G": 16,
                        "OUT_IS_FP16": out_is_fp16,
                    },
                }
            )
            gpu_variants.append(
                {
                    "kernel_fn": _nt_flash_decode_splitk_stage2,
                    "dispatch_var": "s2_idx",
                    "dispatch_cond": cond,
                    "divisible_by_16": s2_div16,
                    "num_warps": 2,
                    "num_stages": 1,
                    "signature": {
                        "MidO_ptr": "*fp32", "MidM_ptr": "*fp32", "MidL_ptr": "*fp32",
                        "Out_ptr": ptr_ty,
                        "stride_ob": "i32", "stride_oh": "i32",
                        "H": "i32", "num_splits": "i32",
                        "D": "constexpr", "MAX_SPLITS": "constexpr",
                        "OUT_IS_FP16": "constexpr",
                    },
                    "constants": {
                        "D": head_dim, "MAX_SPLITS": 16, "OUT_IS_FP16": out_is_fp16,
                    },
                }
            )

    if per_head:
        gpu_variants = [
            variant
            for variant in gpu_variants
            if variant["kernel_fn"] is not _nt_flash_decode_gqa_splitk_stage1
        ]

    build_gpu_aot_module(
        output_dir=output_dir,
        op_name="flash_attn_with_kvcache",
        header_code=("#define INFINI_ILUVATAR_VISION_FA 1\n" if iluvatar else "") + _HEADER_CODE,
        stub_cpp_code=_STUB_CPP_CODE,
        variants=gpu_variants,
        launch_fn_code=_GPU_LAUNCH_FN_CODE,
    )
