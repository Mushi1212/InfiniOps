from contextlib import suppress

with suppress(ImportError, OSError):
    import torch  # noqa: F401

import triton.language as tl
from ninetoothed.backends.materializers.triton import build_gpu_aot_module

import triton


@triton.jit
def _nt_flash_varlen_short_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    CuSeqlensQ_ptr,
    CuSeqlensK_ptr,
    BlockTable_ptr,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_os,
    stride_oh,
    H,
    ngroup,
    has_block_table,
    stride_bt_b,
    page_size,
    scale,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    h_kv = h // ngroup

    q_start = tl.load(CuSeqlensQ_ptr + b)
    q_end = tl.load(CuSeqlensQ_ptr + b + 1)
    q_len = q_end - q_start

    m_start = pid_m * BLOCK_M

    if m_start >= q_len:
        return

    k_start = tl.load(CuSeqlensK_ptr + b)
    k_end = tl.load(CuSeqlensK_ptr + b + 1)
    k_len = k_end - k_start

    offs_m = m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < q_len
    offs_d = tl.arange(0, D)
    tl.max_contiguous(offs_d, D)

    q_raw = tl.load(
        Q_ptr
        + (q_start + offs_m)[:, None] * stride_qs
        + h * stride_qh
        + offs_d[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )
    q = q_raw.to(tl.float16) if OUT_IS_FP16 else q_raw.to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    causal_offset = k_len - q_len
    max_n = tl.minimum(k_len, m_start + BLOCK_M + causal_offset)

    for start_n in range(0, max_n, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        if has_block_table != 0:
            logical_block = start_n // page_size
            page_off = start_n % page_size
            block_idx = tl.load(BlockTable_ptr + b * stride_bt_b + logical_block)
            k_base = K_ptr + block_idx * stride_kb + h_kv * stride_kh
            v_base = V_ptr + block_idx * stride_vb + h_kv * stride_vh
            kv_offs = page_off + tl.arange(0, BLOCK_N)
        else:
            k_base = K_ptr + k_start * stride_ks + h_kv * stride_kh
            v_base = V_ptr + k_start * stride_vs + h_kv * stride_vh
            kv_offs = offs_n

        mask_n = offs_n < k_len
        k = tl.load(
            k_base + kv_offs[:, None] * stride_ks + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        causal_mask = mask_n[None, :] & (
            offs_n[None, :] <= (offs_m[:, None] + causal_offset)
        )
        scores = tl.where(causal_mask, scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        has_valid = m_new > -float("inf")
        m_safe = tl.where(has_valid, m_new, 0.0)
        alpha = tl.where(has_valid, tl.exp(m_i - m_safe), 0.0)
        p = tl.where(causal_mask, tl.exp(scores - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v = tl.load(
            v_base + kv_offs[:, None] * stride_vs + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        p_cast = p.to(tl.float16) if OUT_IS_FP16 else p.to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_cast, v).to(tl.float32)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_f32 = acc * inv_l[:, None]
    out = out_f32.to(tl.float16) if OUT_IS_FP16 else out_f32.to(tl.bfloat16)
    tl.store(
        Out_ptr
        + (q_start + offs_m)[:, None] * stride_os
        + h * stride_oh
        + offs_d[None, :],
        out,
        mask=mask_m[:, None],
    )


_HEADER_CODE = """#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_GEN_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_GEN_H_

#include <cstdint>

extern "C" int launch_infini_ops_ninetoothed_flash_attn_varlen_func(
    void* stream, const void* q, const void* k, const void* v,
    void* out, const void* cu_seqlens_q, const void* cu_seqlens_k,
    const void* block_table,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t max_seqlen_q,
    int32_t stride_qs, int32_t stride_qh,
    int32_t stride_kb, int32_t stride_ks, int32_t stride_kh,
    int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_os, int32_t stride_oh,
    int32_t has_block_table, int32_t stride_bt_b, int32_t page_size,
    float scale);

#endif
"""

_STUB_CPP_CODE = """#include "flash_attn_varlen_func/infini_ops_ninetoothed_flash_attn_varlen_func.h"
extern "C" int launch_infini_ops_ninetoothed_flash_attn_varlen_func(
    void*, const void*, const void*, const void*, void*, const void*,
    const void*, const void*, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    float) {
  return -1;
}
"""

_GPU_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_flash_attn_varlen_func(
    void* stream, const void* q, const void* k, const void* v,
    void* out, const void* cu_seqlens_q, const void* cu_seqlens_k,
    const void* block_table,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t max_seqlen_q,
    int32_t stride_qs, int32_t stride_qh,
    int32_t stride_kb, int32_t stride_ks, int32_t stride_kh,
    int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_os, int32_t stride_oh,
    int32_t has_block_table, int32_t stride_bt_b, int32_t page_size,
    float scale) {{
  int varlen_idx = -1;
{dispatch_cases}
  if (varlen_idx < 0) return -1;

  int32_t ngroup = H / H_KV;
  void* q_arg = const_cast<void*>(q);
  void* k_arg = const_cast<void*>(k);
  void* v_arg = const_cast<void*>(v);
  void* o_arg = out;
  void* cuq_arg = const_cast<void*>(cu_seqlens_q);
  void* cuk_arg = const_cast<void*>(cu_seqlens_k);
  void* bt_arg = const_cast<void*>(block_table ? block_table : cu_seqlens_q);

  void* args[] = {{
      &q_arg, &k_arg, &v_arg, &o_arg, &cuq_arg, &cuk_arg, &bt_arg,
      &stride_qs, &stride_qh,
      &stride_kb, &stride_ks, &stride_kh,
      &stride_vb, &stride_vs, &stride_vh,
      &stride_os, &stride_oh,
      &H, &ngroup, &has_block_table, &stride_bt_b, &page_size, &scale,
  }};
  const uint32_t grid_x = static_cast<uint32_t>(B * H);
  const uint32_t grid_y = static_cast<uint32_t>((max_seqlen_q + 31) / 32);
  return LaunchVariant(varlen_idx, stream, grid_x, grid_y, 1,
                       args, sizeof(args) / sizeof(args[0]));
}}"""


def build(output_dir):
    div16 = (
        "Q_ptr",
        "K_ptr",
        "V_ptr",
        "Out_ptr",
        "stride_qs",
        "stride_qh",
        "stride_kb",
        "stride_ks",
        "stride_kh",
        "stride_vb",
        "stride_vs",
        "stride_vh",
        "stride_os",
        "stride_oh",
    )
    gpu_variants = []

    for dtype_code, ptr_ty, out_is_fp16 in ((0, "*fp16", True), (1, "*bf16", False)):
        for head_dim in (64, 128):
            gpu_variants.append(
                {
                    "kernel_fn": _nt_flash_varlen_short_kernel,
                    "dispatch_var": "varlen_idx",
                    "dispatch_cond": f"dtype_code == {dtype_code} && D == {head_dim}",
                    "enable_musa_mma": not out_is_fp16 and head_dim == 128,
                    "divisible_by_16": div16,
                    "num_warps": 2,
                    "num_stages": 1,
                    "signature": {
                        "Q_ptr": ptr_ty,
                        "K_ptr": ptr_ty,
                        "V_ptr": ptr_ty,
                        "Out_ptr": ptr_ty,
                        "CuSeqlensQ_ptr": "*i32",
                        "CuSeqlensK_ptr": "*i32",
                        "BlockTable_ptr": "*i32",
                        "stride_qs": "i32",
                        "stride_qh": "i32",
                        "stride_kb": "i32",
                        "stride_ks": "i32",
                        "stride_kh": "i32",
                        "stride_vb": "i32",
                        "stride_vs": "i32",
                        "stride_vh": "i32",
                        "stride_os": "i32",
                        "stride_oh": "i32",
                        "H": "i32",
                        "ngroup": "i32",
                        "has_block_table": "i32",
                        "stride_bt_b": "i32",
                        "page_size": "i32",
                        "scale": "fp32",
                        "D": "constexpr",
                        "BLOCK_M": "constexpr",
                        "BLOCK_N": "constexpr",
                        "OUT_IS_FP16": "constexpr",
                    },
                    "constants": {
                        "D": head_dim,
                        "BLOCK_M": 32,
                        "BLOCK_N": 32,
                        "OUT_IS_FP16": out_is_fp16,
                    },
                }
            )

    build_gpu_aot_module(
        output_dir=output_dir,
        op_name="flash_attn_varlen_func",
        header_code=_HEADER_CODE,
        stub_cpp_code=_STUB_CPP_CODE,
        variants=gpu_variants,
        launch_fn_code=_GPU_LAUNCH_FN_CODE,
    )
