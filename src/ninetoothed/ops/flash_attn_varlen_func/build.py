try:
    import torch  # noqa: F401
    import torch_npu  # noqa: F401
except Exception:
    pass
import triton
import triton.language as tl

from ninetoothed.backends.materializers.triton import build_ascend_aot_module


@triton.jit
def _nt_flash_varlen_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    CuQ_ptr,
    CuK_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ot,
    stride_oh,
    H,
    ngroup,
    num_m_blocks,
    causal,
    scale,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
):
    pid = tl.program_id(0)
    m_block = pid % num_m_blocks
    bh = pid // num_m_blocks
    b = bh // H
    h = bh % H
    h_kv = h // ngroup

    q_start = tl.load(CuQ_ptr + b)
    q_end = tl.load(CuQ_ptr + b + 1)
    k_start = tl.load(CuK_ptr + b)
    k_end = tl.load(CuK_ptr + b + 1)
    seqlen_q = q_end - q_start
    seqlen_k = k_end - k_start

    start_m = m_block * BLOCK_M
    if start_m >= seqlen_q:
        return

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < seqlen_q

    q = tl.load(
        Q_ptr + (q_start + offs_m[:, None]) * stride_qt + h * stride_qh + offs_d[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )

    causal_offset = seqlen_k - seqlen_q
    n_limit = (
        tl.minimum(seqlen_k, start_m + BLOCK_M + causal_offset)
        if causal != 0
        else seqlen_k
    )

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    k_base = K_ptr + k_start * stride_kt + h_kv * stride_kh
    v_base = V_ptr + k_start * stride_vt + h_kv * stride_vh

    for start_n in range(0, n_limit, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seqlen_k
        k = tl.load(
            k_base + offs_n[:, None] * stride_kt + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        if causal != 0:
            causal_mask = (offs_n[None, :] <= (offs_m[:, None] + causal_offset)) & mask_n[None, :]
            qk = tl.where(causal_mask, qk, -float("inf"))
        else:
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(
            v_base + offs_n[:, None] * stride_vt + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        p_cast = p.to(tl.float16) if OUT_IS_FP16 else p.to(tl.bfloat16)
        acc = acc + tl.dot(p_cast, v).to(tl.float32)
        m_i = m_new

    out_f32 = acc / l_i[:, None]
    out = out_f32.to(tl.float16) if OUT_IS_FP16 else out_f32.to(tl.bfloat16)
    tl.store(
        Out_ptr + (q_start + offs_m[:, None]) * stride_ot + h * stride_oh + offs_d[None, :],
        out,
        mask=mask_m[:, None],
    )


_HEADER_CODE = """#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_GEN_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_VARLEN_FUNC_GEN_H_

#include <cstdint>

extern "C" uint64_t workspace_infini_ops_ninetoothed_flash_attn_varlen_func(
    int32_t B, int32_t H, int32_t max_seqlen_q, int32_t D, int32_t dtype_code);

extern "C" int launch_infini_ops_ninetoothed_flash_attn_varlen_func(
    void* stream, void* workspace, const void* q, const void* k, const void* v,
    void* out, const void* cu_q, const void* cu_k,
    int32_t B, int32_t H, int32_t H_KV, int32_t max_seqlen_q, int32_t D,
    int32_t dtype_code,
    int32_t stride_qt, int32_t stride_qh,
    int32_t stride_kt, int32_t stride_kh,
    int32_t stride_vt, int32_t stride_vh,
    int32_t stride_ot, int32_t stride_oh,
    int32_t causal, float scale);

#endif
"""

_STUB_CPP_CODE = """#include "flash_attn_varlen_func/infini_ops_ninetoothed_flash_attn_varlen_func.h"
extern "C" uint64_t workspace_infini_ops_ninetoothed_flash_attn_varlen_func(
    int32_t, int32_t, int32_t, int32_t, int32_t) {
  return 0;
}
extern "C" int launch_infini_ops_ninetoothed_flash_attn_varlen_func(
    void*, void*, const void*, const void*, const void*, void*, const void*,
    const void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, float) {
  return -1;
}
"""

_WORKSPACE_FN_CODE = """extern "C" uint64_t workspace_infini_ops_ninetoothed_flash_attn_varlen_func(
    int32_t B, int32_t H, int32_t max_seqlen_q, int32_t D, int32_t dtype_code) {{
  uint64_t ws_per_block = 0;
{ws_cases}
  const uint64_t num_m_blocks = static_cast<uint64_t>((max_seqlen_q + 63) / 64);
  const uint64_t grid_x = static_cast<uint64_t>(B) * static_cast<uint64_t>(H) * num_m_blocks;
  return ws_per_block * grid_x;
}}"""

_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_flash_attn_varlen_func(
    void* stream, void* workspace, const void* q, const void* k, const void* v,
    void* out, const void* cu_q, const void* cu_k,
    int32_t B, int32_t H, int32_t H_KV, int32_t max_seqlen_q, int32_t D,
    int32_t dtype_code,
    int32_t stride_qt, int32_t stride_qh,
    int32_t stride_kt, int32_t stride_kh,
    int32_t stride_vt, int32_t stride_vh,
    int32_t stride_ot, int32_t stride_oh,
    int32_t causal, float scale) {{
  EnsureRegistered();
  const void* stub = nullptr;
{dispatch_cases}
  if (!stub) return -1;

  void* ffts_addr = nullptr;
  uint32_t ffts_len = 0;
  if (rtGetC2cCtrlAddr(reinterpret_cast<uint64_t*>(&ffts_addr), &ffts_len) != 0) {{
    return -2;
  }}

  const int32_t num_m_blocks = (max_seqlen_q + 63) / 64;
  const int32_t grid_x = B * H * num_m_blocks;
  const int32_t ngroup = H / H_KV;

  struct __attribute__((packed)) Args {{
    void* ffts_addr __attribute__((aligned(8)));
    void* syncBlockLock __attribute__((aligned(8)));
    void* workspace_addr __attribute__((aligned(8)));
    const void* Q_ptr __attribute__((aligned(8)));
    const void* K_ptr __attribute__((aligned(8)));
    const void* V_ptr __attribute__((aligned(8)));
    void* Out_ptr __attribute__((aligned(8)));
    const void* CuQ_ptr __attribute__((aligned(8)));
    const void* CuK_ptr __attribute__((aligned(8)));
    int32_t stride_qt __attribute__((aligned(4)));
    int32_t stride_qh __attribute__((aligned(4)));
    int32_t stride_kt __attribute__((aligned(4)));
    int32_t stride_kh __attribute__((aligned(4)));
    int32_t stride_vt __attribute__((aligned(4)));
    int32_t stride_vh __attribute__((aligned(4)));
    int32_t stride_ot __attribute__((aligned(4)));
    int32_t stride_oh __attribute__((aligned(4)));
    int32_t H __attribute__((aligned(4)));
    int32_t ngroup __attribute__((aligned(4)));
    int32_t num_m_blocks __attribute__((aligned(4)));
    int32_t causal __attribute__((aligned(4)));
    float scale __attribute__((aligned(4)));
    int32_t gridX __attribute__((aligned(4)));
    int32_t gridY __attribute__((aligned(4)));
    int32_t gridZ __attribute__((aligned(4)));
  }};

  Args args{{
      ffts_addr, nullptr, workspace,
      q, k, v, out, cu_q, cu_k,
      stride_qt, stride_qh,
      stride_kt, stride_kh,
      stride_vt, stride_vh,
      stride_ot, stride_oh,
      H, ngroup, num_m_blocks, causal, scale,
      grid_x, 1, 1}};

  return rtKernelLaunch(stub, static_cast<uint32_t>(grid_x), &args,
                        sizeof(args), nullptr, static_cast<rtStream_t>(stream));
}}"""


def build(output_dir):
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
                        "CuQ_ptr": "*i32",
                        "CuK_ptr": "*i32",
                        "stride_qt": "i32",
                        "stride_qh": "i32",
                        "stride_kt": "i32",
                        "stride_kh": "i32",
                        "stride_vt": "i32",
                        "stride_vh": "i32",
                        "stride_ot": "i32",
                        "stride_oh": "i32",
                        "H": "i32",
                        "ngroup": "i32",
                        "num_m_blocks": "i32",
                        "causal": "i32",
                        "scale": "fp32",
                        "D": "constexpr",
                        "BLOCK_M": "constexpr",
                        "BLOCK_N": "constexpr",
                        "OUT_IS_FP16": "constexpr",
                    },
                    "constants": {
                        "D": head_dim,
                        "BLOCK_M": 64,
                        "BLOCK_N": 64,
                        "OUT_IS_FP16": out_is_fp16,
                    },
                    "dispatch_cond": f"dtype_code == {dtype_code} && D == {head_dim}",
                }
            )

    build_ascend_aot_module(
        output_dir=output_dir,
        op_name="flash_attn_varlen_func",
        header_code=_HEADER_CODE,
        stub_cpp_code=_STUB_CPP_CODE,
        kernel_fn=_nt_flash_varlen_kernel,
        variants=variants,
        extra_cpp_preamble="",
        workspace_fn_code=_WORKSPACE_FN_CODE,
        launch_fn_code=_LAUNCH_FN_CODE,
    )
