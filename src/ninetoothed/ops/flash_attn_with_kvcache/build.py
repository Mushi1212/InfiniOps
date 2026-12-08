try:
    import torch  # noqa: F401
    import torch_npu  # noqa: F401
except Exception:
    pass
import triton
import triton.language as tl

from ninetoothed.backends.materializers.triton import build_ascend_aot_module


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
    block_idx = tl.load(BlockTable_ptr + b) if has_block_table != 0 else b

    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    k_base = K_ptr + block_idx * stride_kb + h_kv * stride_kh
    v_base = V_ptr + block_idx * stride_vb + h_kv * stride_vh

    for start_n in range(0, seqlen, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seqlen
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

    out_f32 = acc / l_i
    out = out_f32.to(tl.float16) if OUT_IS_FP16 else out_f32.to(tl.bfloat16)
    tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d, out)


_HEADER_CODE = """#ifndef INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_GEN_H_
#define INFINI_OPS_NINETOOTHED_FLASH_ATTN_WITH_KVCACHE_GEN_H_

#include <cstdint>

extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void* stream, const void* q, const void* k_cache, const void* v_cache,
    void* out, const void* seqlens, const void* block_table,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t stride_qb, int32_t stride_qh,
    int32_t stride_kb, int32_t stride_ks, int32_t stride_kh,
    int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_ob, int32_t stride_oh,
    float scale, int32_t has_block_table);

#endif
"""

_STUB_CPP_CODE = """#include "flash_attn_with_kvcache/infini_ops_ninetoothed_flash_attn_with_kvcache.h"
extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void*, const void*, const void*, const void*, void*, const void*,
    const void*, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t) {
  return -1;
}
"""

_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_flash_attn_with_kvcache(
    void* stream, const void* q, const void* k_cache, const void* v_cache,
    void* out, const void* seqlens, const void* block_table,
    int32_t B, int32_t H, int32_t H_KV, int32_t D, int32_t dtype_code,
    int32_t stride_qb, int32_t stride_qh,
    int32_t stride_kb, int32_t stride_ks, int32_t stride_kh,
    int32_t stride_vb, int32_t stride_vs, int32_t stride_vh,
    int32_t stride_ob, int32_t stride_oh,
    float scale, int32_t has_block_table) {{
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

    build_ascend_aot_module(
        output_dir=output_dir,
        op_name="flash_attn_with_kvcache",
        header_code=_HEADER_CODE,
        stub_cpp_code=_STUB_CPP_CODE,
        kernel_fn=_nt_flash_decode_kernel,
        variants=variants,
        extra_cpp_preamble="",
        workspace_fn_code="",
        launch_fn_code=_LAUNCH_FN_CODE,
    )
