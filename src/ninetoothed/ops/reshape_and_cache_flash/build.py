import os
import triton
import triton.language as tl

from ninetoothed.backends.materializers.triton import build_gpu_aot_module


@triton.jit
def _nt_reshape_and_cache_flash_kernel(
    K_ptr,
    V_ptr,
    Slot_ptr,
    K_cache_ptr,
    V_cache_ptr,
    k_tok_stride,
    v_tok_stride,
    k_blk_stride,
    k_page_stride,
    v_blk_stride,
    v_page_stride,
    block_size,
    total_elems,
    BLOCK_N: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    blk_n = tl.program_id(1)
    slot = tl.load(Slot_ptr + tok).to(tl.int64)
    if slot < 0:
        return

    phys_blk = slot // block_size
    blk_off = slot % block_size
    offs = blk_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < total_elems

    k_src = K_ptr + tok * k_tok_stride + offs
    v_src = V_ptr + tok * v_tok_stride + offs
    k_dst = K_cache_ptr + phys_blk * k_blk_stride + blk_off * k_page_stride + offs
    v_dst = V_cache_ptr + phys_blk * v_blk_stride + blk_off * v_page_stride + offs

    k_val = tl.load(k_src, mask=mask)
    v_val = tl.load(v_src, mask=mask)
    tl.store(k_dst, k_val, mask=mask)
    tl.store(v_dst, v_val, mask=mask)


_HEADER_CODE = """#ifndef INFINI_OPS_NINETOOTHED_RESHAPE_AND_CACHE_FLASH_GENERATED_H_
#define INFINI_OPS_NINETOOTHED_RESHAPE_AND_CACHE_FLASH_GENERATED_H_

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

int launch_infini_ops_ninetoothed_reshape_and_cache_flash(
    void* stream, const void* k_ptr, const void* v_ptr, const void* slot_ptr,
    void* k_cache_ptr, void* v_cache_ptr, int64_t num_tokens,
    int64_t k_tok_stride, int64_t v_tok_stride, int64_t k_blk_stride,
    int64_t k_page_stride, int64_t v_blk_stride, int64_t v_page_stride,
    int64_t block_size, int64_t total_elems, int dtype_code);

#ifdef __cplusplus
}
#endif

#endif
"""

_STUB_CPP_CODE = """#include "reshape_and_cache_flash/infini_ops_ninetoothed_reshape_and_cache_flash.h"

extern "C" int launch_infini_ops_ninetoothed_reshape_and_cache_flash(
    void*, const void*, const void*, const void*, void*, void*, int64_t,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    int) {
  return 1;
}
"""

_GPU_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_reshape_and_cache_flash(
    void* stream, const void* k_ptr, const void* v_ptr, const void* slot_ptr,
    void* k_cache_ptr, void* v_cache_ptr, int64_t num_tokens,
    int64_t k_tok_stride, int64_t v_tok_stride, int64_t k_blk_stride,
    int64_t k_page_stride, int64_t v_blk_stride, int64_t v_page_stride,
    int64_t block_size, int64_t total_elems, int dtype_code) {{
  if (num_tokens <= 0 || total_elems <= 0) {{
    return (num_tokens == 0 || total_elems == 0) ? 0 : 1;
  }}
  int kernel_idx = -1;
{dispatch_cases}
  if (kernel_idx < 0) {{
    return 1;
  }}
  void* k_arg = const_cast<void*>(k_ptr);
  void* v_arg = const_cast<void*>(v_ptr);
  void* slot_arg = const_cast<void*>(slot_ptr);
  void* kc_arg = k_cache_ptr;
  void* vc_arg = v_cache_ptr;
  int64_t kts_arg = k_tok_stride;
  int64_t vts_arg = v_tok_stride;
  int64_t kbs_arg = k_blk_stride;
  int64_t kps_arg = k_page_stride;
  int64_t vbs_arg = v_blk_stride;
  int64_t vps_arg = v_page_stride;
  int64_t bs_arg = block_size;
  int32_t te_arg = static_cast<int32_t>(total_elems);
  void* args[] = {{
      &k_arg, &v_arg, &slot_arg, &kc_arg, &vc_arg,
      &kts_arg, &vts_arg, &kbs_arg, &kps_arg, &vbs_arg, &vps_arg,
      &bs_arg, &te_arg,
  }};
  const uint32_t grid_x = static_cast<uint32_t>(num_tokens);
  const uint32_t grid_y = static_cast<uint32_t>((total_elems + 511) / 512);
  return LaunchVariant(kernel_idx, stream, grid_x, grid_y, 1,
                       args, sizeof(args) / sizeof(args[0]));
}}"""


def build(output_dir):
    try:
        backend = getattr(
            triton.runtime.driver.active.get_current_target(), "backend", ""
        )
    except Exception:
        backend = ""
    is_wave64 = (
        backend in ("metax", "maca")
        or bool(os.environ.get("MACA_PATH"))
        or "64" in os.environ.get("NINETOOTHED_TRITON_TARGET", "")
    )
    num_warps = 1 if is_wave64 else 2

    div16 = (
        "K_ptr",
        "V_ptr",
        "K_cache_ptr",
        "V_cache_ptr",
        "k_tok_stride",
        "v_tok_stride",
        "k_blk_stride",
        "k_page_stride",
        "v_blk_stride",
        "v_page_stride",
        "total_elems",
    )
    gpu_variants = []
    for dtype_code, ptr_ty in ((0, "*fp16"), (1, "*bf16"), (2, "*fp32")):
        gpu_variants.append(
            {
                "kernel_fn": _nt_reshape_and_cache_flash_kernel,
                "dispatch_var": "kernel_idx",
                "dispatch_cond": f"dtype_code == {dtype_code}",
                "divisible_by_16": div16,
                "num_warps": num_warps,
                "num_stages": 1,
                "signature": {
                    "K_ptr": ptr_ty,
                    "V_ptr": ptr_ty,
                    "Slot_ptr": "*i64",
                    "K_cache_ptr": ptr_ty,
                    "V_cache_ptr": ptr_ty,
                    "k_tok_stride": "i64",
                    "v_tok_stride": "i64",
                    "k_blk_stride": "i64",
                    "k_page_stride": "i64",
                    "v_blk_stride": "i64",
                    "v_page_stride": "i64",
                    "block_size": "i64",
                    "total_elems": "i32",
                    "BLOCK_N": "constexpr",
                },
                "constants": {
                    "BLOCK_N": 512,
                },
            }
        )

    build_gpu_aot_module(
        output_dir=output_dir,
        op_name="reshape_and_cache_flash",
        header_code=_HEADER_CODE,
        stub_cpp_code=_STUB_CPP_CODE,
        variants=gpu_variants,
        launch_fn_code=_GPU_LAUNCH_FN_CODE,
    )
