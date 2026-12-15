import os
import triton
import triton.language as tl

from ninetoothed.backends.materializers.triton import build_gpu_aot_module


@triton.jit
def _nt_fused_add_rms_norm_kernel(
    In_ptr,
    Res_ptr,
    Weight_ptr,
    in_row_stride,
    res_row_stride,
    D,
    eps,
    has_weight,
    BLOCK_D: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    in_row = In_ptr + row * in_row_stride
    res_row = Res_ptr + row * res_row_stride

    x = tl.load(in_row + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_row + offs, mask=mask, other=0.0).to(tl.float32)
    s = x + r

    if OUT_DTYPE == 0:
        r_out = s.to(tl.float16)
        r_f32 = r_out.to(tl.float32)
    elif OUT_DTYPE == 1:
        r_out = s.to(tl.bfloat16)
        r_f32 = r_out.to(tl.float32)
    else:
        r_out = s
        r_f32 = s

    tl.store(res_row + offs, r_out, mask=mask)

    ss = tl.sum(r_f32 * r_f32, axis=0)
    inv_rms = tl.rsqrt(ss / D.to(tl.float32) + eps)
    out_f32 = r_f32 * inv_rms

    if has_weight != 0:
        w = tl.load(Weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out_f32 = out_f32 * w

    if OUT_DTYPE == 0:
        out_val = out_f32.to(tl.float16)
    elif OUT_DTYPE == 1:
        out_val = out_f32.to(tl.bfloat16)
    else:
        out_val = out_f32

    tl.store(in_row + offs, out_val, mask=mask)


_HEADER_CODE = """#ifndef INFINI_OPS_NINETOOTHED_FUSED_ADD_RMS_NORM_GENERATED_H_
#define INFINI_OPS_NINETOOTHED_FUSED_ADD_RMS_NORM_GENERATED_H_

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

int launch_infini_ops_ninetoothed_fused_add_rms_norm(
    void* stream, void* in_ptr, void* res_ptr, const void* weight_ptr,
    int64_t num_rows, int64_t in_row_stride, int64_t res_row_stride,
    int64_t D, float eps, int32_t has_weight, int dtype_code);

#ifdef __cplusplus
}
#endif

#endif
"""

_STUB_CPP_CODE = """#include "fused_add_rms_norm/infini_ops_ninetoothed_fused_add_rms_norm.h"

extern "C" int launch_infini_ops_ninetoothed_fused_add_rms_norm(
    void*, void*, void*, const void*, int64_t, int64_t, int64_t, int64_t,
    float, int32_t, int) {
  return 1;
}
"""

_GPU_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_fused_add_rms_norm(
    void* stream, void* in_ptr, void* res_ptr, const void* weight_ptr,
    int64_t num_rows, int64_t in_row_stride, int64_t res_row_stride,
    int64_t D, float eps, int32_t has_weight, int dtype_code) {{
  if (num_rows <= 0 || D <= 0) {{
    return (num_rows == 0 || D == 0) ? 0 : 1;
  }}
  const int bucket = (D <= 1024) ? 0 : ((D <= 4096) ? 1 : 2);
  int kernel_idx = -1;
{dispatch_cases}
  if (kernel_idx < 0) {{
    return 1;
  }}
  void* in_arg = in_ptr;
  void* res_arg = res_ptr;
  void* weight_arg = const_cast<void*>(weight_ptr ? weight_ptr : in_ptr);
  int64_t in_stride_arg = in_row_stride;
  int64_t res_stride_arg = res_row_stride;
  int32_t d_arg = static_cast<int32_t>(D);
  float eps_arg = eps;
  int32_t has_weight_arg = has_weight;
  void* args[] = {{
      &in_arg, &res_arg, &weight_arg, &in_stride_arg, &res_stride_arg,
      &d_arg, &eps_arg, &has_weight_arg,
  }};
  const uint32_t grid_x = static_cast<uint32_t>(num_rows);
  return LaunchVariant(kernel_idx, stream, grid_x, 1, 1,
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

    buckets = (
        (0, 1024, 4),
        (1, 4096, 4 if is_wave64 else 8),
        (2, 8192, 4 if is_wave64 else 8),
    )
    div16 = ("In_ptr", "Res_ptr", "Weight_ptr", "in_row_stride", "res_row_stride", "D")
    gpu_variants = []
    for dtype_code, ptr_ty in ((0, "*fp16"), (1, "*bf16"), (2, "*fp32")):
        for bucket_id, block_d, num_warps in buckets:
            gpu_variants.append(
                {
                    "kernel_fn": _nt_fused_add_rms_norm_kernel,
                    "dispatch_var": "kernel_idx",
                    "dispatch_cond": (
                        f"dtype_code == {dtype_code} && bucket == {bucket_id}"
                    ),
                    "divisible_by_16": div16,
                    "num_warps": num_warps,
                    "num_stages": 1,
                    "signature": {
                        "In_ptr": ptr_ty,
                        "Res_ptr": ptr_ty,
                        "Weight_ptr": ptr_ty,
                        "in_row_stride": "i64",
                        "res_row_stride": "i64",
                        "D": "i32",
                        "eps": "fp32",
                        "has_weight": "i32",
                        "BLOCK_D": "constexpr",
                        "OUT_DTYPE": "constexpr",
                    },
                    "constants": {
                        "BLOCK_D": block_d,
                        "OUT_DTYPE": dtype_code,
                    },
                }
            )

    build_gpu_aot_module(
        output_dir=output_dir,
        op_name="fused_add_rms_norm",
        header_code=_HEADER_CODE,
        stub_cpp_code=_STUB_CPP_CODE,
        variants=gpu_variants,
        launch_fn_code=_GPU_LAUNCH_FN_CODE,
    )
