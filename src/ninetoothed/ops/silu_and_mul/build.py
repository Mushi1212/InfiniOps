import os
import triton
import triton.language as tl

from ninetoothed.backends.materializers.triton import build_gpu_aot_module


@triton.jit
def _nt_silu_and_mul_kernel(
    In_ptr,
    Out_ptr,
    in_row_stride,
    out_row_stride,
    H,
    BLOCK_N: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < H

    base_in = In_ptr + row.to(tl.int64) * in_row_stride
    base_out = Out_ptr + row.to(tl.int64) * out_row_stride

    gate = tl.load(base_in + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base_in + H + offs, mask=mask, other=0.0).to(tl.float32)
    out = gate * tl.sigmoid(gate) * up

    if OUT_DTYPE == 0:
        out_cast = out.to(tl.float16)
    elif OUT_DTYPE == 1:
        out_cast = out.to(tl.bfloat16)
    else:
        out_cast = out
    tl.store(base_out + offs, out_cast, mask=mask)


_HEADER_CODE = """#ifndef INFINI_OPS_NINETOOTHED_SILU_AND_MUL_GENERATED_H_
#define INFINI_OPS_NINETOOTHED_SILU_AND_MUL_GENERATED_H_

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

int launch_infini_ops_ninetoothed_silu_and_mul(
    void* stream, const void* in_ptr, void* out_ptr,
    int64_t num_rows, int64_t in_row_stride, int64_t out_row_stride,
    int64_t H, int dtype_code);

#ifdef __cplusplus
}
#endif

#endif
"""

_STUB_CPP_CODE = """#include "silu_and_mul/infini_ops_ninetoothed_silu_and_mul.h"

extern "C" int launch_infini_ops_ninetoothed_silu_and_mul(
    void*, const void*, void*, int64_t, int64_t, int64_t, int64_t, int) {
  return 1;
}
"""

_GPU_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_silu_and_mul(
    void* stream, const void* in_ptr, void* out_ptr,
    int64_t num_rows, int64_t in_row_stride, int64_t out_row_stride,
    int64_t H, int dtype_code) {{
  int kernel_idx = -1;
{dispatch_cases}
  if (kernel_idx < 0 || num_rows <= 0 || H <= 0) {{
    return (num_rows == 0 || H == 0) ? 0 : 1;
  }}
  void* in_arg = const_cast<void*>(in_ptr);
  void* out_arg = out_ptr;
  int32_t in_stride_i32 = static_cast<int32_t>(in_row_stride);
  int32_t out_stride_i32 = static_cast<int32_t>(out_row_stride);
  int32_t h_i32 = static_cast<int32_t>(H);
  void* args[] = {{
      &in_arg, &out_arg, &in_stride_i32, &out_stride_i32, &h_i32,
  }};
  const uint32_t grid_x = static_cast<uint32_t>(num_rows);
  const uint32_t grid_y = static_cast<uint32_t>((H + 1023) / 1024);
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
    num_warps = 1 if (backend in ("metax", "maca") or bool(os.environ.get("MACA_PATH")) or "64" in os.environ.get("NINETOOTHED_TRITON_TARGET", "")) else 4

    div16 = ("In_ptr", "Out_ptr", "in_row_stride", "out_row_stride", "H")
    gpu_variants = []
    for dtype_code, ptr_ty in ((0, "*fp16"), (1, "*bf16"), (2, "*fp32")):
        gpu_variants.append(
            {
                "kernel_fn": _nt_silu_and_mul_kernel,
                "dispatch_var": "kernel_idx",
                "dispatch_cond": f"dtype_code == {dtype_code}",
                "divisible_by_16": div16,
                "num_warps": num_warps,
                "num_stages": 1,
                "signature": {
                    "In_ptr": ptr_ty,
                    "Out_ptr": ptr_ty,
                    "in_row_stride": "i32",
                    "out_row_stride": "i32",
                    "H": "i32",
                    "BLOCK_N": "constexpr",
                    "OUT_DTYPE": "constexpr",
                },
                "constants": {
                    "BLOCK_N": 1024,
                    "OUT_DTYPE": dtype_code,
                },
            }
        )

    build_gpu_aot_module(
        output_dir=output_dir,
        op_name="silu_and_mul",
        header_code=_HEADER_CODE,
        stub_cpp_code=_STUB_CPP_CODE,
        variants=gpu_variants,
        launch_fn_code=_GPU_LAUNCH_FN_CODE,
    )
