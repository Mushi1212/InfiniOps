import os
import triton
import triton.language as tl

from ninetoothed.backends.materializers.triton import build_gpu_aot_module


@triton.jit
def _nt_add_kernel(
    In_ptr,
    Other_ptr,
    Out_ptr,
    alpha,
    N,
    BLOCK_N: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N

    a = tl.load(In_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Other_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = a + alpha * b

    if OUT_DTYPE == 0:
        out_cast = out.to(tl.float16)
    elif OUT_DTYPE == 1:
        out_cast = out.to(tl.bfloat16)
    else:
        out_cast = out
    tl.store(Out_ptr + offs, out_cast, mask=mask)


@triton.jit
def _nt_add_row_bcast_kernel(
    In_ptr,
    Other_ptr,
    Out_ptr,
    alpha,
    C,
    BLOCK_N: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < C

    row_off = row.to(tl.int64) * C
    a = tl.load(In_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Other_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = a + alpha * b

    if OUT_DTYPE == 0:
        out_cast = out.to(tl.float16)
    elif OUT_DTYPE == 1:
        out_cast = out.to(tl.bfloat16)
    else:
        out_cast = out
    tl.store(Out_ptr + row_off + offs, out_cast, mask=mask)


_HEADER_CODE = """#ifndef INFINI_OPS_NINETOOTHED_ADD_GENERATED_H_
#define INFINI_OPS_NINETOOTHED_ADD_GENERATED_H_

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

int launch_infini_ops_ninetoothed_add(
    void* stream, const void* in_ptr, const void* other_ptr, void* out_ptr,
    float alpha, int64_t num_rows, int64_t C, int is_row_bcast, int dtype_code);

#ifdef __cplusplus
}
#endif

#endif
"""

_STUB_CPP_CODE = """#include "add/infini_ops_ninetoothed_add.h"

extern "C" int launch_infini_ops_ninetoothed_add(
    void*, const void*, const void*, void*, float, int64_t, int64_t, int, int) {
  return 1;
}
"""

_GPU_LAUNCH_FN_CODE = """extern "C" int launch_infini_ops_ninetoothed_add(
    void* stream, const void* in_ptr, const void* other_ptr, void* out_ptr,
    float alpha, int64_t num_rows, int64_t C, int is_row_bcast, int dtype_code) {{
  int flat_idx = -1;
  int bcast_idx = -1;
{dispatch_cases}
  const int64_t N = num_rows * C;
  if (N <= 0) {{
    return 0;
  }}
  void* in_arg = const_cast<void*>(in_ptr);
  void* other_arg = const_cast<void*>(other_ptr);
  void* out_arg = out_ptr;
  if (is_row_bcast) {{
    if (bcast_idx < 0) {{
      return 1;
    }}
    int32_t c_i32 = static_cast<int32_t>(C);
    void* args[] = {{
        &in_arg, &other_arg, &out_arg, &alpha, &c_i32,
    }};
    const uint32_t grid_x = static_cast<uint32_t>(num_rows);
    const uint32_t grid_y = static_cast<uint32_t>((C + 1023) / 1024);
    return LaunchVariant(bcast_idx, stream, grid_x, grid_y, 1,
                         args, sizeof(args) / sizeof(args[0]));
  }}
  if (flat_idx < 0) {{
    return 1;
  }}
  int64_t n_i64 = N;
  void* args[] = {{
      &in_arg, &other_arg, &out_arg, &alpha, &n_i64,
  }};
  const uint32_t grid_x = static_cast<uint32_t>((N + 1023) / 1024);
  return LaunchVariant(flat_idx, stream, grid_x, 1, 1,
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

    gpu_variants = []
    for dtype_code, ptr_ty in ((0, "*fp16"), (1, "*bf16"), (2, "*fp32")):
        gpu_variants.append(
            {
                "kernel_fn": _nt_add_kernel,
                "dispatch_var": "flat_idx",
                "dispatch_cond": f"is_row_bcast == 0 && dtype_code == {dtype_code}",
                "divisible_by_16": ("In_ptr", "Other_ptr", "Out_ptr"),
                "num_warps": num_warps,
                "num_stages": 1,
                "signature": {
                    "In_ptr": ptr_ty,
                    "Other_ptr": ptr_ty,
                    "Out_ptr": ptr_ty,
                    "alpha": "fp32",
                    "N": "i64",
                    "BLOCK_N": "constexpr",
                    "OUT_DTYPE": "constexpr",
                },
                "constants": {
                    "BLOCK_N": 1024,
                    "OUT_DTYPE": dtype_code,
                },
            }
        )
        gpu_variants.append(
            {
                "kernel_fn": _nt_add_row_bcast_kernel,
                "dispatch_var": "bcast_idx",
                "dispatch_cond": f"is_row_bcast == 1 && dtype_code == {dtype_code}",
                "divisible_by_16": ("In_ptr", "Other_ptr", "Out_ptr", "C"),
                "num_warps": num_warps,
                "num_stages": 1,
                "signature": {
                    "In_ptr": ptr_ty,
                    "Other_ptr": ptr_ty,
                    "Out_ptr": ptr_ty,
                    "alpha": "fp32",
                    "C": "i32",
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
        op_name="add",
        header_code=_HEADER_CODE,
        stub_cpp_code=_STUB_CPP_CODE,
        variants=gpu_variants,
        launch_fn_code=_GPU_LAUNCH_FN_CODE,
    )
