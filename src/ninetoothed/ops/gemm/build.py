import triton.language as tl
from ninetoothed.backends.materializers.triton import (
    _resolve_gpu_triton_target,
    build_gpu_aot_module,
)

import triton

_COLUMNS = 4
_TILE_K = 256


@triton.jit
def _gemv(x, weight, out, k, columns: tl.constexpr, tile_k: tl.constexpr):
    col = tl.program_id(0) * columns + tl.arange(0, columns)
    lane = tl.arange(0, tile_k)
    acc = tl.zeros((columns, tile_k), tl.float32)
    for i in range(k // tile_k):
        offset = i * tile_k + lane
        a = tl.load(x + offset).to(tl.float32)
        w = tl.load(weight + col[:, None] * k + offset[None, :]).to(tl.float32)
        acc = tl.fma(w, a[None, :], acc)
    tl.store(out + col, tl.sum(acc, axis=1))


_DECLARATION = """extern "C" int launch_infini_ops_ninetoothed_gemm(
    void* stream, const void* x, const void* weight, void* out, int n, int k)"""

_LAUNCH = (
    _DECLARATION
    + """ {{
  const bool aligned = ((reinterpret_cast<uintptr_t>(x) |
                         reinterpret_cast<uintptr_t>(weight)) & 15) == 0;
  int variant_idx = -1;
{dispatch_cases}
  void* x_arg = const_cast<void*>(x);
  void* weight_arg = const_cast<void*>(weight);
  void* args[] = {{&x_arg, &weight_arg, &out, &k}};
  return LaunchVariant(variant_idx, stream, n / infini::ops::ninetoothed::kGemvColumns, 1, 1, args, 4);
}}"""
)


def build(output_dir):
    try:
        target = _resolve_gpu_triton_target()
    except RuntimeError:
        return
    if target.backend != "musa":
        return

    header = f"""#pragma once
#include <cstdint>

namespace infini::ops::ninetoothed {{

inline constexpr int kGemvColumns = {_COLUMNS};
inline constexpr int kGemvTileK = {_TILE_K};

}}  // namespace infini::ops::ninetoothed

{_DECLARATION};
"""
    build_gpu_aot_module(
        output_dir=output_dir,
        op_name="gemm",
        header_code=header,
        stub_cpp_code=_DECLARATION + " { return -1; }\n",
        kernel_fn=_gemv,
        variants=[
            {
                "signature": {
                    "x": "*bf16",
                    "weight": "*bf16",
                    "out": "*bf16",
                    "k": "i32",
                    "columns": "constexpr",
                    "tile_k": "constexpr",
                },
                "constants": {"columns": _COLUMNS, "tile_k": _TILE_K},
                "divisible_by_16": hints,
                "num_warps": 1,
                "dispatch_cond": condition,
            }
            for condition, hints in (
                ("aligned", ("x", "weight", "k")),
                ("!aligned", ("k",)),
            )
        ],
        launch_fn_code=_LAUNCH,
    )
