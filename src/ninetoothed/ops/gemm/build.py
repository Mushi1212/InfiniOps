import triton.language as tl
from ninetoothed.backends.materializers.triton import (
    _resolve_gpu_triton_target,
    build_gpu_aot_module,
)

import triton

_COLUMNS = 4
_TILE_K = 256
_PREFILL_TILE = 32
_SPLITS = 4
_REDUCE_TILE = 256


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


@triton.jit
def _split_k(x, weight, partial, n, k, tile: tl.constexpr, splits: tl.constexpr):
    # Split a long contracted dimension to keep more than one wave in flight.
    part = tl.program_id(1)
    row = tl.arange(0, tile)
    col = tl.program_id(0) * tile + tl.arange(0, tile)
    block_k: tl.constexpr = 64
    # Express the split offset in complete blocks so dynamic K keeps vector loads.
    blocks = k // (splits * block_k)
    start = part * blocks * block_k
    acc = tl.full((tile, tile), 0.0, tl.float32)
    for block in range(blocks):
        offsets = start + block * block_k + tl.arange(0, block_k)
        a = tl.load(x + row[:, None] * k + offsets[None, :])
        w = tl.load(weight + col[:, None] * k + offsets[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
    tl.store(partial + (part * tile + row[:, None]) * n + col[None, :], acc)


@triton.jit
def _reduce_k(partial, out, size, splits: tl.constexpr, tile: tl.constexpr):
    offsets = tl.program_id(0) * tile + tl.arange(0, tile)
    acc = tl.full((tile,), 0.0, tl.float32)
    for i in tl.static_range(splits):
        acc += tl.load(partial + i * size + offsets)
    tl.store(out + offsets, acc)


def _prefill_variants():
    return [
        {
            "kernel_fn": _split_k,
            "signature": {
                "x": "*bf16",
                "weight": "*bf16",
                "partial": "*fp32",
                "n": "i32",
                "k": "i32",
                "tile": "constexpr",
                "splits": "constexpr",
            },
            "constants": {"tile": _PREFILL_TILE, "splits": _SPLITS},
            "divisible_by_16": ("x", "weight", "n", "k"),
            "enable_musa_mma": True,
            "num_warps": 1,
            "dispatch_var": "split_idx",
            "dispatch_cond": "true",
        },
        {
            "kernel_fn": _reduce_k,
            "signature": {
                "partial": "*fp32",
                "out": "*bf16",
                "size": "i32",
                "splits": "constexpr",
                "tile": "constexpr",
            },
            "constants": {"splits": _SPLITS, "tile": _REDUCE_TILE},
            "num_warps": 1,
            "dispatch_var": "reduce_idx",
            "dispatch_cond": "true",
        },
    ]


_DECLARATION = """extern "C" int launch_infini_ops_ninetoothed_gemm(
    void* stream, const void* x, const void* weight, void* out, int n, int k,
    void* partial)"""

_LAUNCH = (
    _DECLARATION
    + """ {{
  const bool aligned = ((reinterpret_cast<uintptr_t>(x) |
                         reinterpret_cast<uintptr_t>(weight)) & 15) == 0;
  int variant_idx = -1, split_idx = -1, reduce_idx = -1;
{dispatch_cases}
  void* x_arg = const_cast<void*>(x);
  void* weight_arg = const_cast<void*>(weight);
  if (partial) {{
    using namespace infini::ops::ninetoothed;
    void* args[] = {{&x_arg, &weight_arg, &partial, &n, &k}};
    int status = LaunchVariant(split_idx, stream, n / kPrefillTile, kSplits, 1, args, 5);
    if (status != 0) return status;
    int size = kPrefillTile * n;
    void* reduce_args[] = {{&partial, &out, &size}};
    return LaunchVariant(reduce_idx, stream, size / kReduceTile, 1, 1, reduce_args, 3);
  }}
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

    prefill = target.arch == 22 and target.warp_size == 128
    header = f"""#pragma once
#include <cstdint>

namespace infini::ops::ninetoothed {{

inline constexpr int kGemvColumns = {_COLUMNS};
inline constexpr int kGemvTileK = {_TILE_K};
inline constexpr bool kSplitKPrefill = {str(prefill).lower()};
inline constexpr int kPrefillTile = {_PREFILL_TILE};
inline constexpr int kSplits = {_SPLITS};
inline constexpr int kReduceTile = {_REDUCE_TILE};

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
        ]
        + (_prefill_variants() if prefill else []),
        launch_fn_code=_LAUNCH,
    )
