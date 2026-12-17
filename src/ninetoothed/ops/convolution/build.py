import os
import sys
from pathlib import Path

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

_NINETOOTHED_DIR = str(Path(__file__).resolve().parents[2])
if _NINETOOTHED_DIR not in sys.path:
    sys.path.insert(0, _NINETOOTHED_DIR)

from target_config import conv2d_schedule  # noqa: E402

_DTYPES = ("float32", "float16", "bfloat16")
_BLOCK_SIZE_M, _BLOCK_SIZE_N, _BLOCK_SIZE_K, _NUM_WARPS, _NUM_STAGES = (
    conv2d_schedule()
)

_CONFIGS = tuple(
    (
        (),
        {
            "dtype": getattr(ninetoothed, name),
            "block_size_m": _BLOCK_SIZE_M,
            "block_size_n": _BLOCK_SIZE_N,
            "block_size_k": _BLOCK_SIZE_K,
        },
        {"num_warps": _NUM_WARPS, "num_stages": _NUM_STAGES},
    )
    for name in _DTYPES
)


def premake(dtype=None, block_size_m=64, block_size_n=64, block_size_k=32):
    def arrangement(input_6d, weight_2d, bias_2d, has_bias, output_4d):
        lhs = input_6d.flatten(end_dim=3).flatten(start_dim=1)
        rhs = weight_2d.permute((1, 0))
        out = output_4d.permute((0, 2, 3, 1)).flatten(end_dim=3)

        out_tiled = out.tile((block_size_m, block_size_n))
        bias_tiled = bias_2d.tile((block_size_m, block_size_n))

        lhs_tiled = (
            lhs.tile((block_size_m, block_size_k))
            .tile((1, -1))
            .expand((-1, out_tiled.shape[1]))
        )
        lhs_tiled.dtype = lhs_tiled.dtype.squeeze(0)

        rhs_tiled = (
            rhs.tile((block_size_k, block_size_n))
            .tile((-1, 1))
            .expand((out_tiled.shape[0], -1))
        )
        rhs_tiled.dtype = rhs_tiled.dtype.squeeze(1)

        return lhs_tiled, rhs_tiled, bias_tiled, has_bias, out_tiled

    def application(lhs, rhs, bias, has_bias, output):
        acc = ntl.zeros(output.shape, dtype=ntl.float32)
        for k in range(lhs.shape[0]):
            acc += ntl.dot(lhs[k], rhs[k])
        bias_scale = ntl.cast(has_bias, ntl.float32)
        acc = acc + bias_scale * ntl.cast(bias, ntl.float32)
        output = ntl.cast(acc, output.dtype)

    tensors = (
        Tensor(6, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(2, other=0, dtype=dtype),
        Tensor(0, dtype=ninetoothed.float64),
        Tensor(4, dtype=dtype),
    )
    return arrangement, application, tensors


def build(output_dir):
    if os.environ.get("NINETOOTHED_TRITON_TARGET") == "cuda:71:64":
        from iluvatar_vision import build_vision
        return build_vision(output_dir, "convolution")

    variant_dir = output_dir / "convolution"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        meta_parameters=("block_size_m", "block_size_n", "block_size_k"),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_convolution",
        output_dir=variant_dir,
        lazy=False,
    )
