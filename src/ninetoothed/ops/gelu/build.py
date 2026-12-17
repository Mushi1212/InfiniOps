import itertools
import os
import sys
from pathlib import Path

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

_NINETOOTHED_DIR = str(Path(__file__).resolve().parents[2])
if _NINETOOTHED_DIR not in sys.path:
    sys.path.insert(0, _NINETOOTHED_DIR)

from target_config import elementwise_num_warps  # noqa: E402

_DTYPES = ("float32", "float16", "bfloat16")
_MODES = (0, 1)  # 0: exact ("none"), 1: tanh ("tanh")
_BLOCK_SIZE = 2048
_NUM_WARPS = elementwise_num_warps(_BLOCK_SIZE)

_CONFIGS = tuple(
    (
        (),
        {
            "dtype": getattr(ninetoothed, name),
            "mode": mode,
            "block_size": _BLOCK_SIZE,
        },
        {"num_warps": _NUM_WARPS},
    )
    for name, mode in itertools.product(_DTYPES, _MODES)
)


def premake(dtype=None, mode=0, block_size=2048):
    def arrangement(x, out):
        return x.tile((block_size,)), out.tile((block_size,))

    if mode == 1:
        def application(x, out):
            xf = ntl.cast(x, ntl.float32)
            u = 0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)
            t = 2.0 / (1.0 + ntl.exp(-2.0 * u)) - 1.0
            out = ntl.cast(0.5 * xf * (1.0 + t), out.dtype)
    else:
        def application(x, out):
            xf = ntl.cast(x, ntl.float32)
            z = xf * 0.7071067811865475
            ax = ntl.abs(z)
            t = 1.0 / (1.0 + 0.3275911 * ax)
            poly = t * (
                0.254829592
                + t * (
                    -0.284496736
                    + t * (
                        1.421413741
                        + t * (-1.453152027 + t * 1.061405429)
                    )
                )
            )
            erf_abs = 1.0 - poly * ntl.exp(-ax * ax)
            erf_z = ntl.where(z >= 0.0, erf_abs, -erf_abs)
            out = ntl.cast(0.5 * xf * (1.0 + erf_z), out.dtype)

    tensors = (
        Tensor(1, dtype=dtype),
        Tensor(1, dtype=dtype),
    )
    return arrangement, application, tensors


def build(output_dir):
    if os.environ.get("NINETOOTHED_TRITON_TARGET") == "cuda:71:64":
        from iluvatar_vision import build_vision
        return build_vision(output_dir, "gelu")

    variant_dir = output_dir / "gelu"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_gelu",
        output_dir=variant_dir,
        lazy=False,
    )
