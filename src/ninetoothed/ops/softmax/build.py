import itertools
import os
import sys
from pathlib import Path

import ninetoothed
import ninetoothed.language as ntl
import triton
import triton.language as tl
from ninetoothed import Tensor
from ninetoothed.backends.materializers.triton import build_gpu_aot_module

_NINETOOTHED_DIR = str(Path(__file__).resolve().parents[2])
if _NINETOOTHED_DIR not in sys.path:
    sys.path.insert(0, _NINETOOTHED_DIR)

from target_config import softmax_num_warps  # noqa: E402

_DTYPES = ("float32", "float16", "bfloat16")
_BUCKETS = (
    (0, 1024, softmax_num_warps(1024)),
    (1, 2048, softmax_num_warps(2048)),
    (2, 4096, softmax_num_warps(4096)),
)

_CONFIGS = tuple(
    (
        (),
        {
            "dtype": getattr(ninetoothed, dtype_name),
            "bucket": bucket_id,
            "block_size": block_size,
        },
        {"num_warps": num_warps},
    )
    for dtype_name, (bucket_id, block_size, num_warps) in itertools.product(
        _DTYPES, _BUCKETS
    )
)


@triton.jit
def _softmax(X, Y, cols):
    row = tl.program_id(0)
    j = tl.arange(0, 2048)
    off = row * cols + j
    x = tl.load(X + off, j < cols, -float("inf")).to(tl.float32)
    p = tl.exp(x - tl.max(x, 0))
    tl.store(Y + off, p / tl.sum(p, 0), j < cols)


def _build_iluvatar(output_dir):
    signature = dict(X="*bf16", Y="*bf16", cols="i32")
    params = "const void* x, void* y, int rows, int cols"
    decl = f"int launch_iluvatar_softmax(void* stream, {params})"
    launch = decl + """ {{
  int index = -1;
{dispatch_cases}
  void* args[] = {{&x, &y, &cols}};
  return LaunchVariant(index, stream, rows, 1, 1, args, sizeof(args) / sizeof(args[0]));
}}"""
    build_gpu_aot_module(
        output_dir=output_dir,
        op_name="softmax",
        header_code="#pragma once\n" + decl + ";\n",
        stub_cpp_code="",
        kernel_fn=_softmax,
        launch_fn_code=launch,
        variants=[
            dict(signature=signature, constants={}, dispatch_cond="true",
                 dispatch_var="index", num_warps=1, num_stages=2)
        ],
    )


def premake(dtype=None, bucket=0, block_size=2048):
    def arrangement(x, out):
        return x.tile((1, block_size)), out.tile((1, block_size))

    def application(x, out):
        xf = ntl.cast(x, ntl.float32)
        row_minus_max = xf - ntl.max(xf)
        numerator = ntl.exp(row_minus_max)
        denominator = ntl.sum(numerator)
        out = ntl.cast(numerator / denominator, out.dtype)

    tensors = (
        Tensor(2, other=float("-inf"), dtype=dtype),
        Tensor(2, dtype=dtype),
    )
    return arrangement, application, tensors


def build(output_dir):
    if os.environ.get("NINETOOTHED_TRITON_TARGET") == "cuda:71:64":
        _build_iluvatar(output_dir)
        return

    variant_dir = output_dir / "softmax"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_softmax",
        output_dir=variant_dir,
        lazy=False,
    )
