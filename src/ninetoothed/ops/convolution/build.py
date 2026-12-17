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


@triton.jit
def _patch(X, W, Bias, Y, has_bias):
    # NCHW [B,3,14,14364] -> [B,1152,1,1026]. Fuse patch gather and GEMM.
    b = tl.program_id(2)
    m = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    acc = tl.zeros((64, 64), tl.float32)
    for t in range(19):
        k = t * 32 + tl.arange(0, 32)
        off = (b * 42 + k // 14) * 14364 + k % 14
        x = tl.load(X + m[:, None] * 14 + off[None, :],
                    (m[:, None] < 1026) & (k[None, :] < 588), 0.)
        w = tl.load(W + n[:, None] * 588 + k[None, :], k[None, :] < 588, 0.)
        acc += tl.dot(x, tl.trans(w))
    if has_bias:
        acc += tl.load(Bias + n)[None, :].to(tl.float32)
    tl.store(Y + (b * 1152 + n[None, :]) * 1026 + m[:, None], acc, m[:, None] < 1026)


def _build_iluvatar(output_dir):
    signature = dict.fromkeys(("X", "W", "Bias", "Y"), "*bf16")
    signature.update(has_bias="i32")
    params = "const void* x, const void* w, const void* bias, void* y, int batch"
    decl = f"int launch_iluvatar_convolution(void* stream, {params})"
    launch = decl + """ {{
  int index = -1;
{dispatch_cases}
  int has_bias = bias != nullptr;
  void* args[] = {{&x, &w, &bias, &y, &has_bias}};
  return LaunchVariant(index, stream, 17, 18, batch, args, sizeof(args) / sizeof(args[0]));
}}"""
    build_gpu_aot_module(
        output_dir=output_dir,
        op_name="convolution",
        header_code="#pragma once\n" + decl + ";\n",
        stub_cpp_code="",
        kernel_fn=_patch,
        launch_fn_code=launch,
        variants=[
            dict(signature=signature, constants={}, dispatch_cond="true",
                 dispatch_var="index", num_warps=4, num_stages=2)
        ],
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
        _build_iluvatar(output_dir)
        return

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
