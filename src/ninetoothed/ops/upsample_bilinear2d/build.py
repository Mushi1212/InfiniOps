"""Bilinear resize over strided NCHW views using the NineToothed DSL."""

import sys
from pathlib import Path

import ninetoothed
import ninetoothed.language as ntl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from target_config import bilinear_schedule

sys.path.pop(0)

_BLOCK, _WARPS = bilinear_schedule()
_CONFIGS = tuple(
    ((), {"dtype": dtype}, {"num_warps": _WARPS, "num_stages": 1})
    for dtype in (ninetoothed.float16, ninetoothed.bfloat16, ninetoothed.float32)
)


def premake(dtype):
    def arrangement(x, out, scale_h, scale_w, shift):
        # Flatten the iteration domain, keeping source coordinates and strides.
        return (
            x.flatten().tile((_BLOCK,)),
            out.flatten().tile((_BLOCK,)),
            scale_h,
            scale_w,
            shift,
        )

    def application(x, out, scale_h, scale_w, shift):
        n = out.offsets(0)
        c = out.offsets(1)
        h = ntl.cast(out.offsets(2), ntl.float64)
        w = ntl.cast(out.offsets(3), ntl.float64)

        # The scalar ABI widens the FP32 ratios to double. Round once after
        # the half-pixel shift, then form weights and interpolate in FP32.
        row = ntl.cast((h + shift) * scale_h - shift, ntl.float32)
        col = ntl.cast((w + shift) * scale_w - shift, ntl.float32)
        last_h = x.source.shape[2] - 1
        last_w = x.source.shape[3] - 1
        row = ntl.minimum(ntl.maximum(row, 0.0), ntl.cast(last_h, ntl.float32))
        col = ntl.minimum(ntl.maximum(col, 0.0), ntl.cast(last_w, ntl.float32))
        h0 = ntl.minimum(ntl.cast(row, ntl.int64), last_h)
        w0 = ntl.minimum(ntl.cast(col, ntl.int64), last_w)
        h1 = ntl.minimum(h0 + 1, last_h)
        w1 = ntl.minimum(w0 + 1, last_w)
        dy = row - ntl.cast(h0, ntl.float32)
        dx = col - ntl.cast(w0, ntl.float32)

        upper_left = ntl.cast(x.source[n, c, h0, w0], ntl.float32)
        upper_right = ntl.cast(x.source[n, c, h0, w1], ntl.float32)
        lower_left = ntl.cast(x.source[n, c, h1, w0], ntl.float32)
        lower_right = ntl.cast(x.source[n, c, h1, w1], ntl.float32)
        top = (1.0 - dx) * upper_left + dx * upper_right
        bottom = (1.0 - dx) * lower_left + dx * lower_right
        out = ntl.cast((1.0 - dy) * top + dy * bottom, out.dtype)  # noqa: F841

    return (
        arrangement,
        application,
        (
            ninetoothed.Tensor(4, dtype=dtype),
            ninetoothed.Tensor(4, dtype=dtype),
            ninetoothed.Tensor(0, dtype=ninetoothed.float64),
            ninetoothed.Tensor(0, dtype=ninetoothed.float64),
            ninetoothed.Tensor(0, dtype=ninetoothed.float64),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "upsample_bilinear2d"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_upsample_bilinear2d",
        output_dir=variant_dir,
        lazy=False,
    )
