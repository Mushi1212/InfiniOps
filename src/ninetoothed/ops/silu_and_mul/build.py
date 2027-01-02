import ninetoothed
import ninetoothed.language as ntl
from ninetoothed.backends.materializers.triton import _resolve_gpu_triton_target

_CONFIGS = tuple(
    ((), {"dtype": dtype}, {"num_warps": 2})
    for dtype in (ninetoothed.float16, ninetoothed.bfloat16, ninetoothed.float32)
)


def premake(dtype):
    def arrangement(x, width, reciprocal, out):
        return x.tile((1024,)), width, reciprocal, out.tile((1024,))

    def application(x, width, reciprocal, out):
        # For index < 2**32 the rounded-down reciprocal misses at most one row.
        # Skip one up projection per preceding row in the packed input.
        index = ntl.cast(out.offsets(0), ntl.int64)
        row = (index * reciprocal) >> 32
        base = row * width
        gate_index = index + ntl.where(index - base >= width, base + width, base)
        gate = ntl.cast(x.source[gate_index], ntl.float32)
        up = ntl.cast(x.source[gate_index + width], ntl.float32)
        sigmoid = 1.0 / (1.0 + ntl.exp(-gate))
        out = ntl.cast(gate * sigmoid * up, out.dtype)  # noqa: F841

    tensors = (
        ninetoothed.Tensor(1, dtype=dtype),
        ninetoothed.Tensor(0, dtype=ninetoothed.int32),
        ninetoothed.Tensor(0, dtype=ninetoothed.int64),
        ninetoothed.Tensor(1, dtype=dtype),
    )

    return arrangement, application, tensors


def premake_rows(dtype):
    """Tile the two strided halves without reconstructing per-element rows."""

    def arrangement(gate, up, out):
        return tuple(t.tile((1, 1024)) for t in (gate, up, out))

    def application(gate, up, out):
        x = ntl.cast(gate, ntl.float32)
        sigmoid = 1.0 / (1.0 + ntl.exp(-x))
        out = ntl.cast(x * sigmoid * ntl.cast(up, ntl.float32), out.dtype)  # noqa: F841

    tensors = tuple(ninetoothed.Tensor(2, dtype=dtype) for _ in range(3))

    return arrangement, application, tensors


def build(output_dir):
    variant_dir = output_dir / "silu_and_mul"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_silu_and_mul",
        output_dir=variant_dir,
        lazy=False,
    )

    try:
        target = _resolve_gpu_triton_target()
    except RuntimeError:
        return

    if target.backend in ("metax", "maca"):
        ninetoothed.build(
            premake_rows,
            tuple(
                ((), {"dtype": dtype}, {"num_warps": 1})
                for dtype in (
                    ninetoothed.float16,
                    ninetoothed.bfloat16,
                    ninetoothed.float32,
                )
            ),
            caller="cuda",
            kernel_name="infini_ops_ninetoothed_silu_and_mul_rows",
            output_dir=variant_dir,
            vectorize_rows=True,
            lazy=False,
        )
