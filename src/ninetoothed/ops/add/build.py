import ninetoothed
import ninetoothed.language as ntl
from ninetoothed.backends.materializers.triton import _resolve_gpu_triton_target

_DENSE, _ROW, _STRIDED = range(3)
_CONFIGS = tuple(
    ((), {"dtype": dtype, "mode": mode}, {"num_warps": 2})
    for dtype in (ninetoothed.float16, ninetoothed.bfloat16, ninetoothed.float32)
    for mode in (_DENSE, _ROW, _STRIDED)
)


def premake(dtype, mode):
    rank = 3 if mode == _STRIDED else 1

    def arrangement(x, other, alpha, out):
        def tile(tensor):
            return tensor.flatten().tile((1024,))

        return tile(x), tile(other), alpha, tile(out)

    if mode == _ROW:

        def application(x, other, alpha, out):
            # A packed row is reused without expanding it in device memory.
            index = ntl.cast(out.offsets(0), ntl.int32)
            width = ntl.cast(other.source.shape[0], ntl.int32)
            a = ntl.cast(x, ntl.float32)
            b = ntl.cast(other.source[index % width], ntl.float32)
            out = ntl.cast(a + ntl.cast(alpha, ntl.float32) * b, out.dtype)  # noqa: F841
    else:

        def application(x, other, alpha, out):
            a = ntl.cast(x, ntl.float32)
            b = ntl.cast(other, ntl.float32)
            out = ntl.cast(a + ntl.cast(alpha, ntl.float32) * b, out.dtype)  # noqa: F841

    tensors = (
        ninetoothed.Tensor(rank, dtype=dtype),
        ninetoothed.Tensor(rank, dtype=dtype),
        ninetoothed.Tensor(0, dtype=ninetoothed.float64),
        ninetoothed.Tensor(rank, dtype=dtype),
    )

    return arrangement, application, tensors


def premake_rows(dtype):
    """Broadcast one bias row without a per-element remainder."""

    def arrangement(x, other, alpha, out):
        tile = (1, 1024)
        rows = other.expand((x.shape[0], -1))

        return x.tile(tile), rows.tile(tile), alpha, out.tile(tile)

    def application(x, other, alpha, out):
        a = ntl.cast(x, ntl.float32)
        b = ntl.cast(other, ntl.float32)
        out = ntl.cast(a + ntl.cast(alpha, ntl.float32) * b, out.dtype)  # noqa: F841

    tensors = (
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(0, dtype=ninetoothed.float64),
        ninetoothed.Tensor(2, dtype=dtype),
    )

    return arrangement, application, tensors


def build(output_dir):
    variant_dir = output_dir / "add"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_add",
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
            kernel_name="infini_ops_ninetoothed_add_rows",
            output_dir=variant_dir,
            vectorize_rows=True,
            lazy=False,
        )
