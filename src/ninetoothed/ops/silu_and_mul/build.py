import ninetoothed
import ninetoothed.language as ntl

_CONFIGS = tuple(
    ((), {"dtype": dtype}, {"num_warps": 2})
    for dtype in (ninetoothed.float16, ninetoothed.bfloat16, ninetoothed.float32)
)


def premake(dtype):
    def arrangement(x, width, out):
        return x.tile((1024,)), width, out.tile((1024,))

    def application(x, width, out):
        # The output is packed. Skip one up projection per preceding row.
        index = ntl.cast(out.offsets(0), ntl.int32)
        row = ntl.cast(index // width, ntl.int64)
        gate_index = row * width + index
        gate = ntl.cast(x.source[gate_index], ntl.float32)
        up = ntl.cast(x.source[gate_index + width], ntl.float32)
        sigmoid = 1.0 / (1.0 + ntl.exp(-gate))
        out = ntl.cast(gate * sigmoid * up, out.dtype)  # noqa: F841

    tensors = (
        ninetoothed.Tensor(1, dtype=dtype),
        ninetoothed.Tensor(0, dtype=ninetoothed.int32),
        ninetoothed.Tensor(1, dtype=dtype),
    )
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
