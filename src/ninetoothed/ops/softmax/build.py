import itertools

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

_DTYPES = ("float32", "float16", "bfloat16")
_BUCKETS = (
    (0, 1024, 1),
    (1, 2048, 1),
    (2, 4096, 2),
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
