import ninetoothed.language as ntl

import ninetoothed

_VECTOR_WIDTH = 16
# (bucket, block_size, num_warps)
_BUCKET_CONFIGS = ((0, 1024, 4), (1, 4096, 4), (2, 8192, 8))

_CONFIGS = tuple(
    (
        (),
        {"dtype": dtype, "bucket": bucket, "block_size": block_size},
        {"num_warps": num_warps},
    )
    for dtype in (ninetoothed.float16, ninetoothed.bfloat16, ninetoothed.float32)
    for bucket, block_size, num_warps in _BUCKET_CONFIGS
)


def premake(dtype, bucket, block_size):
    # AOT v1 assigns unit stride to the static lane axis. Permute it last so
    # each dilated column offset and its bounds check are shared by all lanes.
    shape = (None, _VECTOR_WIDTH, None)
    tile_shape = (1, block_size // _VECTOR_WIDTH, _VECTOR_WIDTH)
    tile_strides = (_VECTOR_WIDTH, block_size, _VECTOR_WIDTH)
    tile_dilation = (1, _VECTOR_WIDTH, 1)

    def arrangement(input, residual, weight, has_weight, eps, num_normalized_elements):
        def arrange(tensor):
            row = (
                tensor.permute((0, 2, 1))
                .tile(tile_shape, strides=tile_strides, dilation=tile_dilation)[:, 0, 0]
                .unsqueeze(1)
            )
            row.dtype = row.dtype.squeeze(0).flatten()
            return row

        return (
            arrange(input),
            arrange(residual),
            arrange(weight),
            has_weight,
            eps,
            num_normalized_elements,
        )

    def application(input, residual, weight, has_weight, eps, num_normalized_elements):
        input_f32 = ntl.cast(input, ntl.float32)
        residual_f32 = ntl.cast(residual, ntl.float32)
        summed = input_f32 + residual_f32
        rounded_sum = ntl.cast(summed, residual.dtype)
        normalized = ntl.cast(rounded_sum, ntl.float32)
        scale = ntl.rsqrt(
            ntl.sum(normalized * normalized)
            / ntl.cast(num_normalized_elements, ntl.float32)
            + ntl.cast(eps, ntl.float32)
        )
        residual = rounded_sum
        multiplier = ntl.where(has_weight != 0, ntl.cast(weight, ntl.float32), 1.0)
        input = ntl.cast(normalized * scale * multiplier, input.dtype)

    return (
        arrangement,
        application,
        (
            ninetoothed.Tensor(shape=shape, other=0, dtype=dtype),
            ninetoothed.Tensor(shape=shape, other=0, dtype=dtype),
            ninetoothed.Tensor(shape=shape, dtype=dtype),
            ninetoothed.Tensor(0, dtype=ninetoothed.int32),
            ninetoothed.Tensor(0, dtype=ninetoothed.float64),
            ninetoothed.Tensor(0, dtype=ninetoothed.int64),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "fused_add_rms_norm"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_fused_add_rms_norm",
        output_dir=variant_dir,
        lazy=False,
    )
