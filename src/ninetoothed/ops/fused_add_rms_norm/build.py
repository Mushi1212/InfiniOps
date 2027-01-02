import ninetoothed
import ninetoothed.language as ntl

_CONFIGS = tuple(
    (
        (),
        {"dtype": dtype, "bucket": bucket, "block_size": width},
        {"num_warps": 16},
    )
    for dtype in (ninetoothed.float16, ninetoothed.bfloat16, ninetoothed.float32)
    for bucket, width in enumerate((1024, 4096, 8192))
)


def premake(dtype, bucket, block_size):
    tile_shape = (1, block_size)

    def arrangement(input, residual, weight, has_weight, eps, num_normalized_elements):
        def arrange(tensor):
            row = tensor.tile(tile_shape)[:, 0].unsqueeze(1)
            row.dtype = row.dtype.squeeze(0)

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
            ninetoothed.Tensor(2, other=0, dtype=dtype),
            ninetoothed.Tensor(2, other=0, dtype=dtype),
            ninetoothed.Tensor(2, dtype=dtype),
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
