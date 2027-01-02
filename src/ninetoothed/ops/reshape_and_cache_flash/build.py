"""Scatter packed key/value rows into paged caches."""

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed.backends.materializers.triton import _resolve_gpu_triton_target

_CONFIGS = tuple(
    ((), {"dtype": dtype}, {"num_warps": 4})
    for dtype in (ninetoothed.float16, ninetoothed.bfloat16, ninetoothed.float32)
)


def premake(dtype):
    def arrangement(key, value, slots, key_cache, value_cache):
        def tile(x):
            return x.flatten().tile((512,))

        def cache_domain(cache):
            # Iterate over incoming tokens, independent of cache capacity.
            return tile(cache[:1, 0, :].expand((key.shape[0], -1)))

        return (
            tile(key),
            tile(value),
            tile(slots.expand((-1, key.shape[1]))),
            cache_domain(key_cache),
            cache_domain(value_cache),
        )

    def application(key, value, slots, key_cache, value_cache):
        page_size = key_cache.source.shape[1]
        # Explicitly map padding to an invalid page before source bounds checks.
        page = ntl.where(slots >= 0, slots // page_size, -1)
        offset = slots % page_size
        col = key.offsets(1)
        key_cache.source[page, offset, col] = key
        value_cache.source[page, offset, col] = value

    tensors = (
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(2, dtype=ninetoothed.int64, other=-1),
        ninetoothed.Tensor(3, dtype=dtype),
        ninetoothed.Tensor(3, dtype=dtype),
    )

    return arrangement, application, tensors


def premake_flat(dtype):
    """Scatter into contiguous caches with a power-of-two row width."""

    def arrangement(key, value, slots, shift, capacity, key_cache, value_cache):
        size = key.shape[0] * key.shape[1]

        def domain(cache):
            return cache[:size].tile((512,))

        return (
            key.flatten().tile((512,)),
            value.flatten().tile((512,)),
            slots.tile((512,)),
            shift,
            capacity,
            domain(key_cache),
            domain(value_cache),
        )

    def application(key, value, slots, shift, capacity, key_cache, value_cache):
        index = ntl.cast(key_cache.offsets(0), ntl.int32)
        row = index >> shift
        col = index - (row << shift)
        slot = slots.source[row]
        # Reject invalid slots before multiplying so a large slot cannot wrap.
        valid = (slot >= 0) & (slot < capacity)
        dst = ntl.where(valid, slot, -1) * key.source.shape[1] + col
        key_cache.source[dst] = key.source[row, col]
        value_cache.source[dst] = value.source[row, col]

    tensors = (
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(1, dtype=ninetoothed.int64, other=-1),
        ninetoothed.Tensor(0, dtype=ninetoothed.int32),
        ninetoothed.Tensor(0, dtype=ninetoothed.int64),
        ninetoothed.Tensor(1, dtype=dtype),
        ninetoothed.Tensor(1, dtype=dtype),
    )

    return arrangement, application, tensors


def build(output_dir):
    variant_dir = output_dir / "reshape_and_cache_flash"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_reshape_and_cache_flash",
        output_dir=variant_dir,
        lazy=False,
    )

    try:
        target = _resolve_gpu_triton_target()
    except RuntimeError:
        return

    if target.backend in ("musa", "metax", "maca"):
        ninetoothed.build(
            premake_flat,
            _CONFIGS
            if target.backend == "musa"
            else tuple(
                (args, kwargs, {"num_warps": 1}) for args, kwargs, _ in _CONFIGS
            ),
            caller="cuda",
            kernel_name="infini_ops_ninetoothed_reshape_and_cache_flash_flat",
            output_dir=variant_dir,
            lazy=False,
        )
