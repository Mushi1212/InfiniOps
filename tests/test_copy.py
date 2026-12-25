import infini.ops
import pytest
import torch

from tests.utils import Payload, empty_strided, get_stream, randn_strided


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize(
    "input_shape, out_shape, input_strides, out_strides",
    (
        ((), (), None, None),
        ((100, 100), (100, 100), (1, 100), (100, 1)),
        ((2, 2, 2, 4), (2, 2, 2, 4), (16, 8, 4, 1), (16, 8, 1, 2)),
        ((8, 4, 20, 64), (8, 4, 20, 64), (5120, 64, 256, 1), None),
        ((1, 64), (15, 64), None, None),
        ((64,), (8, 4, 64), None, None),
    ),
)
@pytest.mark.parametrize("non_blocking", (False, True))
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float32, 0, 0),
        (torch.float16, 0, 0),
        (torch.bfloat16, 0, 0),
    ),
)
def test_copy(
    input_shape,
    out_shape,
    input_strides,
    out_strides,
    non_blocking,
    dtype,
    device,
    rtol,
    atol,
):
    input = randn_strided(input_shape, input_strides, dtype=dtype, device=device)
    out = empty_strided(out_shape, out_strides, dtype=dtype, device=device)

    return Payload(
        _copy,
        _torch_copy,
        (input, non_blocking, out),
        {},
        rtol=rtol,
        atol=atol,
    )


def _copy(input, non_blocking, out):
    infini.ops.copy(input, non_blocking, out, stream=get_stream(input.device))

    return out


def _torch_copy(input, non_blocking, out):
    out.copy_(input, non_blocking=non_blocking)

    return out


@pytest.mark.parametrize("non_blocking", (False, True))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_copy_preserves_kv_cache_outside_slice(dtype, non_blocking, device):
    input = torch.randn((2, 3, 3, 4), dtype=dtype, device=device).transpose(1, 2)
    cache = torch.full((2, 3, 11, 4), 17, dtype=dtype, device=device)
    out = cache[:, :, 4:7, :]

    before = cache.clone()
    expected = input.expand_as(out).clone()

    _copy(input, non_blocking, out)

    assert torch.equal(out, expected)
    assert torch.equal(cache[:, :, :4, :], before[:, :, :4, :])
    assert torch.equal(cache[:, :, 7:, :], before[:, :, 7:, :])


@pytest.mark.parametrize("non_blocking", (False, True))
@pytest.mark.parametrize(
    "dtype", (torch.float32, torch.float16, torch.bfloat16, torch.int64)
)
def test_copy_vector_and_row_fast_paths(dtype, non_blocking, device):
    def check(src, dst):
        expected = src.expand_as(dst).clone()
        _copy(src, non_blocking, dst)
        assert torch.equal(dst, expected)

    def make(shape):
        if dtype == torch.int64:
            return torch.randint(-1000, 1000, shape, dtype=dtype, device=device)
        return torch.randn(shape, dtype=dtype, device=device)

    # Contiguous with non-16B-multiple tail (CopyKernelContiguousVector tail loop).
    src_tail = make((13, 17))
    check(src_tail, torch.empty_like(src_tail))

    # Unaligned storage offset (scalar contiguous and scalar row paths).
    base_src = make((257,))
    base_dst = torch.empty_like(base_src)
    check(base_src[1:226], base_dst[1:226])

    # 16B-aligned row-contiguous permute (CopyKernelRowVector).
    src_perm = make((2, 8, 16, 64)).permute(0, 2, 1, 3)
    dst_perm = torch.empty((2, 16, 8, 64), dtype=dtype, device=device)
    check(src_perm, dst_perm)

    # Odd row width with unit inner stride (CopyKernelRowScalar).
    src_odd = make((4, 3, 19)).permute(1, 0, 2)
    dst_odd = torch.empty((3, 4, 19), dtype=dtype, device=device)
    check(src_odd, dst_odd)

    # Unaligned row copy with unit inner stride (CopyKernelRowScalar).
    raw_in = make((4 * 20 + 1,))
    raw_out = torch.empty_like(raw_in)
    src_unaligned_row = torch.as_strided(raw_in, (4, 16), (20, 1), storage_offset=1)
    dst_unaligned_row = torch.as_strided(raw_out, (4, 16), (20, 1), storage_offset=1)
    check(src_unaligned_row, dst_unaligned_row)

    # Broadcast outer dim into 16B-aligned rows (CopyKernelRowVector).
    src_bcast = make((1, 8, 64))
    dst_bcast = torch.empty((4, 8, 64), dtype=dtype, device=device)
    check(src_bcast, dst_bcast)

    # >8 non-coalesceable outer dims (legacy metadata fallback kernel).
    src_9d = make((2, 2, 2, 2, 2, 2, 2, 2, 2)).permute(0, 2, 1, 4, 3, 6, 5, 8, 7)
    dst_9d = torch.empty((2,) * 9, dtype=dtype, device=device)
    check(src_9d, dst_9d)
