"""Bilinear resize regression tests for the GPU AOT provider."""

import pytest
import torch
import torch.nn.functional as F

import infini.ops
from tests.utils import get_stream


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16, torch.float32))
@pytest.mark.parametrize("align", (False, True))
@pytest.mark.parametrize(
    "shape, size, scales, channels_last",
    [
        ((4, 7, 7, 11), (17, 23), None, False),
        ((2, 5, 19, 31), (5, 13), None, True),
        ((1, 3, 1, 1), (3, 7), None, False),
        ((1, 3, 7, 5), (1, 1), None, True),
        ((1, 3, 11, 7), None, (1.31, 2.6), False),
        ((4, 9, 13, 7), None, (0.62, 0.8), True),
    ],
)
def test_upsample_bilinear2d(
    device, implementation_index, dtype, align, shape, size, scales, channels_last
):
    if implementation_index != 9:
        pytest.skip("Tests explicit scales and strided output on the AOT provider")

    n, c, h, w = shape
    if channels_last:
        x = torch.randn(n, h, w, c, device=device, dtype=dtype).permute(0, 3, 1, 2)
    else:
        x = torch.randn(n, c, h, 2 * w, device=device, dtype=dtype)[..., 1::2]
    ref = F.interpolate(
        x.cpu().float().contiguous(),
        size=size,
        scale_factor=scales,
        mode="bilinear",
        align_corners=align,
    )
    buf = torch.full((*ref.shape, 2), -7.0, device=device, dtype=dtype)
    out = buf[..., 0]
    sh, sw = scales or (None, None)
    infini.ops.upsample_bilinear2d(
        x,
        list(ref.shape[-2:]),
        align,
        sh,
        sw,
        out=out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    assert (buf[..., 1] == -7).all().item()
    # FP32 arithmetic may differ by a fused multiply-add before final rounding.
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(
        out.cpu().float(), ref, rtol=eps, atol=2 * torch.finfo(torch.float32).eps
    )
