import infini.ops
import pytest
import torch

from tests.utils import Payload, get_stream


_TEST_CASES = (
    pytest.param((1, 2, 7), (4, 2, 3), 1, id="1d"),
    pytest.param((1, 2, 5, 6), (3, 2, 3, 3), 1, id="2d"),
    pytest.param((1, 2, 4, 5, 6), (3, 2, 3, 3, 3), 1, id="3d"),
    pytest.param((1, 4, 5, 6), (4, 2, 3, 3), 2, id="2d-groups"),
)


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("input_shape, weight_shape, groups", _TEST_CASES)
@pytest.mark.parametrize("has_bias", (False, True))
def test_convolution(input_shape, weight_shape, groups, has_bias, device):
    input = torch.randn(input_shape, device=device) * 0.01
    weight = torch.randn(weight_shape, device=device) * 0.01
    bias = torch.randn(weight_shape[0], device=device) * 0.01 if has_bias else None
    spatial_ndim = len(input_shape) - 2
    stride = (1,) * spatial_ndim
    padding = (1,) * spatial_ndim
    dilation = (1,) * spatial_ndim
    output_padding = (0,) * spatial_ndim
    expected = torch.convolution(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        False,
        output_padding,
        groups,
    )
    out = torch.empty_like(expected)

    return Payload(
        lambda input, weight, bias, out: _convolution(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            output_padding,
            groups,
            out,
        ),
        lambda input, weight, bias, out: torch.convolution(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            False,
            output_padding,
            groups,
        ),
        (input, weight, bias, out),
        {},
    )


def _convolution(
    input,
    weight,
    bias,
    stride,
    padding,
    dilation,
    output_padding,
    groups,
    out,
):
    infini.ops.convolution(
        input,
        weight,
        bias,
        list(stride),
        list(padding),
        list(dilation),
        False,
        list(output_padding),
        groups,
        out,
        stream=get_stream(input.device),
    )

    return out


@pytest.mark.parametrize("with_bias", (True, False))
def test_convolution_nonoverlapping_patches(device, implementation_index, with_bias):
    if implementation_index != 9:
        pytest.skip("requires the NineToothed provider")

    x = torch.randn((1, 3, 28, 42), dtype=torch.float16, device=device)
    weight = torch.randn((32, 3, 14, 14), dtype=x.dtype, device=device)
    bias = torch.randn(32, dtype=x.dtype, device=device) if with_bias else None
    out = torch.empty((1, 32, 2, 3), dtype=x.dtype, device=device)
    expected = torch.nn.functional.conv2d(x, weight, bias, stride=14)
    infini.ops.convolution(
        x,
        weight,
        bias,
        [14, 14],
        [0, 0],
        [1, 1],
        False,
        [0, 0],
        1,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
