import infini.ops
import pytest

import torch
from tests.utils import clone_strided, get_stream, randn_strided

_TEST_CASES = (
    ((1, 4), None, None),
    ((2, 4), None, None),
    ((2, 2, 4), None, None),
    ((2, 2, 4), (16, 8, 1), None),
    ((2, 2, 2, 8), None, None),
    ((16, 2048), None, None),
    ((15, 3584), None, None),
    ((2, 32769), None, None),
    ((2, 3, 4, 128), (3072, 1024, 256, 1), (3840, 1280, 320, 1)),
)


@pytest.mark.parametrize(
    "shape, input_strides, residual_strides",
    _TEST_CASES,
)
@pytest.mark.parametrize("has_weight", (False, True))
@pytest.mark.parametrize("epsilon", (1e-6, 1e-5))
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float32, 1e-4, 1e-4),
        (torch.float16, 1e-2, 1e-2),
        (torch.bfloat16, 2e-2, 1e-2),
    ),
)
def test_fused_add_rms_norm(
    shape,
    input_strides,
    residual_strides,
    has_weight,
    epsilon,
    implementation_index,
    dtype,
    device,
    rtol,
    atol,
):
    if implementation_index == 9 and shape[-1] > 1024:
        pytest.skip("NineToothed FusedAddRmsNorm is a row fast path")

    input = randn_strided(shape, input_strides, dtype=dtype, device=device)
    residual = randn_strided(shape, residual_strides, dtype=dtype, device=device)
    weight = torch.randn(shape[-1], dtype=dtype, device=device) if has_weight else None
    expected_input = clone_strided(input)
    expected_residual = clone_strided(residual)

    _torch_fused_add_rms_norm(
        expected_input,
        expected_residual,
        weight,
        epsilon,
    )
    result = infini.ops.fused_add_rms_norm(
        input,
        residual,
        weight,
        epsilon,
        implementation_index=implementation_index,
        stream=get_stream(input.device),
    )

    assert result is None
    torch.testing.assert_close(input, expected_input, rtol=rtol, atol=atol)
    torch.testing.assert_close(residual, expected_residual, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("shape", ((1, 1, 1536), (1, 7, 5376)))
def test_fused_add_matches_native_rms_norm(device, implementation_index, dtype, shape):
    """Match the rounded residual and the native RMSNorm multiplication order."""
    if device != "cuda" or implementation_index != 0:
        pytest.skip("Native CUDA-family kernels only")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")

    generator = torch.Generator().manual_seed(42)
    x, residual = [
        torch.randn(shape, generator=generator).to(device=device, dtype=dtype)
        for _ in range(2)
    ]
    weight = torch.randn(shape[-1], generator=generator).to(device=device, dtype=dtype)
    summed = (x.float() + residual.float()).to(dtype)
    expected = torch.empty_like(summed)
    stream = get_stream(x.device)
    infini.ops.rms_norm(
        summed, weight, 1e-6, expected, implementation_index=0, stream=stream
    )
    infini.ops.fused_add_rms_norm(
        x, residual, weight, 1e-6, implementation_index=0, stream=stream
    )
    torch.testing.assert_close(residual, summed, rtol=0, atol=0)
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.parametrize("width", (4, 8, 16, 128))
@pytest.mark.parametrize("has_weight", (False, True))
def test_fused_add_rms_norm_repeated_shape(
    device,
    implementation_index,
    width,
    has_weight,
):
    if device != "npu" or implementation_index != 0:
        pytest.skip("Ascend native repeated-call regression")

    for value in (0.25, 0.75):
        input = torch.full((2, 2, width), value, dtype=torch.float16, device=device)
        residual = torch.full_like(input, 0.5)
        weight = (
            torch.full((width,), 0.75, dtype=torch.float16, device=device)
            if has_weight
            else None
        )
        expected_input = input.clone()
        expected_residual = residual.clone()
        _torch_fused_add_rms_norm(expected_input, expected_residual, weight, 1e-6)
        infini.ops.fused_add_rms_norm(
            input,
            residual,
            weight,
            1e-6,
            implementation_index=implementation_index,
            stream=get_stream(input.device),
        )
        torch.testing.assert_close(
            input.cpu(), expected_input.cpu(), rtol=1e-2, atol=1e-2
        )
        torch.testing.assert_close(
            residual.cpu(), expected_residual.cpu(), rtol=0, atol=0
        )


def _torch_fused_add_rms_norm(input, residual, weight, epsilon):
    summed = (input.to(torch.float32) + residual.to(torch.float32)).to(input.dtype)
    variance = summed.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    normalized = summed.to(torch.float32) * torch.rsqrt(variance + epsilon)

    if weight is not None:
        normalized *= weight.to(torch.float32)

    residual.copy_(summed)
    input.copy_(normalized.to(input.dtype))
