import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize("width", [257, 8192])
def test_rms_norm_mul(device, implementation_index, dtype, width):
    if device != "cuda" or implementation_index != 0:
        pytest.skip("Native CUDA-family kernels only")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    gen = torch.Generator().manual_seed(143)

    def sample(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    x = sample(7, width)
    weight = sample(width)
    scale = sample(1)
    ref = torch.empty_like(x)
    out = torch.empty_like(x)
    kwargs = {"implementation_index": 0, "stream": get_stream(x.device)}
    infini.ops.rms_norm(x, torch.ones_like(weight), 1e-6, ref, **kwargs)
    infini.ops.mul(ref, weight.expand_as(x), ref, **kwargs)
    infini.ops.mul(ref, scale.expand_as(x), ref, **kwargs)
    infini.ops.rms_norm_mul(x, 1e-6, weight, scale, out, **kwargs)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
