import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize("width", [257, 8192])
def test_gelu_tanh_mul(device, implementation_index, dtype, width):
    if device != "cuda" or implementation_index != 0:
        pytest.skip("Native CUDA-family kernels only")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    gen = torch.Generator().manual_seed(143)

    def sample(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    gate = sample(2, 3, width)
    other = sample(*gate.shape)
    ref = torch.empty_like(gate)
    kwargs = {"implementation_index": 0, "stream": get_stream(gate.device)}
    infini.ops.gelu(gate, "tanh", ref, **kwargs)
    infini.ops.mul(ref, other, ref, **kwargs)
    infini.ops.gelu_tanh_mul(gate, other, gate, **kwargs)
    torch.testing.assert_close(gate, ref, rtol=0, atol=0)
