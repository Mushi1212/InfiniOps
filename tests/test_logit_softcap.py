import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize("width", [257, 8192])
def test_logit_softcap(device, implementation_index, dtype, width):
    if device != "cuda" or implementation_index != 0:
        pytest.skip("Native CUDA-family kernels only")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    gen = torch.Generator().manual_seed(143)

    def sample(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    x = sample(3, width) * 40
    kwargs = {"implementation_index": 0, "stream": get_stream(x.device)}
    for cap in (30.0, 12.5):
        ref = x.float().clone()
        inv = torch.tensor(1 / cap, device=device, dtype=torch.float32)
        factor = torch.tensor(cap, device=device, dtype=torch.float32)
        infini.ops.mul(ref, inv.expand_as(x), ref, **kwargs)
        infini.ops.tanh(ref, ref, **kwargs)
        infini.ops.mul(ref, factor.expand_as(x), ref, **kwargs)
        infini.ops.logit_softcap(x, cap, x, **kwargs)
        torch.testing.assert_close(x, ref.to(dtype), rtol=0, atol=0)
