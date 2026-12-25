import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize("scaled", [True, False])
def test_rms_norm_add_mul(device, implementation_index, dtype, scaled):
    if device != "cuda" or implementation_index != 0:
        pytest.skip("Native CUDA-family kernels only")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    gen = torch.Generator().manual_seed(143)

    def sample(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    x = sample(1, 7, 1536)
    w = sample(1536)
    r = sample(*x.shape)
    scale = sample(1) if scaled else None
    ref = torch.empty_like(x)
    out = torch.empty_like(x)
    kwargs = {"implementation_index": 0, "stream": get_stream(x.device)}
    infini.ops.rms_norm(x, w, 1e-6, ref, **kwargs)
    infini.ops.add(r, ref, ref, **kwargs)
    if scaled:
        infini.ops.mul(ref, scale.expand_as(x), ref, **kwargs)
    infini.ops.rms_norm_add_mul(x, w, 1e-6, r, scale, out, **kwargs)
    # FP32 may contract a multiply and add across the former kernel boundary.
    tol = 1e-6 if dtype == torch.float32 else 0
    torch.testing.assert_close(out, ref, rtol=tol, atol=tol)
