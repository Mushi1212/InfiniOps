import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize(
    "seq,dim,rotate", [(1, 256, True), (7, 512, True), (7, 256, False)]
)
def test_rms_norm_rotary_embedding(
    device, implementation_index, dtype, seq, dim, rotate
):
    if device != "cuda" or implementation_index != 0:
        pytest.skip("Native CUDA-family kernels only")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    gen = torch.Generator().manual_seed(143)

    def sample(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    # Transfer a matrix to avoid implicit NHWC conversion on MetaX.
    x = sample(6 * seq, dim).view(2, seq, 3, dim)
    original = x.clone()
    w = sample(dim)
    ref = torch.empty_like(x.view(-1, dim)).view_as(x)
    out = torch.empty_like(x.view(-1, dim)).view(2, 3, seq, dim)
    assert x.is_contiguous() and out.is_contiguous() and ref.is_contiguous()
    kwargs = {"implementation_index": 0, "stream": get_stream(x.device)}
    infini.ops.rms_norm(x.view(-1, dim), w, 1e-6, ref.view(-1, dim), **kwargs)
    pos = cache = None
    if rotate:
        pos = torch.arange(2 * seq, device=device) + 5
        cache = sample(2 * seq + 5, dim)
        cache[:, dim // 4 : dim // 2] = 1
        cache[:, 3 * dim // 4 :] = 0
        infini.ops.rotary_embedding(
            pos, ref.view(-1, 3, dim), None, cache, dim, True, 0, False, **kwargs
        )
    infini.ops.rms_norm_rotary_embedding(x, w, 1e-6, pos, cache, out, **kwargs)
    # FP32 may contract a multiply and add across the former kernel boundary.
    tol = 1e-6 if dtype == torch.float32 else 0
    torch.testing.assert_close(out, ref.transpose(1, 2), rtol=tol, atol=tol)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
