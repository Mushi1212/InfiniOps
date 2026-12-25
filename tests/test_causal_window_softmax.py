import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize(
    "rows,cols,diagonal,window",
    [
        (1, 1875, 1874, 0),
        (7, 1875, 512, 512),
        (339, 1875, 1536, 1024),
        (8, 8, 0, 1),
        (5, 31, 13, 0),
    ],
)
def test_causal_window_softmax(
    device, implementation_index, dtype, rows, cols, diagonal, window
):
    if device != "cuda" or implementation_index != 0:
        pytest.skip("Native CUDA-family kernels only")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    gen = torch.Generator().manual_seed(143)

    def sample(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    scores = sample(2, rows, cols)
    kwargs = {"implementation_index": 0, "stream": get_stream(scores.device)}
    ends = torch.arange(rows)[:, None] + diagonal
    keys = torch.arange(cols)[None, :]
    invalid = keys > ends
    if window:
        invalid |= keys <= ends - window
    ref = scores.masked_fill(invalid.to(device), float("-inf"))
    infini.ops.softmax(ref, -1, None, ref, **kwargs)
    infini.ops.causal_window_softmax(scores, diagonal, window, scores, **kwargs)
    torch.testing.assert_close(scores, ref, rtol=0, atol=0)
