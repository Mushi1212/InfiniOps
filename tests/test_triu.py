import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("diagonal", [-1, 0, 13])
@pytest.mark.parametrize("inplace", [False, True])
def test_triu_batched(dtype, diagonal, inplace, device, implementation_index):
    x = torch.randn((3, 12, 24), dtype=dtype, device=device)
    expected = torch.triu(x, diagonal)
    out = x if inplace else torch.empty_like(x)
    infini.ops.triu(
        x,
        diagonal,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
