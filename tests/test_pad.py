import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("padding", [(0, 0, 0, 0, 12, 5), (0, 1)])
def test_constant_pad(dtype, padding, device, implementation_index):
    x = torch.randn((19, 4, 16), dtype=dtype, device=device)
    expected = torch.nn.functional.pad(x, padding, value=-0.5)
    out = torch.empty_like(expected)
    infini.ops.pad(
        x,
        padding,
        "constant",
        -0.5,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
