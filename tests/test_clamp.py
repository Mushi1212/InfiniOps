import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bounds", [(-0.75, 0.5), (None, 0.25), (-0.25, None)])
def test_clamp_scalar(dtype, bounds, device, implementation_index):
    x = torch.randn((7, 137), dtype=dtype, device=device)
    out = torch.empty_like(x)
    infini.ops.clamp(
        x,
        *bounds,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out, torch.clamp(x, *bounds), atol=0, rtol=0)
