import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_layer_norm_last_dim(dtype, with_bias, device, implementation_index):
    x = torch.randn((1, 7, 32, 128), dtype=dtype, device=device)
    weight = torch.randn(128, dtype=dtype, device=device)
    bias = torch.randn_like(weight) if with_bias else None
    out = torch.empty_like(x)
    expected = torch.nn.functional.layer_norm(x, (128,), weight, bias, 1e-6)
    infini.ops.layer_norm(
        x,
        weight,
        bias,
        1e-6,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out, expected)
