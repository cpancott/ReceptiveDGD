import pytest

torch = pytest.importorskip("torch")

import src  
from core.models import ReceptiveDecoder
from utils.utils import compute_decoder_params


def _build_decoder(output_features, z_dim=16, n_classes=1, window_size=800, overlap=200):
    n_blocks, _ = compute_decoder_params(output_features, window_size, overlap)
    decoder = ReceptiveDecoder(
        input_features=z_dim, output_features=output_features, n_blocks=n_blocks,
        window_size=window_size, overlap=overlap, hidden_layers=2, dropout=0.0, n_classes=n_classes,
    )
    decoder.eval()
    return decoder


def test_forward_output_shape_binary():
    decoder = _build_decoder(output_features=5000, z_dim=16, n_classes=1)
    out = decoder(torch.randn(4, 16))
    assert out.shape == (4, 5000)


def test_forward_output_shape_categorical():
    decoder = _build_decoder(output_features=2000, z_dim=16, n_classes=5)
    out = decoder(torch.randn(4, 16))
    assert out.shape == (4, 2000, 5)


def test_gradients_flow_through_decoder():
    decoder = _build_decoder(output_features=500, z_dim=16)
    decoder.train()
    z = torch.randn(2, 16, requires_grad=True)
    decoder(z).sum().backward()
    assert decoder.weights.grad is not None
    assert torch.any(decoder.weights.grad != 0)