import pytest

torch = pytest.importorskip("torch")

from src import DGD, ReceptiveDGD
from src.utils.utils import compute_decoder_params


def test_receptivedgd_is_an_alias_for_dgd():
    assert ReceptiveDGD is DGD


def test_repr_contains_key_hyperparameters():
    model = DGD(z_dim=32, mixture=5, window_size=800, hidden_layers=2, device="cpu")
    text = repr(model)
    assert "z_dim=32" in text and "hidden_layers=2" in text


def test_summary_with_output_features_reports_resolved_architecture():
    output_features, window_size, overlap = 50000, 800, 200
    model = DGD(z_dim=32, window_size=window_size, overlap=overlap, device="cpu")
    text = model.summary(output_features=output_features, print_summary=False)
    expected_n_blocks, expected_padding = compute_decoder_params(output_features, window_size, overlap)
    assert f"decoder blocks       : {expected_n_blocks}" in text
    assert f"padding: {expected_padding}" in text


def test_transform_before_fit_raises_runtime_error():
    model = DGD(z_dim=8, device="cpu")
    with pytest.raises(RuntimeError):
        model.transform([[0, 1], [1, 0]])


def test_predict_before_fit_raises_runtime_error():
    model = DGD(z_dim=8, device="cpu")
    with pytest.raises(RuntimeError):
        model.predict([[0, 1], [1, 0]])