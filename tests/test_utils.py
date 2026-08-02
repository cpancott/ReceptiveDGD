import numpy as np
import pytest

from src.utils.utils import compute_decoder_params, compute_balanced_class_weights, resolve_class_weights, get_beta


def test_compute_decoder_params_exact_fit_no_padding():
    # window=800, overlap=200 -> matches the real demo dataset (50000 features) exactly
    n_blocks, padding = compute_decoder_params(output_features=50000, window_size=800, overlap=200)
    assert n_blocks == 83
    assert padding == 0


def test_compute_decoder_params_overlap_must_be_smaller_than_window():
    with pytest.raises(ValueError):
        compute_decoder_params(output_features=1000, window_size=300, overlap=300)


def test_balanced_weights_binary_returns_negative_over_positive_ratio():
    values = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 1])  # 3 positives, 7 negatives
    weight = compute_balanced_class_weights("binary", values, n_classes=1)
    assert weight == pytest.approx(7 / 3)


def test_resolve_class_weights_balance_keyword_binary():
    values = np.array([1, 0, 0, 0])  # 1 positive, 3 negatives -> weight 3.0
    result = resolve_class_weights("balance", "binary", values, n_classes=1)
    assert result == pytest.approx(3.0)


def test_get_beta_warmup_ramps_then_holds_target():
    beta_target, warmup_epochs = 1.0, 100
    assert get_beta(0, beta_target, warmup=True, warmup_epochs=warmup_epochs) == pytest.approx(1 / 100)
    assert get_beta(49, beta_target, warmup=True, warmup_epochs=warmup_epochs) == pytest.approx(50 / 100)
    assert get_beta(200, beta_target, warmup=True, warmup_epochs=warmup_epochs) == pytest.approx(beta_target)