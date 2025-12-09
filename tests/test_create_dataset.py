import numpy as np
import pandas as pd

from src.utils.create_dataset import load_dataset_only, load_and_split_data


def _write_csv(tmp_path, name, df):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return str(path)


def test_load_dataset_only_separates_label_column(tmp_path):
    df = pd.DataFrame({
        'f1': [0.0, 1.0, 2.0],
        'f2': [3.0, 4.0, 5.0],
        'label': [0, 1, 0],
    })
    path = _write_csv(tmp_path, 'labeled.csv', df)

    features, labels, out_features = load_dataset_only(path)

    assert list(features.columns) == ['f1', 'f2']
    assert labels.tolist() == [0, 1, 0]
    assert out_features == 2


def test_load_and_split_data_train_val_test(tmp_path):
    rng = np.random.default_rng(42)
    n_samples = 10
    df = pd.DataFrame({
        'f1': rng.normal(size=n_samples),
        'f2': rng.normal(size=n_samples),
        'label': [0, 1] * (n_samples // 2),
    })
    path = _write_csv(tmp_path, 'split.csv', df)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        out_features,
    ) = load_and_split_data(
        path,
        split_mode='train_val_test',
        val_size=0.2,
        test_size=0.2,
    )

    assert len(X_train) == 6
    assert len(X_val) == 2
    assert len(X_test) == 2
    assert out_features == 2

    # Ensure labels were preserved and stratified
    assert set(y_train.unique()) == {0, 1}
    assert set(y_val.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}


def test_load_and_split_data_without_labels(tmp_path):
    df = pd.DataFrame({
        'f1': [0.0, 1.0, 2.0, 3.0],
        'f2': [4.0, 5.0, 6.0, 7.0],
    })
    path = _write_csv(tmp_path, 'unlabeled.csv', df)

    X_train, X_val, y_train, y_val, out_features = load_and_split_data(path, split_mode='train_val')

    assert out_features == 2
    assert y_train is None and y_val is None
    assert len(X_train) + len(X_val) == len(df)


def test_load_dataset_only_npz_support(tmp_path):
    X = np.array([[0, 1], [2, 3], [4, 5]], dtype=float)
    y = np.array([0, 1, 0])
    path = tmp_path / 'dataset.npz'
    np.savez(path, X=X, y=y)

    features, labels, out_features = load_dataset_only(str(path))

    assert out_features == 2
    assert features.shape == (3, 2)
    assert labels.tolist() == [0, 1, 0]


def test_load_and_split_data_respects_sample_feature_limits(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        'f1': rng.normal(size=20),
        'f2': rng.normal(size=20),
        'f3': rng.normal(size=20),
        'label': np.tile([0, 1], 10),
    })
    path = _write_csv(tmp_path, 'limited.csv', df)

    X_train, X_val, y_train, y_val, out_features = load_and_split_data(
        path,
        split_mode='train_val',
        n_samples=10,
        n_features=2,
    )

    assert len(X_train) + len(X_val) == 10
    assert list(X_train.columns) == ['f1', 'f2']
    assert out_features == 2
