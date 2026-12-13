
import pytest
import ml_utils


def test_encode_labels():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


def test_encode_invalid_label():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_scaler_uses_training_data_only():

    import numpy as np

    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)

    assert len(a) == 30
    assert len(b) == 10

    assert np.allclose(
        a.mean(axis=0), [0, 0], atol=1e-6
    )

    assert sum(d) == 3
