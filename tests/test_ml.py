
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


def test_apply_threshold():

    assert ml_utils.apply_threshold(
        [0.2, 0.5, 0.7]
    ) == [0, 1, 1]


def test_apply_threshold_custom():

    assert ml_utils.apply_threshold(
        [0.3, 0.6, 0.8], threshold=0.6
    ) == [0, 1, 1]
