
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


def test_confusion_counts():

    tp, tn, fp, fn = ml_utils.confusion_counts(
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 1, 1, 0]
    )

    assert tp == 2
    assert tn == 2
    assert fp == 1
    assert fn == 1


def test_confusion_counts_all_correct():

    tp, tn, fp, fn = ml_utils.confusion_counts(
        [1, 1, 0, 0],
        [1, 1, 0, 0]
    )

    assert (tp, tn, fp, fn) == (2, 2, 0, 0)


def test_precision_recall():

    precision, recall = ml_utils.precision_recall(
        8, 2, 3, 2
    )

    assert precision == 8 / 11
    assert recall == 8 / 10


def test_precision_recall_zero_division():

    precision, recall = ml_utils.precision_recall(
        0, 5, 0, 0
    )

    assert precision == 0.0
    assert recall == 0.0


def test_f1_score():

    result = ml_utils.f1(0.8, 0.5)

    assert result == pytest.approx(0.6153846)


def test_f1_zero_division():

    result = ml_utils.f1(0.0, 0.0)

    assert result == 0.0


def test_encode_empty_list():
    assert ml_utils.encode_labels([]) == []


def test_split_custom_test_size():
    X = [[i, i * 2] for i in range(40)]
    y = [0] * 28 + [1] * 12

    a, b, c, d, scaler = ml_utils.split_and_scale(
        X, y, test_size=0.2
    )

    assert len(a) == 32
    assert len(b) == 8
    assert sum(d) == 2


def test_apply_threshold_empty():
    assert ml_utils.apply_threshold([]) == []


def test_f1_perfect_score():
    assert ml_utils.f1(1.0, 1.0) == 1.0
