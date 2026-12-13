
import pytest
import ml_utils


def test_encode_labels():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


def test_encode_invalid_label():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])
