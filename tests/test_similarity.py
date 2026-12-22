import pytest

from src.similarity import cosine_similarity


@pytest.mark.parametrize(("other", "expected"), [([1, 0], 1), ([0, 1], 0), ([-1, 0], -1)])
def test_unit_vectors(other, expected):
    assert cosine_similarity([1, 0], other) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [[], [1], [0, 0], [float("nan"), 0], [float("inf"), 0]])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        cosine_similarity([1, 0], bad)


def test_extreme_magnitudes():
    assert cosine_similarity([1e308, 1e308], [1e-300, 1e-300]) == pytest.approx(1)
