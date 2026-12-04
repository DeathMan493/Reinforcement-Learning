import pytest

from scripts.analyze_improvement import paired


def test_paired_analysis_preserves_seed_order_and_negative_outcomes():
    result = paired([4, 1, 3], [2, 2, 3])
    assert result["differences"] == [2, -1, 0]
    assert result["positive_seeds"] == 1
    assert result["mean"] == pytest.approx(1 / 3)
    assert result["sd"] == pytest.approx((7 / 3) ** 0.5)


def test_paired_analysis_rejects_unmatched_seed_counts():
    with pytest.raises(ValueError):
        paired([1, 2, 3], [1, 2])
