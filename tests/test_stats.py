"""Tests for stats: Wilson intervals, Cohen's kappa and weighted rates against hand-computed values."""
import pytest

from chatbot_eval.stats import cohen_kappa, effective_sample_size, weighted_rate, wilson_interval


def test_wilson_interval_matches_known_values_and_handles_edges():
    low, high = wilson_interval(5, 10)
    assert (round(low, 4), round(high, 4)) == (0.2366, 0.7634)
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and round(high, 4) == 0.2775
    assert wilson_interval(0, 0) is None


def test_kappa_of_a_two_by_two_table():
    first = ["y"] * 25 + ["n"] * 25
    second = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    result = cohen_kappa(first, second)
    assert result["observed_agreement"] == pytest.approx(0.7)
    assert result["expected_agreement"] == pytest.approx(0.5)
    assert result["kappa"] == pytest.approx(0.4)
    assert result["interval_95"][0] < 0.4 < result["interval_95"][1]


def test_kappa_is_undefined_for_a_single_label_and_one_for_identical_labelings():
    assert cohen_kappa(["a", "a", "a"], ["a", "a", "a"])["kappa"] is None
    assert cohen_kappa(["a", "b", "c", "a"], ["a", "b", "c", "a"])["kappa"] == pytest.approx(1.0)
    assert cohen_kappa([], [])["kappa"] is None


def test_weights_change_kappa_and_widen_its_interval():
    first = ["h", "h", "o", "o", "o", "o", "o", "o"]
    second = ["h", "o", "o", "o", "o", "o", "o", "o"]
    plain = cohen_kappa(first, second)
    weighted = cohen_kappa(first, second, weights=[1, 1, 10, 10, 10, 10, 10, 10])
    assert weighted["kappa"] != pytest.approx(plain["kappa"])
    assert weighted["effective_n"] < weighted["n"]
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_weighted_rate_uses_the_effective_sample_size():
    assert effective_sample_size([1, 1, 1, 1]) == pytest.approx(4)
    assert effective_sample_size([1, 3]) == pytest.approx(16 / 10)
    equal = weighted_rate([True, False, False, False], [1, 1, 1, 1])
    assert equal["rate"] == pytest.approx(0.25) and equal["interval_95"] == wilson_interval(1, 4)
    skewed = weighted_rate([True, False], [1, 9])
    assert skewed["rate"] == pytest.approx(0.1)
    assert weighted_rate([], [])["rate"] is None
