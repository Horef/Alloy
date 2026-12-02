"""Tests for stats: Wilson intervals, Cohen's kappa and weighted rates against hand-computed values."""
import math

import pytest

from chatbot_eval.stats import (
    cluster_bootstrap_intervals, cohen_kappa, effective_sample_size, mcnemar_exact, paired_difference, weighted_rate,
    wilson_interval,
)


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


def test_mcnemar_exact_is_a_two_sided_binomial_test_on_the_discordant_pairs():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact(10, 0) == mcnemar_exact(0, 10)
    # 2 * P(X <= 2) for X ~ Binomial(10, 0.5) = 2 * (1 + 10 + 45) / 1024
    assert mcnemar_exact(2, 8) == pytest.approx(112 / 1024)
    assert mcnemar_exact(1, 1) == 1.0


def test_paired_interval_reduces_to_the_unpaired_newcombe_interval_when_the_phi_correction_is_zero():
    # a=d=b=c gives ad - bc = 0, so phi = 0 and the interval is Newcombe's unpaired one for two equal Wilson intervals
    low1, high1 = wilson_interval(50, 100)
    result = paired_difference(25, 25, 25, 25)
    assert result["delta"] == 0.0
    assert result["interval_95"][0] == pytest.approx(-(high1 - 0.5) * math.sqrt(2))
    assert result["interval_95"][1] == pytest.approx((high1 - 0.5) * math.sqrt(2))


def test_paired_interval_is_narrower_when_the_runs_agree_and_covers_a_real_difference():
    agreeing = paired_difference(60, 12, 3, 25)
    unrelated = paired_difference(25, 25, 25, 25)
    assert agreeing["delta"] == pytest.approx(0.09)
    low, high = agreeing["interval_95"]
    assert low < 0.09 < high and low > 0 - 1e-9
    assert high - low < unrelated["interval_95"][1] - unrelated["interval_95"][0]
    assert paired_difference(0, 0, 0, 0)["interval_95"] is None
    nothing_changed = paired_difference(0, 0, 0, 40)
    assert nothing_changed["delta"] == 0.0 and nothing_changed["interval_95"][0] <= 0 <= nothing_changed["interval_95"][1]
    assert paired_difference(0, 30, 0, 0)["interval_95"][1] <= 1.0


def test_cluster_bootstrap_is_seeded_and_wider_than_wilson_when_clusters_are_uniform():
    # 20 clusters of 5 rows whose hit counts vary from 0 to 5: rows of one cluster move together
    table = {"rate": {f"c{i}": ((i * 7) % 6, 5) for i in range(20)}}
    first = cluster_bootstrap_intervals(table, iterations=500, seed=1)["rate"]
    assert first == cluster_bootstrap_intervals(table, iterations=500, seed=1)["rate"]
    assert first != cluster_bootstrap_intervals(table, iterations=500, seed=2)["rate"]
    hits = sum(count for count, _ in table["rate"].values())
    low, high = wilson_interval(hits, 100)
    assert high - low < first[1] - first[0]
    assert first[0] < hits / 100 < first[1]


def test_cluster_bootstrap_shares_resamples_across_rates_and_skips_empty_or_disabled_ones():
    table = {
        "all": {"a": (1, 2), "b": (0, 2), "c": (2, 2), "d": (1, 2)},
        "same_rows": {"a": (1, 2), "b": (0, 2), "c": (2, 2), "d": (1, 2)},
        "never": {"a": (0, 0), "b": (0, 0)},
    }
    result = cluster_bootstrap_intervals(table, iterations=200, seed=0)
    assert result["all"] == result["same_rows"]
    assert result["never"] is None
    assert cluster_bootstrap_intervals(table, iterations=0, seed=0) == {name: None for name in table}
    assert cluster_bootstrap_intervals({}, iterations=10, seed=0) == {}
