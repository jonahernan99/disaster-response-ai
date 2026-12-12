import math

import numpy as np
import pytest

from disasterai.analytics import stats as st


def test_chi_square_2x2_by_hand():
    # Expected counts are all 25; each cell is off by 15, so chi2 = 4 * 15**2 / 25 = 36.
    result = st.chi_square_independence([[40, 10], [10, 40]])
    assert result.statistic == pytest.approx(36.0)
    assert result.dof == 1
    assert result.cramers_v == pytest.approx(math.sqrt(36 / 100))
    # In a 2x2 table every adjusted residual has the size of sqrt(chi2).
    assert np.abs(result.adjusted_residuals) == pytest.approx(np.full((2, 2), 6.0))
    assert result.adjusted_residuals[0, 0] > 0 > result.adjusted_residuals[0, 1]


def test_chi_square_perfect_association_has_v_of_one():
    result = st.chi_square_independence([[30, 0, 0], [0, 20, 0], [0, 0, 10]])
    assert result.cramers_v == pytest.approx(1.0)
    assert result.p_value < 1e-10


def test_chi_square_rejects_bad_tables():
    with pytest.raises(ValueError):
        st.chi_square_independence([[1, 2, 3]])
    with pytest.raises(ValueError):
        st.chi_square_independence([[1, 0], [2, 0]])


def test_month_days_counts_leap_years():
    days = st.month_days([2023, 2024])
    assert days[1] == 28 + 29
    assert sum(days) == 365 + 366


def test_seasonality_adjusts_for_month_length():
    years = [2019, 2020, 2021, 2022]
    counts = st.month_days(years)  # one event per day: no seasonality at all
    result = st.seasonality(counts, years)
    assert result.statistic == pytest.approx(0.0)
    assert result.ratio == pytest.approx([1.0] * 12)
    assert result.n == sum(counts)


def test_seasonality_detects_a_peak():
    years = [2021, 2022, 2023]
    counts = [100] * 12
    counts[3] = 300
    result = st.seasonality(counts, years)
    assert result.p_value < 1e-10
    assert max(range(12), key=lambda m: result.ratio[m]) == 3


def test_seasonality_needs_twelve_months():
    with pytest.raises(ValueError):
        st.seasonality([1, 2, 3], [2020])


def test_holm():
    assert st.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert st.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert st.holm([]) == []


def test_compare_groups_finds_a_shifted_group():
    rng = np.random.default_rng(0)
    samples = {
        "low": rng.poisson(2, 300),
        "same": rng.poisson(2, 300),
        "high": rng.poisson(20, 300),
    }
    result = st.compare_groups(samples)
    assert result.groups == ["low", "same", "high"]
    assert result.kruskal_p < 1e-20
    assert 0 < result.epsilon_squared < 1
    assert 0 < result.eta_squared < 1
    pairs = {(pair["a"], pair["b"]): pair for pair in result.pairs}
    assert pairs[("low", "same")]["p_holm"] > 0.05
    assert pairs[("low", "high")]["p_holm"] < 1e-10
    assert pairs[("low", "high")]["prob_a_greater"] < 0.05
    assert pairs[("same", "high")]["p_holm"] >= pairs[("same", "high")]["p"]


def test_compare_groups_skips_empty_groups_and_needs_two():
    result = st.compare_groups({"a": [1, 2, 3], "b": [4, 5, 6], "empty": []})
    assert result.groups == ["a", "b"]
    with pytest.raises(ValueError):
        st.compare_groups({"a": [1, 2], "b": []})


def test_circular_shift_test_finds_a_shared_cycle():
    months = np.arange(84)
    x = np.sin(months * 2 * np.pi / 40)
    y = x + np.random.default_rng(1).normal(0, 0.2, 84)
    result = st.circular_shift_test(x, y, st.spearman)
    assert result.statistic > 0.9
    assert result.p_value < 0.05
    assert result.shifts == 84 - 2 * 12 + 1


def test_circular_shift_test_on_unrelated_series():
    rng = np.random.default_rng(2)
    result = st.circular_shift_test(rng.normal(size=84), rng.normal(size=84), st.spearman)
    assert result.p_value > 0.05


def test_circular_shift_test_rejects_short_or_unequal_series():
    with pytest.raises(ValueError):
        st.circular_shift_test([1, 2, 3], [1, 2], st.spearman)
    with pytest.raises(ValueError):
        st.circular_shift_test(list(range(20)), list(range(20)), st.spearman)
