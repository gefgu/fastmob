"""Correctness tests for the maximum-likelihood distance-distribution fits."""

from __future__ import annotations

import numpy as np
import pytest
from fastmob.measures.fitting import (
    DistributionFit,
    compare_distance_distributions,
    fit_distance_distribution,
)
from fastmob.measures.fitting.distance_distribution._likelihood import _Grid

pytestmark = pytest.mark.filterwarnings("ignore:xmax was not given")


def _truncated_powerlaw(n, r0=1.5, beta=1.75, kappa=400.0, seed=0):
    rng = np.random.default_rng(seed)
    grid = np.geomspace(1e-2, 3000, 20000)
    pdf = (grid + r0) ** -beta * np.exp(-grid / kappa)
    cdf = np.cumsum(pdf * np.gradient(grid))
    cdf /= cdf[-1]
    return np.interp(rng.random(n), cdf, grid)


def test_truncated_powerlaw_recovers_parameters_inside_the_confidence_interval():
    fit = fit_distance_distribution(_truncated_powerlaw(50_000), "truncated_powerlaw", n_bootstrap=40)

    assert isinstance(fit, DistributionFit)
    assert fit.at_bound == ()
    for name, truth in {"r0": 1.5, "beta": 1.75, "kappa": 400.0}.items():
        assert fit.ci_low[name] <= truth <= fit.ci_high[name], name
        assert fit.std_errors[name] > 0


def test_lognormal_recovers_parameters():
    values = np.random.default_rng(1).lognormal(1.0, 0.8, 5000)
    fit = fit_distance_distribution(values, "lognormal", n_bootstrap=20)

    assert fit.parameters["mu"] == pytest.approx(1.0, abs=0.05)
    assert fit.parameters["sigma"] == pytest.approx(0.8, abs=0.05)


def test_pure_powerlaw_data_put_the_cutoff_at_its_bound():
    values = np.random.default_rng(2).pareto(1.2, 50_000) + 1.0
    fit = fit_distance_distribution(values, "truncated_powerlaw", n_bootstrap=0)

    assert "kappa" in fit.at_bound
    assert fit.parameters["beta"] == pytest.approx(2.2, abs=0.15)


def test_comparison_prefers_the_generating_family_and_weights_sum_to_one():
    values = _truncated_powerlaw(30_000, seed=3)
    table = compare_distance_distributions(values)

    assert table.column("family").to_pylist()[0] == "truncated_powerlaw"
    assert sum(table.column("akaike_weight").to_pylist()) == pytest.approx(1.0)
    assert table.column("delta_aic").to_pylist()[0] == 0.0
    aic = table.column("aic").to_pylist()
    assert aic == sorted(aic)


def test_goodness_of_fit_accepts_the_true_model_and_rejects_a_wrong_one():
    values = np.random.default_rng(4).lognormal(1.0, 0.8, 3000)

    right = fit_distance_distribution(values, "lognormal", n_bootstrap=0, n_gof=30)
    wrong = fit_distance_distribution(values, "exponential", n_bootstrap=0, n_gof=30)

    assert right.gof_p_value > 0.05
    assert wrong.gof_p_value < 0.05


def test_range_excluded_values_and_cdf_behaviour():
    values = np.concatenate([np.zeros(100), np.random.default_rng(5).lognormal(1.0, 0.8, 2000)])
    fit = fit_distance_distribution(values, "lognormal", xmin=0.5, xmax=50.0, n_bootstrap=0)

    assert fit.n + fit.n_excluded == len(values)
    assert fit.n_excluded >= 100
    cdf = fit.cdf([0.5, 5.0, 50.0])
    assert cdf[0] == pytest.approx(0.0)
    assert cdf[-1] == pytest.approx(1.0)
    assert np.all(np.diff(cdf) > 0)
    assert fit.pdf([0.1, 100.0]).tolist() == [0.0, 0.0]
    assert fit.summary().column("parameter").to_pylist() == ["mu", "sigma"]


def test_invalid_input_is_rejected():
    values = np.random.default_rng(6).lognormal(1.0, 0.8, 100)
    with pytest.raises(ValueError, match="Unknown family"):
        fit_distance_distribution(values, "gamma")
    with pytest.raises(ValueError, match="At least 20"):
        fit_distance_distribution(values[:5])
    with pytest.raises(ValueError, match="xmin"):
        fit_distance_distribution(values, xmin=5.0, xmax=1.0)
    with pytest.raises(ValueError, match="confidence"):
        fit_distance_distribution(values, confidence=1.5)


def test_fit_is_reproducible_with_a_seed():
    values = np.random.default_rng(7).lognormal(1.0, 0.8, 2000)
    a = fit_distance_distribution(values, "lognormal", n_bootstrap=10, random_state=3)
    b = fit_distance_distribution(values, "lognormal", n_bootstrap=10, random_state=3)

    assert a.parameters == b.parameters
    assert a.ci_low == b.ci_low


def test_shifted_powerlaw_beats_the_truncated_one_when_there_is_no_cutoff():
    values = np.random.default_rng(8).pareto(1.2, 40_000) + 1.0
    table = compare_distance_distributions(values, ["shifted_powerlaw", "truncated_powerlaw"])
    rows = {row["family"]: row for row in table.to_pylist()}

    # The extra cutoff parameter buys nothing: the simpler model is within 2 AIC units or better.
    assert rows["shifted_powerlaw"]["aic"] - rows["truncated_powerlaw"]["aic"] < 2.0
    assert "kappa" in rows["truncated_powerlaw"]["at_bound"]


def test_resampling_whole_groups_widens_the_interval_of_clustered_values():
    rng = np.random.default_rng(9)
    users = 40
    shifts = rng.normal(0.0, 0.4, users)  # each user has their own typical distance
    values = np.concatenate([rng.lognormal(1.0 + shift, 0.5, 200) for shift in shifts])
    owner = np.repeat(np.arange(users), 200)

    plain = fit_distance_distribution(values, "lognormal", n_bootstrap=60)
    clustered = fit_distance_distribution(values, "lognormal", n_bootstrap=60, groups=owner)

    assert clustered.std_errors["mu"] > 3 * plain.std_errors["mu"]
    assert clustered.parameters == plain.parameters  # the estimate itself does not change


def test_groups_must_match_the_values():
    with pytest.raises(ValueError, match="groups"):
        fit_distance_distribution(np.arange(1.0, 101.0), "lognormal", groups=[1, 2, 3])


def test_a_parameter_at_its_bound_has_no_interval():
    values = np.random.default_rng(10).pareto(1.2, 40_000) + 1.0
    fit = fit_distance_distribution(values, "truncated_powerlaw", n_bootstrap=10)

    assert "kappa" in fit.at_bound
    assert np.isnan(fit.std_errors["kappa"]) and np.isnan(fit.ci_low["kappa"])
    assert fit.summary().column("at_bound").to_pylist()[-1] is True


def test_degenerate_family_is_ranked_after_the_others_and_has_no_weight():
    values = np.random.default_rng(5).exponential(1000.0, size=300) + 1.0

    table = compare_distance_distributions(values, xmin=1.0)
    rows = table.to_pydict()

    assert rows["family"][0] == "exponential"
    flags = rows["degenerate"]
    assert flags == sorted(flags)  # clean fits first
    assert any(flags)
    for flag, weight in zip(flags, rows["akaike_weight"]):
        assert np.isnan(weight) == flag
    clean_weights = [w for f, w in zip(flags, rows["akaike_weight"]) if not f]
    assert sum(clean_weights) == pytest.approx(1.0)

    plain = compare_distance_distributions(values, xmin=1.0, degenerate_last=False).to_pydict()
    assert plain["aic"] == sorted(plain["aic"])
    assert sum(plain["akaike_weight"]) == pytest.approx(1.0)


def test_bounds_override_the_search_range_and_are_checked():
    values = _truncated_powerlaw(20_000)

    fit = fit_distance_distribution(values, "truncated_powerlaw", n_bootstrap=0, bounds={"kappa": (50.0, 100.0)})

    assert fit.bounds["kappa"] == (50.0, 100.0)
    assert "kappa" in fit.at_bound
    with pytest.raises(ValueError, match="not parameters"):
        fit_distance_distribution(values, "powerlaw", bounds={"kappa": (1.0, 2.0)})
    with pytest.raises(ValueError, match="low < high"):
        fit_distance_distribution(values, "powerlaw", bounds={"beta": (3.0, 2.0)})
    shared = compare_distance_distributions(values, ["powerlaw", "exponential"], bounds={"kappa": (10.0, 1e4)})
    assert shared.num_rows == 2  # names a family does not have are ignored for it


def test_profile_interval_is_closed_for_an_identified_cutoff_and_open_for_a_missing_one():
    cutoff = fit_distance_distribution(_truncated_powerlaw(50_000), "truncated_powerlaw", n_bootstrap=0)
    closed = cutoff.profile("kappa")
    assert not closed.low_open and not closed.high_open
    assert closed.low <= 400.0 <= closed.high

    pure = np.random.default_rng(3).pareto(1.2, size=20_000) + 1.0
    pure = pure[pure < 200]
    none = fit_distance_distribution(pure, "truncated_powerlaw", n_bootstrap=0).profile("kappa")
    assert none.high_open and not none.low_open
    assert "no upper limit" in str(none)
    assert none.table.num_rows > 5
    with pytest.raises(ValueError, match="not a parameter"):
        cutoff.profile("sigma")


def test_exact_likelihood_agrees_with_the_grouped_fit_and_resamples_groups():
    values = _truncated_powerlaw(4000)
    grouped = fit_distance_distribution(values, "lognormal", n_bootstrap=0)
    exact = fit_distance_distribution(values, "lognormal", likelihood="exact", n_bootstrap=0)

    assert exact.likelihood == "exact" and exact.values is not None
    for name in grouped.parameters:
        assert exact.parameters[name] == pytest.approx(grouped.parameters[name], rel=0.05, abs=0.05)

    users = np.repeat(np.arange(40), 100)
    clustered = fit_distance_distribution(
        values, "lognormal", likelihood="exact", n_bootstrap=10, groups=users, random_state=1
    )
    assert clustered.std_errors["sigma"] > 0
    with pytest.raises(ValueError, match="n_gof"):
        fit_distance_distribution(values, "lognormal", likelihood="exact", n_gof=5)
    with pytest.raises(ValueError, match="likelihood"):
        fit_distance_distribution(values, "lognormal", likelihood="other")


def test_profile_interval_covers_the_truth_at_the_nominal_rate_without_a_grid():
    covered = 0
    runs = 120
    for seed in range(runs):
        values = np.random.default_rng(100 + seed).exponential(50.0, size=1000)
        fit = fit_distance_distribution(values, "exponential", xmin=0.5, xmax=2000.0, n_bootstrap=0)
        interval = fit.profile("kappa")
        covered += interval.low <= 50.0 <= interval.high
    assert 0.88 <= covered / runs <= 1.0


def test_profile_reports_nuisance_parameters_that_reach_a_bound():
    values = np.random.default_rng(5).exponential(1000.0, size=300) + 1.0
    fit = fit_distance_distribution(values, "truncated_powerlaw", xmin=1.0, xmax=1e5, n_bootstrap=0)
    interval = fit.profile("kappa")
    assert isinstance(interval.nuisance_at_bound, tuple)
    assert fit.profile("kappa", confidence=0.5).high - fit.profile("kappa", confidence=0.5).low < (
        interval.high - interval.low
    )


def test_legitimate_limits_are_not_degenerate_but_artificial_edges_are():
    rng = np.random.default_rng(3)
    pure = rng.pareto(1.6, size=20_000) + 1.0
    cutoff_free = fit_distance_distribution(pure, "truncated_powerlaw", n_bootstrap=0, xmax=1e7)
    assert "kappa" in cutoff_free.limits and "kappa" not in cutoff_free.degenerate

    steep = np.random.default_rng(5).exponential(1000.0, size=300) + 1.0
    shifted = fit_distance_distribution(steep, "shifted_powerlaw", xmin=1.0, n_bootstrap=0)
    assert "beta" in shifted.degenerate
    table = compare_distance_distributions(steep, xmin=1.0, xmax=1e5).to_pydict()
    assert table["degenerate"][table["family"].index("shifted_powerlaw")] is True


def test_a_missing_xmax_warns_for_families_with_a_cutoff():
    values = _truncated_powerlaw(2000)
    with pytest.warns(UserWarning, match="xmax was not given"):
        fit_distance_distribution(values, "truncated_powerlaw", n_bootstrap=0)


@pytest.mark.parametrize("likelihood", ["grouped", "exact"])
@pytest.mark.parametrize("family", ["powerlaw", "exponential", "lognormal", "shifted_powerlaw", "truncated_powerlaw"])
def test_the_reported_log_likelihood_is_that_of_the_reported_parameters(family, likelihood):
    """The search runs in Rust; the densities behind ``pdf`` and ``cdf`` are in Python. They must agree."""
    x = np.random.default_rng(4).lognormal(1.0, 0.9, size=3000)

    fit = fit_distance_distribution(x, family, likelihood=likelihood, xmax=200.0, n_bootstrap=0)

    if likelihood == "grouped":
        masses = _Grid(fit.xmin, fit.xmax, len(fit.counts)).masses(family, list(fit.parameters.values()))
        expected = float(fit.counts @ np.log(np.clip(masses, 1e-300, None)))
    else:
        expected = float(np.log(fit.pdf(x[(x >= fit.xmin) & (x <= fit.xmax)])).sum())
    assert fit.log_likelihood == pytest.approx(expected, rel=1e-9)
