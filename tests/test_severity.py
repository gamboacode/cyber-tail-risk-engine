import numpy as np
import pytest

from cyber_tail_risk_engine.severity import (
    compute_var_es,
    fit_gpd_mle,
    fit_pareto_mle,
    sample_pareto,
    simulate_compound_losses,
)


def test_fit_pareto_mle_recovers_parameters() -> None:
    rng = np.random.default_rng(101)
    alpha_true = 2.5
    scale_true = 25_000.0
    draws = sample_pareto(rng, n=8000, alpha=alpha_true, scale=scale_true)

    fit = fit_pareto_mle(draws, scale=scale_true)
    assert fit.n_obs == 8000
    assert fit.scale == pytest.approx(scale_true)
    assert abs(fit.alpha - alpha_true) / alpha_true < 0.05
    assert abs(fit.xi - (1.0 / alpha_true)) / (1.0 / alpha_true) < 0.05
    assert np.isfinite(fit.log_likelihood)


def test_fit_gpd_mle_on_pareto_exceedances() -> None:
    rng = np.random.default_rng(202)
    alpha_true = 2.5
    scale_true = 25_000.0
    threshold = 60_000.0
    draws = sample_pareto(rng, n=12_000, alpha=alpha_true, scale=scale_true)

    fit = fit_gpd_mle(draws, threshold=threshold)
    expected_sigma = threshold / alpha_true
    expected_xi = 1.0 / alpha_true

    assert fit.success
    assert fit.n_exceedances > 500
    assert abs(fit.xi - expected_xi) / expected_xi < 0.20
    assert abs(fit.sigma - expected_sigma) / expected_sigma < 0.20


def test_compound_losses_and_var_es_ordering() -> None:
    rng = np.random.default_rng(303)
    counts = rng.poisson(lam=100.0, size=2000)

    losses = simulate_compound_losses(
        counts,
        severity_sampler=lambda g, n: sample_pareto(g, n, alpha=2.5, scale=10_000.0),
        rng=rng,
    )
    assert losses.shape == (2000,)
    assert np.all(losses > 0.0)

    m95 = compute_var_es(losses, confidence=0.95)
    m99 = compute_var_es(losses, confidence=0.99)

    assert m95.es >= m95.var
    assert m99.es >= m99.var
    assert m99.var >= m95.var


def test_zero_event_paths_and_input_validation() -> None:
    rng = np.random.default_rng(404)
    zero_losses = simulate_compound_losses(
        [0, 0, 0],
        severity_sampler=lambda g, n: sample_pareto(g, n, alpha=2.0, scale=1000.0),
        rng=rng,
    )
    assert np.array_equal(zero_losses, np.zeros(3, dtype=np.float64))

    with pytest.raises(ValueError):
        fit_pareto_mle([])

    with pytest.raises(ValueError):
        fit_gpd_mle([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], threshold=55.0)

    with pytest.raises(ValueError):
        compute_var_es([1.0, 2.0, 3.0], confidence=1.2)


from cyber_tail_risk_engine.severity import evaluate_gpd_thresholds


def test_evaluate_gpd_thresholds_stability_and_mean_excess() -> None:
    rng = np.random.default_rng(505)
    alpha_true = 2.3
    scale_true = 20_000.0
    draws = sample_pareto(rng, n=15_000, alpha=alpha_true, scale=scale_true)

    pts = evaluate_gpd_thresholds(draws, quantiles=(0.75, 0.85, 0.90, 0.95))
    assert len(pts) == 4

    thresholds = [p.threshold for p in pts]
    mean_excesses = [p.empirical_mean_excess for p in pts]
    assert thresholds == sorted(thresholds)
    assert all(p.n_exceedances > 0 for p in pts)
    assert all(p.sigma > 0.0 for p in pts)
    assert all(p.xi > 0.0 for p in pts)
    # For heavy-tailed Pareto draws with xi > 0, empirical mean excess trends upward with u
    assert mean_excesses[-1] > mean_excesses[0]


def test_evaluate_gpd_thresholds_rejects_bad_quantiles() -> None:
    with pytest.raises(ValueError):
        evaluate_gpd_thresholds([10.0, 20.0, 30.0], quantiles=(1.1,))