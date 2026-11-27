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