from __future__ import annotations

import numpy as np
import pytest

from cyber_tail_risk_engine.hawkes import (
    fit_hawkes_mle,
    hawkes_compensator,
    hawkes_log_likelihood,
)
from cyber_tail_risk_engine.hawkes import fit_hawkes_mle, hawkes_log_likelihood, rescaled_intervals


def _naive_log_likelihood(
    event_times: list[float],
    mu: float,
    alpha: float,
    beta: float,
    horizon: float,
) -> float:
    """Direct O(N^2) reference implementation for unit test verification."""
    times = np.asarray(event_times, dtype=np.float64)
    ll = 0.0
    for i, t_i in enumerate(times):
        prior = times[:i]
        excitation = float(np.sum(alpha * np.exp(-beta * (t_i - prior)))) if prior.size > 0 else 0.0
        intensity_i = mu + excitation
        ll += float(np.log(intensity_i))

    compensator = mu * horizon + (alpha / beta) * float(
        np.sum(1.0 - np.exp(-beta * (horizon - times)))
    )
    return ll - compensator


def _simulate_hawkes_thinning(
    mu: float,
    alpha: float,
    beta: float,
    horizon: float,
    rng: np.random.Generator,
) -> list[float]:
    """Ogata's thinning simulation for a univariate exponential Hawkes process."""
    t = 0.0
    events: list[float] = []
    # Sum of decayed unit impulses at current time t
    r_curr = 0.0

    while t < horizon:
        upper_bound = mu + alpha * r_curr
        w = rng.exponential(1.0 / upper_bound)
        t_next = t + w
        if t_next > horizon:
            break

        # Decay excitation from previous time t to candidate t_next
        r_cand = r_curr * np.exp(-beta * (t_next - t))
        lambda_cand = mu + alpha * r_cand
        if rng.uniform() <= lambda_cand / upper_bound:
            events.append(float(t_next))
            r_curr = r_cand + 1.0
        else:
            r_curr = r_cand
        t = float(t_next)

    return events


def test_log_likelihood_matches_naive_reference() -> None:
    events = [0.2, 0.35, 1.1, 1.15, 2.4, 3.8]
    horizon = 4.5
    mu, alpha, beta = 0.6, 0.7, 1.4

    got = hawkes_log_likelihood(events, mu=mu, alpha=alpha, beta=beta, horizon=horizon)
    expected = _naive_log_likelihood(events, mu=mu, alpha=alpha, beta=beta, horizon=horizon)
    assert got == pytest.approx(expected, rel=1e-10, abs=1e-10)


def test_compensator_matches_integral_formula() -> None:
    events = [0.5, 1.7, 3.2]
    horizon = 5.0
    mu, alpha, beta = 0.4, 0.5, 1.1

    expected = mu * horizon + (alpha / beta) * np.sum(
        1.0 - np.exp(-beta * (horizon - np.asarray(events)))
    )
    assert hawkes_compensator(events, mu=mu, alpha=alpha, beta=beta, horizon=horizon) == pytest.approx(
        expected, rel=1e-12, abs=1e-12
    )


@pytest.mark.parametrize("bad_events", [[], [np.nan, 1.0], [1.0, np.inf]])
def test_prepare_events_rejects_invalid_inputs(bad_events: list[float]) -> None:
    with pytest.raises(ValueError):
        hawkes_log_likelihood(bad_events, mu=0.5, alpha=0.3, beta=1.0, horizon=2.0)


def test_horizon_less_than_max_event_raises() -> None:
    with pytest.raises(ValueError):
        hawkes_log_likelihood([0.5, 2.0], mu=0.5, alpha=0.3, beta=1.0, horizon=1.5)


def test_fit_hawkes_mle_on_simulated_stream() -> None:
    rng = np.random.default_rng(42)
    true_mu, true_alpha, true_beta = 1.2, 0.8, 1.6
    horizon = 40.0
    events = _simulate_hawkes_thinning(
        mu=true_mu, alpha=true_alpha, beta=true_beta, horizon=horizon, rng=rng
    )
    assert len(events) > 20

    res = fit_hawkes_mle(events, horizon=horizon)
    assert res.mu > 0.0
    assert res.alpha >= 0.0
    assert res.beta > 0.0
    assert 0.0 <= res.branching_ratio < 1.0
    assert np.isfinite(res.log_likelihood)

    # MLE log-likelihood should be at least as high as a zero-excitation baseline
    baseline_ll = hawkes_log_likelihood(
        events, mu=len(events) / horizon, alpha=0.0, beta=true_beta, horizon=horizon
    )
    assert res.log_likelihood >= baseline_ll

    assert res.mu == pytest.approx(true_mu, rel=0.5)
    assert res.alpha == pytest.approx(true_alpha, rel=0.75)
    assert res.beta == pytest.approx(true_beta, rel=1.0)


def _simulate_single_hawkes_exp(
    mu: float,
    alpha: float,
    beta: float,
    horizon: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact Ogata thinning for a 1-D exponential Hawkes process on [0, horizon]."""
    assert alpha < beta, "Stationarity requires alpha < beta"
    t = 0.0
    r = 0.0  # sum_{t_i <= t} exp(-beta * (t - t_i))
    events: list[float] = []

    while True:
        lam_t = mu + alpha * r
        lam_star = mu + alpha * (r + 1.0)  # upper bound before next arrival
        w = float(rng.exponential(1.0 / lam_star))
        t_next = t + w
        if t_next >= horizon:
            break

        decay = float(np.exp(-beta * w))
        r_cand = decay * r
        lam_cand = mu + alpha * r_cand

        if float(rng.uniform()) <= lam_cand / lam_star:
            t = t_next
            r = r_cand + 1.0
            events.append(t)
        else:
            t = t_next
            r = r_cand
            _ = lam_t  # kept for clarity of thinning bound

    return np.asarray(events, dtype=np.float64)


def test_single_stream_parameter_recovery() -> None:
    rng = np.random.default_rng(123)
    mu_true, alpha_true, beta_true = 0.8, 0.6, 1.5
    horizon = 1500.0

    events = _simulate_single_hawkes_exp(
        mu=mu_true,
        alpha=alpha_true,
        beta=beta_true,
        horizon=horizon,
        rng=rng,
    )
    assert events.size > 500

    res = fit_hawkes_mle(events, horizon=horizon)
    assert res.success
    assert res.branching_ratio < 1.0
    assert abs(res.mu - mu_true) / mu_true < 0.20
    assert abs(res.alpha - alpha_true) / alpha_true < 0.30
    assert abs(res.beta - beta_true) / beta_true < 0.30


def test_rescaled_intervals_unit_exponential_moments() -> None:
    rng = np.random.default_rng(456)
    mu_true, alpha_true, beta_true = 1.0, 0.7, 1.6
    horizon = 1000.0

    events = _simulate_single_hawkes_exp(
        mu=mu_true,
        alpha=alpha_true,
        beta=beta_true,
        horizon=horizon,
        rng=rng,
    )
    tau = rescaled_intervals(events, mu=mu_true, alpha=alpha_true, beta=beta_true)
    assert tau.shape == events.shape
    assert abs(float(np.mean(tau)) - 1.0) < 0.10
    assert abs(float(np.std(tau, ddof=1)) - 1.0) < 0.15


def test_hawkes_beats_poisson_baseline_on_clustered_stream() -> None:
    rng = np.random.default_rng(789)
    mu_true, alpha_true, beta_true = 0.5, 0.9, 1.2
    horizon = 1000.0

    events = _simulate_single_hawkes_exp(
        mu=mu_true,
        alpha=alpha_true,
        beta=beta_true,
        horizon=horizon,
        rng=rng,
    )
    res = fit_hawkes_mle(events, horizon=horizon)
    assert res.success

    # Constant-rate homogeneous Poisson MLE: rate_hat = N / T, alpha = 0
    pois_rate = events.size / horizon
    pois_ll = float(events.size * np.log(pois_rate) - pois_rate * horizon)

    hawkes_ll = hawkes_log_likelihood(
        events,
        horizon=horizon,
        mu=res.mu,
        alpha=res.alpha,
        beta=res.beta,
    )
    assert hawkes_ll > pois_ll

from cyber_tail_risk_engine.hawkes import diagnose_hawkes_fit, event_intensities


def test_event_intensities_and_diagnose_hawkes_fit() -> None:
    rng = np.random.default_rng(2026)
    mu_true, alpha_true, beta_true = 0.6, 0.85, 1.4
    horizon = 1200.0
    events = _simulate_single_hawkes_exp(
        mu=mu_true, alpha=alpha_true, beta=beta_true, horizon=horizon, rng=rng
    )
    assert events.size > 200

    intensities = event_intensities(
        events, mu=mu_true, alpha=alpha_true, beta=beta_true, horizon=horizon
    )
    assert intensities.shape == events.shape
    assert np.all(intensities >= mu_true)
    assert float(np.max(intensities)) > float(np.mean(intensities))

    fit = fit_hawkes_mle(events, horizon=horizon)
    diag = diagnose_hawkes_fit(events, fit)

    assert diag.n_events == events.size
    assert 0.0 <= diag.branching_ratio < 1.0
    assert diag.rescaled_mean == pytest.approx(1.0, rel=0.15)
    assert diag.rescaled_std == pytest.approx(1.0, rel=0.20)
    assert diag.ks_pvalue > 0.01
    # Clustered stream should beat a homogeneous Poisson baseline on AIC
    assert diag.delta_aic < 0.0


def test_diagnose_hawkes_fit_rejects_invalid_params() -> None:
    with pytest.raises(ValueError):
        event_intensities([0.5, 1.0], mu=0.0, alpha=0.5, beta=1.0, horizon=2.0)