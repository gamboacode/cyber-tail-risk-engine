from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class HawkesFitResult:
    mu: float
    alpha: float
    beta: float
    horizon: float
    n_events: int
    log_likelihood: float
    success: bool
    message: str

    @property
    def branching_ratio(self) -> float:
        return self.alpha / self.beta


def _prepare_events(
    event_times: Sequence[float] | np.ndarray,
    horizon: float | None = None,
) -> tuple[np.ndarray, float]:
    times = np.asarray(event_times, dtype=np.float64).ravel()
    if times.size == 0:
        raise ValueError("event_times must contain at least one timestamp.")
    if not np.all(np.isfinite(times)):
        raise ValueError("event_times must contain only finite numbers.")

    if np.any(np.diff(times) < 0):
        times = np.sort(times)

    if horizon is None:
        end_time = float(times[-1])
    else:
        end_time = float(horizon)
        if not np.isfinite(end_time) or end_time < float(times[-1]):
            raise ValueError("horizon must be finite and greater than or equal to max(event_times).")

    return times, end_time


def hawkes_compensator(
    event_times: Sequence[float] | np.ndarray,
    mu: float,
    alpha: float,
    beta: float,
    horizon: float | None = None,
) -> float:
    """Closed-form compensator Lambda(T) = integral_0^T lambda(t) dt."""
    if mu <= 0.0 or alpha < 0.0 or beta <= 0.0:
        raise ValueError("Require mu > 0, alpha >= 0, and beta > 0.")

    times, end_time = _prepare_events(event_times, horizon=horizon)
    decay_terms = 1.0 - np.exp(-beta * (end_time - times))
    return float(mu * end_time + (alpha / beta) * np.sum(decay_terms))


def hawkes_log_likelihood(
    event_times: Sequence[float] | np.ndarray,
    mu: float,
    alpha: float,
    beta: float,
    horizon: float | None = None,
) -> float:
    """Exact O(N) log-likelihood for a univariate exponential Hawkes process."""
    if mu <= 0.0 or alpha < 0.0 or beta <= 0.0:
        return -np.inf

    times, end_time = _prepare_events(event_times, horizon=horizon)
    n = times.size

    # Recursive filter R_i = sum_{j < i} exp(-beta * (t_i - t_j))
    r_state = np.empty(n, dtype=np.float64)
    r_state[0] = 0.0
    if n > 1:
        deltas = np.diff(times)
        exp_factors = np.exp(-beta * deltas)
        prev_r = 0.0
        for i in range(1, n):
            prev_r = exp_factors[i - 1] * (1.0 + prev_r)
            r_state[i] = prev_r

    intensities = mu + alpha * r_state
    if np.any(intensities <= 0.0) or not np.all(np.isfinite(intensities)):
        return -np.inf

    log_sum = float(np.sum(np.log(intensities)))
    horizon_decay = 1.0 - np.exp(-beta * (end_time - times))
    compensator = float(mu * end_time + (alpha / beta) * np.sum(horizon_decay))
    ll = log_sum - compensator
    return float(ll) if np.isfinite(ll) else -np.inf


def fit_hawkes_mle(
    event_times: Sequence[float] | np.ndarray,
    horizon: float | None = None,
    initial_params: tuple[float, float, float] | None = None,
    max_branching_ratio: float = 0.99,
) -> HawkesFitResult:
    """Fit (mu, alpha, beta) via Maximum Likelihood Estimation."""
    if not (0.0 < max_branching_ratio < 1.0):
        raise ValueError("max_branching_ratio must be strictly between 0 and 1.")

    times, end_time = _prepare_events(event_times, horizon=horizon)
    n = times.size

    if initial_params is None:
        mean_rate = max(n / max(end_time, 1e-6), 1e-3)
        x0 = np.array([0.5 * mean_rate, 0.3 * mean_rate, 1.0], dtype=np.float64)
    else:
        x0 = np.asarray(initial_params, dtype=np.float64)

    upper_rate = max(100.0 * (n / max(end_time, 1e-3)), 50.0)
    bounds = [
        (1e-8, upper_rate),  # mu > 0
        (0.0, upper_rate),   # alpha >= 0
        (1e-4, 500.0),       # beta > 0
    ]
    # Optimise over (log mu, branching ratio n = alpha/beta, log beta). The stationarity
    # constraint n <= max_branching_ratio becomes a plain bound (no penalty cliff, which made
    # L-BFGS-B terminate abnormally), and the parameters are on comparable scales.
    x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
    z0 = np.array(
        [np.log(x0[0]), min(x0[1] / x0[2], max_branching_ratio), np.log(x0[2])], dtype=np.float64
    )
    z_bounds = [
        (np.log(bounds[0][0]), np.log(bounds[0][1])),
        (0.0, max_branching_ratio),
        (np.log(bounds[2][0]), np.log(bounds[2][1])),
    ]

    def to_params(z: np.ndarray) -> tuple[float, float, float]:
        beta_val = float(np.exp(z[2]))
        return float(np.exp(z[0])), float(z[1]) * beta_val, beta_val

    def neg_log_likelihood(z: np.ndarray) -> float:
        mu_val, alpha_val, beta_val = to_params(z)
        ll = hawkes_log_likelihood(times, mu_val, alpha_val, beta_val, horizon=end_time)
        if not np.isfinite(ll):
            return 1e12
        return -ll

    opt = minimize(neg_log_likelihood, x0=z0, method="L-BFGS-B", bounds=z_bounds)
    opt.x = np.array(to_params(opt.x))

    mu_hat, alpha_hat, beta_hat = float(opt.x[0]), float(opt.x[1]), float(opt.x[2])
    ll_hat = hawkes_log_likelihood(times, mu_hat, alpha_hat, beta_hat, horizon=end_time)

    return HawkesFitResult(
        mu=mu_hat,
        alpha=alpha_hat,
        beta=beta_hat,
        horizon=end_time,
        n_events=n,
        log_likelihood=ll_hat,
        success=bool(opt.success),
        message=str(opt.message),
    )

def rescaled_intervals(
    events: np.ndarray | list[float],
    mu: float,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Compute time-rescaled intervals tau_i = Lambda(t_i) - Lambda(t_{i-1}).

    Under a well-specified Hawkes model, rescaled intervals follow an
    independent unit-rate exponential distribution Exp(1).
    """
    t = np.asarray(events, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError("events must be a 1-D array")
    if t.size == 0:
        return np.empty(0, dtype=np.float64)
    if np.any(np.diff(t) < 0):
        raise ValueError("events must be sorted in non-decreasing order")
    if mu <= 0.0 or alpha < 0.0 or beta <= 0.0:
        raise ValueError("mu and beta must be positive, and alpha must be non-negative")

    compensator = np.empty(t.size, dtype=np.float64)
    r_prev = 0.0
    t_prev = 0.0

    for idx, t_curr in enumerate(t):
        t_val = float(t_curr)
        dt = t_val - t_prev
        decay = float(np.exp(-beta * dt))
        # Excitation sum strictly before t_curr: sum_{k < idx} exp(-beta * (t_curr - t_k))
        r_before = decay * r_prev
        lambda_curr = mu * t_val + (alpha / beta) * (idx - r_before)
        compensator[idx] = lambda_curr
        # Include event at t_curr: sum_{k <= idx} exp(-beta * (t_curr - t_k))
        r_prev = r_before + 1.0
        t_prev = t_val

    tau = np.diff(compensator, prepend=0.0)
    return np.maximum(tau, 0.0)

from scipy.stats import kstest


@dataclass(frozen=True)
class HawkesDiagnostics:
    """Goodness-of-fit and model-comparison diagnostics for a fitted Hawkes process."""

    mu: float
    alpha: float
    beta: float
    horizon: float
    n_events: int
    branching_ratio: float
    log_likelihood: float
    poisson_log_likelihood: float
    hawkes_aic: float
    poisson_aic: float
    delta_aic: float
    rescaled_mean: float
    rescaled_std: float
    rescaled_median: float
    ks_statistic: float
    ks_pvalue: float
    mean_event_intensity: float
    max_event_intensity: float


def event_intensities(
    event_times: Sequence[float] | np.ndarray,
    mu: float,
    alpha: float,
    beta: float,
    horizon: float | None = None,
) -> np.ndarray:
    """Compute conditional intensity lambda(t_i^-) just prior to each event timestamp."""
    if mu <= 0.0 or alpha < 0.0 or beta <= 0.0:
        raise ValueError("Require mu > 0, alpha >= 0, and beta > 0.")

    times, _ = _prepare_events(event_times, horizon=horizon)
    n = times.size

    r_prior = np.empty(n, dtype=np.float64)
    r_prior[0] = 0.0
    if n > 1:
        deltas = np.diff(times)
        exp_factors = np.exp(-beta * deltas)
        prev_r = 0.0
        for i in range(1, n):
            prev_r = exp_factors[i - 1] * (1.0 + prev_r)
            r_prior[i] = prev_r

    return mu + alpha * r_prior


def diagnose_hawkes_fit(
    event_times: Sequence[float] | np.ndarray,
    fit: HawkesFitResult,
) -> HawkesDiagnostics:
    """Compute time-rescaling, KS, intensity, and Poisson-AIC diagnostics for a Hawkes fit."""
    times, end_time = _prepare_events(event_times, horizon=fit.horizon)
    n = times.size

    tau = rescaled_intervals(times, mu=fit.mu, alpha=fit.alpha, beta=fit.beta)
    ks_stat, ks_p = kstest(tau, "expon")

    pois_rate = n / end_time
    pois_ll = float(n * np.log(pois_rate) - pois_rate * end_time)
    hawkes_aic = float(2.0 * 3.0 - 2.0 * fit.log_likelihood)
    pois_aic = float(2.0 * 1.0 - 2.0 * pois_ll)

    lam_events = event_intensities(times, mu=fit.mu, alpha=fit.alpha, beta=fit.beta, horizon=end_time)

    return HawkesDiagnostics(
        mu=float(fit.mu),
        alpha=float(fit.alpha),
        beta=float(fit.beta),
        horizon=float(end_time),
        n_events=int(n),
        branching_ratio=float(fit.branching_ratio),
        log_likelihood=float(fit.log_likelihood),
        poisson_log_likelihood=pois_ll,
        hawkes_aic=hawkes_aic,
        poisson_aic=pois_aic,
        delta_aic=float(hawkes_aic - pois_aic),
        rescaled_mean=float(np.mean(tau)),
        rescaled_std=float(np.std(tau, ddof=1)) if tau.size > 1 else 0.0,
        rescaled_median=float(np.median(tau)),
        ks_statistic=float(ks_stat),
        ks_pvalue=float(ks_p),
        mean_event_intensity=float(np.mean(lam_events)),
        max_event_intensity=float(np.max(lam_events)),
    )


def simulate_hawkes_counts(
    mu: float,
    alpha: float,
    beta: float,
    excess0: float,
    window: float,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Event counts in (0, window] for an exponential Hawkes process, by Ogata thinning.

    ``excess0`` is the self-excitation carried in from the past at time 0:
    sum_i alpha * exp(-beta * (t0 - t_i)) over earlier events.
    """
    counts = np.zeros(n_paths, dtype=np.int64)
    for k in range(n_paths):
        t = 0.0
        excess = excess0
        n = 0
        while True:
            lam_bar = mu + excess  # intensity only decays between events, so this bounds it
            t_next = t - np.log(rng.random()) / lam_bar
            if t_next >= window:
                break
            excess *= np.exp(-beta * (t_next - t))
            t = t_next
            if rng.random() * lam_bar <= mu + excess:
                n += 1
                excess += alpha
        counts[k] = n
    return counts


def current_excitation(
    event_times: Sequence[float] | np.ndarray, at_time: float, fit: HawkesFitResult
) -> float:
    """Self-excitation carried into ``at_time``: sum_i alpha * exp(-beta * (at_time - t_i))."""
    t = np.asarray(event_times, dtype=np.float64)
    t = t[t <= at_time]
    t = t[t > at_time - 40.0 / fit.beta]  # older events contribute less than e^-40
    return float(fit.alpha * np.sum(np.exp(-fit.beta * (at_time - t))))
