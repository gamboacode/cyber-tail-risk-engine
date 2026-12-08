from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class ParetoFitResult:
    """MLE result for Pareto severity on x >= scale."""

    alpha: float
    xi: float
    scale: float
    n_obs: int
    log_likelihood: float


@dataclass(frozen=True)
class GpdFitResult:
    """MLE result for Generalized Pareto exceedances y = x - threshold > 0."""

    sigma: float
    xi: float
    threshold: float
    n_exceedances: int
    log_likelihood: float
    success: bool


@dataclass(frozen=True)
class TailRiskMetrics:
    """Value-at-Risk and Expected Shortfall for simulated compound losses."""

    confidence: float
    var: float
    es: float


def fit_pareto_mle(
    losses: np.ndarray | list[float],
    scale: float | None = None,
) -> ParetoFitResult:
    """Fit Pareto(scale, alpha) with survival S(x) = (scale / x)^alpha for x >= scale."""
    arr = np.asarray(losses, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("losses must be a non-empty 1-D array")
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("losses must be finite and strictly positive")

    x_min = float(np.min(arr)) if scale is None else float(scale)
    if x_min <= 0.0:
        raise ValueError("scale must be strictly positive")

    tail = arr[arr >= x_min]
    if tail.size == 0:
        raise ValueError("no observations meet or exceed scale")

    log_ratios = np.log(tail / x_min)
    denom = float(np.sum(log_ratios))
    if denom <= 0.0:
        raise ValueError("insufficient dispersion above scale to estimate Pareto shape")

    alpha_hat = float(tail.size / denom)
    xi_hat = float(1.0 / alpha_hat)
    ll = float(
        tail.size * np.log(alpha_hat / x_min)
        - (alpha_hat + 1.0) * float(np.sum(np.log(tail / x_min)))
    )
    return ParetoFitResult(
        alpha=alpha_hat,
        xi=xi_hat,
        scale=x_min,
        n_obs=int(tail.size),
        log_likelihood=ll,
    )


def fit_gpd_mle(
    losses: np.ndarray | list[float],
    threshold: float,
) -> GpdFitResult:
    """Fit GPD(sigma, xi) via MLE on exceedances y = x - threshold > 0."""
    arr = np.asarray(losses, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("losses must be a non-empty 1-D array")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    exceedances = arr[arr > threshold] - float(threshold)
    n_exc = int(exceedances.size)
    if n_exc < 5:
        raise ValueError("need at least 5 exceedances above threshold for GPD MLE")

    mean_exc = max(float(np.mean(exceedances)), 1e-6)

    def neg_ll(params: np.ndarray) -> float:
        s_rel = float(params[0])
        xi = float(params[1])
        sigma = s_rel * mean_exc
        if sigma <= 1e-9 or not (-0.49 <= xi <= 2.0):
            return 1e18

        if abs(xi) < 1e-7:
            return float(n_exc * np.log(sigma) + np.sum(exceedances) / sigma)

        z = 1.0 + xi * exceedances / sigma
        if np.any(z <= 1e-12):
            return 1e18

        return float(
            n_exc * np.log(sigma) + (1.0 + 1.0 / xi) * np.sum(np.log(z))
        )

    best_start = np.array([1.0, 0.25], dtype=np.float64)
    best_val = neg_ll(best_start)
    for xi_init in (-0.2, 0.0, 0.25, 0.5, 0.8):
        cand = np.array([1.0, xi_init], dtype=np.float64)
        val = neg_ll(cand)
        if val < best_val:
            best_val = val
            best_start = cand

    res = minimize(
        neg_ll,
        x0=best_start,
        method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6},
    )
    sigma_hat = float(res.x[0]) * mean_exc
    xi_hat = float(res.x[1])
    return GpdFitResult(
        sigma=sigma_hat,
        xi=xi_hat,
        threshold=float(threshold),
        n_exceedances=n_exc,
        log_likelihood=float(-res.fun),
        success=bool(res.success),
    )


def sample_pareto(
    rng: np.random.Generator,
    n: int,
    alpha: float,
    scale: float,
) -> np.ndarray:
    """Draw n samples from Pareto(scale, alpha): scale * (1 + Pareto(alpha))."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if alpha <= 0.0 or scale <= 0.0:
        raise ValueError("alpha and scale must be strictly positive")
    return scale * (1.0 + rng.pareto(a=alpha, size=n))


def simulate_compound_losses(
    event_counts_per_path: np.ndarray | list[int],
    severity_sampler: callable,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate total compound loss per path given event counts N_k and severity_sampler(rng, n_k)."""
    counts = np.asarray(event_counts_per_path, dtype=np.int64)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("event_counts_per_path must be a non-empty 1-D array")
    if np.any(counts < 0):
        raise ValueError("event counts must be non-negative")

    total_events = int(np.sum(counts))
    if total_events == 0:
        return np.zeros(counts.size, dtype=np.float64)

    all_draws = np.asarray(severity_sampler(rng, total_events), dtype=np.float64)
    if all_draws.shape != (total_events,):
        raise ValueError("severity_sampler must return a 1-D array of length sum(counts)")

    # Group draws by path using cumulative counts
    boundaries = np.cumsum(counts[:-1])
    grouped = np.split(all_draws, boundaries)
    return np.array([float(np.sum(g)) for g in grouped], dtype=np.float64)


def compute_var_es(
    losses: np.ndarray | list[float],
    confidence: float = 0.99,
) -> TailRiskMetrics:
    """Compute empirical Value-at-Risk and Expected Shortfall at confidence level q."""
    arr = np.asarray(losses, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("losses must be a non-empty 1-D array")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly between 0 and 1")

    var = float(np.quantile(arr, confidence, method="linear"))
    tail_losses = arr[arr >= var]
    es = float(np.mean(tail_losses)) if tail_losses.size > 0 else var
    return TailRiskMetrics(confidence=float(confidence), var=var, es=es)

@dataclass(frozen=True)
class GpdThresholdPoint:
    """EVT diagnostic summary at a candidate high quantile threshold u."""

    quantile: float
    threshold: float
    n_exceedances: int
    empirical_mean_excess: float
    sigma: float
    xi: float
    model_mean_excess: float | None
    log_likelihood: float
    success: bool


def evaluate_gpd_thresholds(
    losses: np.ndarray | list[float],
    quantiles: tuple[float, ...] = (0.75, 0.85, 0.90, 0.95),
) -> list[GpdThresholdPoint]:
    """Fit GPD across candidate loss quantiles to inspect threshold stability and mean excess."""
    arr = np.asarray(losses, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("losses must be a non-empty 1-D array")
    if not quantiles or any(not (0.0 < q < 1.0) for q in quantiles):
        raise ValueError("all quantiles must lie strictly between 0 and 1")

    results: list[GpdThresholdPoint] = []
    for q in quantiles:
        u = float(np.quantile(arr, q, method="linear"))
        exc = arr[arr > u] - u
        if exc.size < 5:
            continue

        fit = fit_gpd_mle(arr, threshold=u)
        emp_me = float(np.mean(exc))
        model_me = (
            float(fit.sigma / (1.0 - fit.xi))
            if (fit.xi < 0.99 and fit.sigma > 0.0)
            else None
        )
        results.append(
            GpdThresholdPoint(
                quantile=float(q),
                threshold=u,
                n_exceedances=int(exc.size),
                empirical_mean_excess=emp_me,
                sigma=float(fit.sigma),
                xi=float(fit.xi),
                model_mean_excess=model_me,
                log_likelihood=float(fit.log_likelihood),
                success=bool(fit.success),
            )
        )

    if not results:
        raise ValueError("insufficient exceedances across requested quantiles for GPD diagnostics")

    return results