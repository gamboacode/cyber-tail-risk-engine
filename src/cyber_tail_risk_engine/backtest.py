"""Walk-forward backtest of short-horizon aggregate loss forecasts.

At each forecast origin t0 the model is fitted on incidents strictly before t0 only, then
used to simulate the aggregate loss over the next window (t0, t0 + window]. The realised
loss is compared with the forecast distribution. Two arrival models are compared:

* ``hawkes``: self-exciting arrivals, simulated forward from the fitted intensity state at t0.
* ``poisson``: constant rate estimated on all earlier incidents (expanding window).
* ``poisson_rolling``: constant rate estimated on the most recent ``poisson_window_years``.

Severity is Pareto MLE on the training losses in both cases, so any difference between the
two forecasts comes from the arrival model alone.

Tests applied per model and confidence level q:

* Kupiec proportion-of-failures (unconditional coverage).
* Christoffersen independence and conditional coverage (exceedance clustering).
* Probability integral transform (PIT) uniformity (Kolmogorov-Smirnov).
* Expected-shortfall ratio: realised mean loss on exceedances over the predicted ES.
* Mean pinball (quantile) loss, for a direct model comparison.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import chi2, kstest

from .db import get_connection
from .hawkes import fit_hawkes_mle, simulate_hawkes_counts
from .severity import fit_pareto_mle, sample_pareto


@dataclass(frozen=True)
class BacktestConfig:
    window_years: float = 1.0 / 52.0
    min_train_years: float = 2.0
    refit_every: int = 4
    n_paths: int = 2000
    confidences: tuple[float, ...] = (0.95, 0.99)
    seed: int = 42
    # Window (years) for the rolling Poisson benchmark. Hawkes always uses all earlier
    # incidents: its clustering parameters cannot be identified from a short window.
    poisson_window_years: float = 1.0


@dataclass(frozen=True)
class CoverageTests:
    confidence: float
    n_windows: int
    n_exceedances: int
    expected_exceedances: float
    exceedance_rate: float
    kupiec_lr: float
    kupiec_pvalue: float
    independence_lr: float
    independence_pvalue: float
    conditional_coverage_lr: float
    conditional_coverage_pvalue: float
    es_ratio: float | None
    mean_pinball_loss: float


@dataclass(frozen=True)
class ModelBacktest:
    name: str
    pit_ks_statistic: float
    pit_ks_pvalue: float
    coverage: list[CoverageTests]


@dataclass(frozen=True)
class BacktestResult:
    config: BacktestConfig
    n_windows: int
    first_forecast_year: float
    horizon_years: float
    mean_events_per_window: float
    models: list[ModelBacktest]
    realised_losses: np.ndarray
    var_paths: dict[str, dict[float, np.ndarray]]
    pits: dict[str, np.ndarray]

    def to_dict(self) -> dict:
        return {
            "config": asdict(self.config),
            "n_windows": self.n_windows,
            "first_forecast_year": self.first_forecast_year,
            "horizon_years": self.horizon_years,
            "mean_events_per_window": self.mean_events_per_window,
            "models": [asdict(m) for m in self.models],
        }


def load_incident_pairs(db_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return event times (years from first incident) and total losses, paired and time-sorted."""
    with get_connection(Path(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT julianday(occurred_at),
                   direct_loss_usd + business_interruption_usd + regulatory_fine_usd
            FROM incidents
            WHERE occurred_at IS NOT NULL
              AND (direct_loss_usd + business_interruption_usd + regulatory_fine_usd) > 0
            ORDER BY occurred_at ASC, incident_id ASC;
            """
        ).fetchall()
    if len(rows) < 50:
        raise ValueError("need at least 50 incidents to backtest")
    jd = np.array([r[0] for r in rows], dtype=np.float64)
    losses = np.array([r[1] for r in rows], dtype=np.float64)
    return (jd - jd[0]) / 365.25, losses


def _compound(counts: np.ndarray, pareto_alpha: float, pareto_scale: float, rng) -> np.ndarray:
    total = int(counts.sum())
    draws = sample_pareto(rng, total, pareto_alpha, pareto_scale)
    ends = np.cumsum(counts)
    csum = np.concatenate(([0.0], np.cumsum(draws)))
    return csum[ends] - csum[ends - counts]


def kupiec_pof(n: int, x: int, p: float) -> tuple[float, float]:
    """Kupiec proportion-of-failures LR test; p is the expected exceedance probability."""
    if n <= 0:
        raise ValueError("n must be positive")

    def ll(prob: float) -> float:
        out = 0.0
        if n - x > 0:
            out += (n - x) * np.log(1.0 - prob)
        if x > 0:
            out += x * np.log(prob)
        return out

    phat = x / n
    lr = -2.0 * (ll(p) - ll(min(max(phat, 1e-12), 1.0 - 1e-12)))
    lr = max(float(lr), 0.0)
    return lr, float(chi2.sf(lr, df=1))


def christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen LR test that exceedances do not cluster (first-order Markov)."""
    h = np.asarray(hits, dtype=int)
    prev, cur = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))

    def xlogy(c: int, p: float) -> float:
        return c * np.log(p) if c > 0 else 0.0

    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    ll_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi) if 0 < pi < 1 else 0.0
    ll_alt = (
        xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    )
    lr = max(float(-2.0 * (ll_null - ll_alt)), 0.0)
    return lr, float(chi2.sf(lr, df=1))


def _coverage(
    q: float, realised: np.ndarray, var: np.ndarray, es: np.ndarray
) -> CoverageTests:
    n = realised.size
    hits = realised > var
    x = int(hits.sum())
    p = 1.0 - q
    kup_lr, kup_p = kupiec_pof(n, x, p)
    ind_lr, ind_p = christoffersen_independence(hits)
    cc_lr = kup_lr + ind_lr
    pin = np.where(realised >= var, q * (realised - var), (1.0 - q) * (var - realised))
    es_ratio = float(realised[hits].mean() / es[hits].mean()) if x > 0 else None
    return CoverageTests(
        confidence=q,
        n_windows=int(n),
        n_exceedances=x,
        expected_exceedances=float(n * p),
        exceedance_rate=float(x / n),
        kupiec_lr=kup_lr,
        kupiec_pvalue=kup_p,
        independence_lr=ind_lr,
        independence_pvalue=ind_p,
        conditional_coverage_lr=float(cc_lr),
        conditional_coverage_pvalue=float(chi2.sf(cc_lr, df=2)),
        es_ratio=es_ratio,
        mean_pinball_loss=float(pin.mean()),
    )


def run_backtest(
    times: np.ndarray, losses: np.ndarray, config: BacktestConfig = BacktestConfig()
) -> BacktestResult:
    """Walk-forward backtest over non-overlapping windows. Fits use data before t0 only."""
    times = np.asarray(times, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    if times.shape != losses.shape or times.ndim != 1:
        raise ValueError("times and losses must be 1-D arrays of equal length")
    if np.any(np.diff(times) < 0):
        raise ValueError("times must be sorted")

    rng = np.random.default_rng(config.seed)
    horizon = float(times[-1])
    w = config.window_years
    origins = np.arange(config.min_train_years, horizon - w, w)
    if origins.size < 20:
        raise ValueError("fewer than 20 forecast windows; shorten the window or training span")

    names = ("hawkes", "poisson", "poisson_rolling")
    qs = config.confidences
    realised = np.zeros(origins.size)
    n_events_window = np.zeros(origins.size)
    var = {m: {q: np.zeros(origins.size) for q in qs} for m in names}
    es = {m: {q: np.zeros(origins.size) for q in qs} for m in names}
    pit = {m: np.zeros(origins.size) for m in names}

    hawkes_fit = None
    for k, t0 in enumerate(origins):
        train = times < t0  # strictly before the origin: no look-ahead
        in_win = (times >= t0) & (times < t0 + w)
        realised[k] = float(losses[in_win].sum())
        n_events_window[k] = float(in_win.sum())

        t_tr, l_tr = times[train], losses[train]
        par = fit_pareto_mle(l_tr)
        if k % config.refit_every == 0 or hawkes_fit is None:
            hawkes_fit = fit_hawkes_mle(t_tr, horizon=float(t0))
        h = hawkes_fit
        excess0 = float(h.alpha * np.sum(np.exp(-h.beta * (t0 - t_tr[t_tr > t0 - 40.0 / h.beta]))))
        recent_span = min(config.poisson_window_years, float(t0))
        recent_n = int(np.sum(t_tr >= t0 - recent_span))

        counts = {
            "hawkes": simulate_hawkes_counts(
                h.mu, h.alpha, h.beta, excess0, w, config.n_paths, rng
            ),
            "poisson": rng.poisson(lam=t_tr.size / float(t0) * w, size=config.n_paths),
            "poisson_rolling": rng.poisson(lam=recent_n / recent_span * w, size=config.n_paths),
        }
        for m in names:
            sim = _compound(counts[m], par.alpha, par.scale, rng)
            pit[m][k] = float(np.mean(sim <= realised[k]))
            for q in qs:
                v = float(np.quantile(sim, q))
                var[m][q][k] = v
                tail = sim[sim >= v]
                es[m][q][k] = float(tail.mean()) if tail.size else v

    models = []
    for m in names:
        ks = kstest(pit[m], "uniform")
        models.append(
            ModelBacktest(
                name=m,
                pit_ks_statistic=float(ks.statistic),
                pit_ks_pvalue=float(ks.pvalue),
                coverage=[_coverage(q, realised, var[m][q], es[m][q]) for q in qs],
            )
        )
    return BacktestResult(
        config=config,
        n_windows=int(origins.size),
        first_forecast_year=float(origins[0]),
        horizon_years=horizon,
        mean_events_per_window=float(n_events_window.mean()),
        models=models,
        realised_losses=realised,
        var_paths=var,
        pits=pit,
    )


def run_backtest_from_db(db_path: str | Path, config: BacktestConfig = BacktestConfig()):
    times, losses = load_incident_pairs(db_path)
    return run_backtest(times, losses, config)
