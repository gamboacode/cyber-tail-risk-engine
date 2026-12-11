from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np

from cyber_tail_risk_engine.contagion import (
    StressScenario,
    StressScenarioResult,
    compute_asset_risk_scores,
    run_stress_scenarios,
)
from cyber_tail_risk_engine.copula_sim import CopulaSimConfig, run_copula_simulation
from cyber_tail_risk_engine.db import DEFAULT_DB_PATH, get_connection
from cyber_tail_risk_engine.hawkes import (
    HawkesFitResult,
    diagnose_hawkes_fit,
    fit_hawkes_mle,
    simulate_hawkes_counts,
    current_excitation,
)
from cyber_tail_risk_engine.optimizer import trace_efficient_frontier
from cyber_tail_risk_engine.severity import (
    GpdFitResult,
    ParetoFitResult,
    compute_var_es,
    evaluate_gpd_thresholds,
    fit_gpd_mle,
    fit_pareto_mle,
    sample_pareto,
    simulate_compound_losses,
)

DEFAULT_BUDGETS: list[float] = [0.0, 300_000.0, 600_000.0, 900_000.0, 1_250_000.0]


@dataclass(frozen=True)
class PipelineSummary:
    """End-to-end quantitative cyber risk summary."""

    n_incidents: int
    horizon_years: float
    hawkes_mu: float
    hawkes_alpha: float
    hawkes_beta: float
    hawkes_branching_ratio: float
    pareto_alpha: float
    pareto_xi: float
    pareto_scale: float
    gpd_threshold: float
    gpd_sigma: float
    gpd_xi: float
    baseline_mean_loss: float
    baseline_var_95: float
    baseline_es_95: float
    baseline_var_99: float
    baseline_es_99: float
    top_risk_assets: list[dict]
    stress_scenarios: list[dict]
    hawkes_diagnostics: dict[str, Any] | None = None
    gpd_threshold_sweep: list[dict[str, Any]] = field(default_factory=list)
    copula_summary: dict[str, Any] | None = None
    efficient_frontier: list[dict[str, Any]] = field(default_factory=list)
    poisson_baseline_mean_loss: float | None = None
    poisson_baseline_var_99: float | None = None
    poisson_baseline_es_99: float | None = None
    baseline_arrival_model: str = "hawkes"
    arrival_window_years: float | None = None
    annual_arrival_rate: float | None = None


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into JSON-serializable Python types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _load_incident_series(db_path) -> tuple[np.ndarray, float, np.ndarray]:
    """Load sorted event times in years, horizon in years, and positive total losses."""
    with get_connection(db_path) as conn:
        time_rows = conn.execute(
            """
            SELECT julianday(occurred_at)
            FROM incidents
            WHERE occurred_at IS NOT NULL
            ORDER BY occurred_at ASC, incident_id ASC;
            """
        ).fetchall()

        loss_rows = conn.execute(
            """
            SELECT
                direct_loss_usd + business_interruption_usd + regulatory_fine_usd AS total_loss
            FROM incidents
            WHERE (direct_loss_usd + business_interruption_usd + regulatory_fine_usd) > 0;
            """
        ).fetchall()

    if len(time_rows) < 2:
        raise ValueError("need at least 2 incidents with timestamps to fit Hawkes MLE")
    if not loss_rows:
        raise ValueError("need positive total losses to fit severity models")

    jds = np.array([float(r[0]) for r in time_rows], dtype=np.float64)
    t_years = (jds - jds[0]) / 365.25
    horizon_years = max(float(t_years[-1]), 1e-6)
    losses = np.array([float(r[0]) for r in loss_rows], dtype=np.float64)
    return t_years, horizon_years, losses


def run_risk_pipeline(
    db_path=DEFAULT_DB_PATH,
    n_paths: int = 2000,
    seed: int = 42,
    budgets: list[float] | tuple[float, ...] | None = None,
    copula_df: float = 3.5,
    arrival_window_years: float | None = 1.0,
) -> PipelineSummary:
    """Execute Hawkes/EVT fits & diagnostics, topology scoring, copula sim, stress, and frontier."""
    if n_paths < 1:
        raise ValueError("n_paths must be at least 1")
    if copula_df <= 2.0:
        raise ValueError("copula_df must be strictly greater than 2.0")

    resolved_db = DEFAULT_DB_PATH if db_path is None else db_path
    t_years, horizon_years, losses = _load_incident_series(resolved_db)

    # Hawkes is fitted on the full history: clustering is only identifiable over a long span.
    # Constant-rate quantities (Poisson benchmark, stress scenarios, copula tiers) use the recent
    # observed rate, because the incident rate trends over time and the full-history average
    # understates current volume.
    if arrival_window_years is None:
        recent_n, recent_span = int(t_years.size), horizon_years
    else:
        if arrival_window_years <= 0.0:
            raise ValueError("arrival_window_years must be positive or None")
        recent_span = min(float(arrival_window_years), horizon_years)
        recent_n = int(np.sum(t_years >= horizon_years - recent_span))
        if recent_n < 50:
            raise ValueError("arrival_window_years leaves fewer than 50 incidents")

    hawkes_res: HawkesFitResult = fit_hawkes_mle(t_years, horizon=horizon_years)
    hawkes_diag = diagnose_hawkes_fit(t_years, hawkes_res)

    pareto_res: ParetoFitResult = fit_pareto_mle(losses)
    threshold = float(np.quantile(losses, 0.90))
    gpd_res: GpdFitResult = fit_gpd_mle(losses, threshold=threshold)
    gpd_sweep = evaluate_gpd_thresholds(losses, quantiles=(0.75, 0.85, 0.90, 0.95))

    scores = compute_asset_risk_scores(db_path=resolved_db)
    top_scores = sorted(scores, key=lambda s: s.coupled_risk_score, reverse=True)[:10]

    annual_rate = float(recent_n / recent_span)
    rng = np.random.default_rng(seed)

    def pareto_sampler(g, n):
        return sample_pareto(g, n, alpha=pareto_res.alpha, scale=pareto_res.scale)

    # Headline losses use the fitted Hawkes process for next-year incident counts, starting from
    # the excitation state at the end of the data, so clusters of incidents are reflected. The Poisson version is kept as a benchmark.
    hawkes_counts = simulate_hawkes_counts(
        hawkes_res.mu,
        hawkes_res.alpha,
        hawkes_res.beta,
        excess0=current_excitation(t_years, horizon_years, hawkes_res),
        window=1.0,
        n_paths=n_paths,
        rng=rng,
    )
    sim_losses = simulate_compound_losses(hawkes_counts, pareto_sampler, rng)
    poisson_counts = rng.poisson(lam=annual_rate, size=n_paths)
    poisson_losses = simulate_compound_losses(poisson_counts, pareto_sampler, rng)
    p99 = compute_var_es(poisson_losses, confidence=0.99)
    m95 = compute_var_es(sim_losses, confidence=0.95)
    m99 = compute_var_es(sim_losses, confidence=0.99)

    scenarios = [
        StressScenario("baseline", 1.0, 1.0),
        StressScenario("elevated_arrivals", 1.5, 1.0),
        StressScenario("severe_tail", 1.0, 1.4),
        StressScenario("compound_storm", 1.5, 1.4),
    ]
    scenario_results: list[StressScenarioResult] = run_stress_scenarios(
        scores=scores,
        scenarios=scenarios,
        base_annual_rate=annual_rate,
        pareto_alpha=pareto_res.alpha,
        pareto_scale=pareto_res.scale,
        n_paths=n_paths,
        seed=seed,
    )

    corr = np.array(
        [
            [1.00, 0.70, 0.45],
            [0.70, 1.00, 0.55],
            [0.45, 0.55, 1.00],
        ],
        dtype=np.float64,
    )
    copula_cfg = CopulaSimConfig(
        tier_annual_rates=(annual_rate * 0.10, annual_rate * 0.30, annual_rate * 0.60),
        pareto_alpha=float(pareto_res.alpha),
        pareto_scale=float(pareto_res.scale),
        correlation_matrix=corr,
        df=float(copula_df),
        n_paths=n_paths,
        seed=seed,
    )
    copula_res = run_copula_simulation(copula_cfg)
    copula_dict = {
        k: _json_safe(v)
        for k, v in asdict(copula_res).items()
        if not isinstance(v, np.ndarray)
    }

    budget_grid = list(budgets) if budgets is not None else list(DEFAULT_BUDGETS)
    frontier_pairs = trace_efficient_frontier(budget_grid, copula_cfg)
    frontier_rows: list[dict[str, Any]] = []
    for alloc, sim in frontier_pairs:
        row: dict[str, Any] = {
            "budget": float(getattr(alloc, "budget", 0.0)),
            "effort_perimeter": float(getattr(alloc, "effort_perimeter", 0.0)),
            "effort_patching": float(getattr(alloc, "effort_patching", 0.0)),
            "effort_segmentation": float(getattr(alloc, "effort_segmentation", 0.0)),
            "es_99": float(getattr(sim, "es_99", 0.0)),
            "var_999": float(getattr(sim, "var_999", 0.0)),
        }
        frontier_rows.append(row)

    return PipelineSummary(
        n_incidents=int(t_years.size),
        horizon_years=horizon_years,
        hawkes_mu=float(hawkes_res.mu),
        hawkes_alpha=float(hawkes_res.alpha),
        hawkes_beta=float(hawkes_res.beta),
        hawkes_branching_ratio=float(hawkes_res.branching_ratio),
        pareto_alpha=float(pareto_res.alpha),
        pareto_xi=float(pareto_res.xi),
        pareto_scale=float(pareto_res.scale),
        gpd_threshold=threshold,
        gpd_sigma=float(gpd_res.sigma),
        gpd_xi=float(gpd_res.xi),
        baseline_mean_loss=float(np.mean(sim_losses)),
        baseline_var_95=float(m95.var),
        baseline_es_95=float(m95.es),
        baseline_var_99=float(m99.var),
        baseline_es_99=float(m99.es),
        top_risk_assets=[asdict(s) for s in top_scores],
        stress_scenarios=[asdict(r) for r in scenario_results],
        hawkes_diagnostics=_json_safe(asdict(hawkes_diag)),
        gpd_threshold_sweep=[_json_safe(asdict(p)) for p in gpd_sweep],
        copula_summary=copula_dict,
        efficient_frontier=frontier_rows,
        poisson_baseline_mean_loss=float(np.mean(poisson_losses)),
        poisson_baseline_var_99=float(p99.var),
        poisson_baseline_es_99=float(p99.es),
        arrival_window_years=arrival_window_years,
        annual_arrival_rate=annual_rate,
    )


def export_summary_json(summary: PipelineSummary, output_path: str | Path) -> Path:
    """Write pipeline summary to a formatted JSON report."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_json_safe(asdict(summary)), indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end cyber tail risk pipeline.")
    parser.add_argument("--db-path", default=None, help="Path to SQLite database")
    parser.add_argument("--n-paths", type=int, default=2000, help="Monte Carlo horizon paths")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--copula-df",
        type=float,
        default=3.5,
        help="Student-t copula degrees of freedom (> 2.0)",
    )
    parser.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        default=DEFAULT_BUDGETS,
        help="Candidate security budget levels for efficient frontier",
    )
    parser.add_argument(
        "--arrival-window-years",
        type=float,
        default=1.0,
        help="Recent years of incidents used to fit arrivals (0 = full history)",
    )
    parser.add_argument(
        "--out-json",
        default="reports/risk_summary.json",
        help="Destination path for JSON summary export",
    )
    args = parser.parse_args()

    summary = run_risk_pipeline(
        db_path=args.db_path,
        n_paths=args.n_paths,
        seed=args.seed,
        budgets=args.budgets,
        copula_df=args.copula_df,
        arrival_window_years=args.arrival_window_years or None,
    )
    out_file = export_summary_json(summary, args.out_json)
    print(f"Exported risk summary to {out_file}")
    print(
        f"Baseline Annual Loss -> Mean: ${summary.baseline_mean_loss:,.0f} | "
        f"VaR99: ${summary.baseline_var_99:,.0f} | ES99: ${summary.baseline_es_99:,.0f}"
    )
    if summary.efficient_frontier:
        best = summary.efficient_frontier[-1]
        print(
            f"Top Frontier Budget (${best['budget']:,.0f}) -> "
            f"ES99: ${best['es_99']:,.0f} | VaR99.9: ${best['var_999']:,.0f}"
        )


if __name__ == "__main__":
    main()