from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

from cyber_tail_risk_engine.contagion import (
    StressScenario,
    StressScenarioResult,
    compute_asset_risk_scores,
    run_stress_scenarios,
)
from cyber_tail_risk_engine.db import DEFAULT_DB_PATH, get_connection
from cyber_tail_risk_engine.hawkes import HawkesFitResult, fit_hawkes_mle
from cyber_tail_risk_engine.severity import (
    GpdFitResult,
    ParetoFitResult,
    compute_var_es,
    fit_gpd_mle,
    fit_pareto_mle,
    sample_pareto,
    simulate_compound_losses,
)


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
) -> PipelineSummary:
    """Execute Hawkes fit, severity fit, topology scoring, baseline VaR/ES, and stress runs."""
    resolved_db = DEFAULT_DB_PATH if db_path is None else db_path
    t_years, horizon_years, losses = _load_incident_series(resolved_db)

    hawkes_res: HawkesFitResult = fit_hawkes_mle(t_years, horizon=horizon_years)
    pareto_res: ParetoFitResult = fit_pareto_mle(losses)
    threshold = float(np.quantile(losses, 0.90))
    gpd_res: GpdFitResult = fit_gpd_mle(losses, threshold=threshold)

    scores = compute_asset_risk_scores(db_path=resolved_db)
    top_scores = sorted(scores, key=lambda s: s.coupled_risk_score, reverse=True)[:10]

    # Annualized rate from observed window for baseline compound loss simulation
    annual_rate = float(t_years.size / horizon_years)
    rng = np.random.default_rng(seed)
    counts = rng.poisson(lam=annual_rate, size=n_paths)
    sim_losses = simulate_compound_losses(
        counts,
        severity_sampler=lambda g, n: sample_pareto(
            g, n, alpha=pareto_res.alpha, scale=pareto_res.scale
        ),
        rng=rng,
    )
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
    )


def export_summary_json(summary: PipelineSummary, output_path: str | Path) -> Path:
    """Write pipeline summary to a formatted JSON report."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end cyber tail risk pipeline.")
    parser.add_argument("--db-path", default=None, help="Path to SQLite database")
    parser.add_argument("--n-paths", type=int, default=2000, help="Monte Carlo horizon paths")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--out-json",
        default="reports/risk_summary.json",
        help="Destination path for JSON summary export",
    )
    args = parser.parse_args()

    summary = run_risk_pipeline(db_path=args.db_path, n_paths=args.n_paths, seed=args.seed)
    out_file = export_summary_json(summary, args.out_json)
    print(f"Exported risk summary to {out_file}")
    print(
        f"Baseline Annual Loss -> Mean: ${summary.baseline_mean_loss:,.0f} | "
        f"VaR99: ${summary.baseline_var_99:,.0f} | ES99: ${summary.baseline_es_99:,.0f}"
    )


if __name__ == "__main__":
    main()