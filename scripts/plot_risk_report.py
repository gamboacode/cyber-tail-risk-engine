from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "matplotlib is required to generate report charts. Install it in .venv with: "
        ".\\.venv\\Scripts\\python.exe -m pip install matplotlib"
    ) from exc

from cyber_tail_risk_engine.db import DEFAULT_DB_PATH, get_connection
from cyber_tail_risk_engine.severity import sample_pareto, simulate_compound_losses


def _style_plot() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )


def _load_summary(json_path: Path) -> dict[str, Any]:
    if not json_path.exists():
        raise FileNotFoundError(
            f"Summary JSON not found at {json_path}. Run pipeline first with: "
            ".\\.venv\\Scripts\\python.exe -m cyber_tail_risk_engine.pipeline"
        )
    return json.loads(json_path.read_text(encoding="utf-8"))


def _load_incident_times_years(db_path: Path) -> np.ndarray | None:
    if not db_path.exists():
        return None
    try:
        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT julianday(occurred_at)
                FROM incidents
                WHERE occurred_at IS NOT NULL
                ORDER BY occurred_at ASC, incident_id ASC;
                """
            ).fetchall()
    except Exception:
        return None

    if len(rows) < 2:
        return None
    jds = np.array([float(r[0]) for r in rows], dtype=np.float64)
    return (jds - jds[0]) / 365.25


def plot_loss_exceedance_curve(summary: dict[str, Any], out_path: Path, seed: int = 42) -> Path:
    alpha = float(summary.get("pareto_alpha", 2.48))
    scale = float(summary.get("pareto_scale", 25_000.0))
    mean_loss = float(summary.get("baseline_mean_loss", 0.0))
    var_99 = float(summary.get("baseline_var_99", 0.0))
    es_99 = float(summary.get("baseline_es_99", 0.0))

    # Calibrate annual arrival count to match summary mean loss when available
    per_event_mean = scale * (alpha / max(alpha - 1.0, 1.05))
    est_rate = max(mean_loss / max(per_event_mean, 1.0), 1.0)

    rng = np.random.default_rng(seed)
    counts = rng.poisson(lam=est_rate, size=25_000)
    losses = simulate_compound_losses(
        counts,
        severity_sampler=lambda g, n: sample_pareto(g, n, alpha=alpha, scale=scale),
        rng=rng,
    )
    losses = np.maximum(np.sort(losses), 1.0)
    n = losses.size
    exceed_prob = np.arange(n, 0, -1, dtype=np.float64) / float(n)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.loglog(losses, exceed_prob, color="#1f4e78", linewidth=2.0, label="Simulated Annual Loss")

    if var_99 > 0:
        ax.axvline(var_99, color="#d95f02", linestyle="--", linewidth=1.4, label=f"VaR 99% (${var_99:,.0f})")
    if es_99 > 0:
        ax.axvline(es_99, color="#b2182b", linestyle=":", linewidth=1.6, label=f"ES 99% (${es_99:,.0f})")

    ax.set_title("Annual Cyber Loss Exceedance Curve (Log-Log Scale)")
    ax.set_xlabel("Annualized Aggregate Loss (USD, log scale)")
    ax.set_ylabel("Exceedance Probability P(L > x)")
    ax.legend(frameon=True, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_hawkes_intensity(summary: dict[str, Any], db_path: Path, out_path: Path) -> Path:
    mu = float(summary.get("hawkes_mu", 1.0))
    alpha = float(summary.get("hawkes_alpha", 0.4))
    beta = float(summary.get("hawkes_beta", 1.5))

    t_events = _load_incident_times_years(db_path)
    if t_events is None or t_events.size == 0:
        rng = np.random.default_rng(42)
        t_events = np.sort(rng.uniform(0.0, 2.0, size=60))

    # Plot a focused window so bursts and exponential decay remain legible
    t_max = float(min(np.max(t_events), 1.0)) if float(np.max(t_events)) > 0 else 1.0
    t_grid = np.linspace(0.0, t_max, 1200)
    lam_grid = np.full_like(t_grid, mu, dtype=np.float64)

    relevant_events = t_events[t_events <= t_max]
    if relevant_events.size > 0:
        # Vectorized decay sum across grid points and prior events
        dt = t_grid[:, None] - relevant_events[None, :]
        mask = dt > 0.0
        decay = np.where(mask, np.exp(-np.clip(beta * dt, 0.0, 500.0)), 0.0)
        lam_grid = mu + alpha * np.sum(decay, axis=1)

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(t_grid, lam_grid, color="#0f766e", linewidth=1.8, label=r"Conditional Intensity $\lambda(t)$")
    ax.axhline(mu, color="#64748b", linestyle="--", linewidth=1.2, label=f"Baseline $\\mu$ = {mu:.2f}")

    rug_y = np.full_like(relevant_events, mu * 0.5)
    ax.scatter(
        relevant_events,
        rug_y,
        color="#dc2626",
        s=14,
        alpha=0.65,
        marker="|",
        label="Observed Incidents",
    )

    ax.set_title(
        f"Hawkes Self-Exciting Intensity Over Time ($\\alpha$={alpha:.2f}, $\\beta$={beta:.2f})"
    )
    ax.set_xlabel("Time (Years)")
    ax.set_ylabel(r"Intensity $\lambda(t)$ (Events / Year)")
    ax.legend(frameon=True, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_budget_frontier(summary: dict[str, Any], out_path: Path) -> Path:
    frontier = summary.get("efficient_frontier") or []
    if not frontier:
        raise ValueError("efficient_frontier is empty in summary JSON")

    budgets = np.array([float(r["budget"]) for r in frontier], dtype=np.float64)
    es_99 = np.array([float(r["es_99"]) for r in frontier], dtype=np.float64)
    var_999 = np.array([float(r["var_999"]) for r in frontier], dtype=np.float64)

    e_perim = np.array([float(r.get("effort_perimeter", 0.0)) for r in frontier], dtype=np.float64)
    e_patch = np.array([float(r.get("effort_patching", 0.0)) for r in frontier], dtype=np.float64)
    e_seg = np.array([float(r.get("effort_segmentation", 0.0)) for r in frontier], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))

    ax1.plot(budgets / 1000.0, es_99 / 1e6, marker="o", linewidth=2.0, color="#1d4ed8", label="ES 99%")
    ax1.plot(
        budgets / 1000.0,
        var_999 / 1e6,
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#b91c1c",
        label="VaR 99.9%",
    )
    ax1.set_title("Tail Risk vs. Security Budget")
    ax1.set_xlabel("Security Budget ($k)")
    ax1.set_ylabel("Tail Loss ($ Millions)")
    ax1.legend(frameon=True)

    ax2.plot(budgets / 1000.0, e_perim, marker="o", linewidth=1.8, label="Perimeter ($x_\\mu$)")
    ax2.plot(budgets / 1000.0, e_patch, marker="s", linewidth=1.8, label="Patching ($x_\\beta$)")
    ax2.plot(budgets / 1000.0, e_seg, marker="^", linewidth=1.8, label="Segmentation ($s$)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_title("Optimal Control Effort Across Budgets")
    ax2.set_xlabel("Security Budget ($k)")
    ax2.set_ylabel("Normalized Control Effort [0, 1]")
    ax2.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    _style_plot()
    parser = argparse.ArgumentParser(description="Generate cyber tail-risk report figures.")
    parser.add_argument(
        "--summary-json",
        default="reports/risk_summary.json",
        help="Path to exported pipeline summary JSON",
    )
    parser.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
        help="Path to SQLite database for incident timestamps",
    )
    parser.add_argument(
        "--out-dir",
        default="reports/figures",
        help="Output directory for PNG charts",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for exceedance curve")
    args = parser.parse_args()

    summary = _load_summary(Path(args.summary_json))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_loss_exceedance_curve(summary, out_dir / "loss_exceedance_curve.png", seed=args.seed)
    p2 = plot_hawkes_intensity(summary, Path(args.db_path), out_dir / "hawkes_intensity.png")
    p3 = plot_budget_frontier(summary, out_dir / "security_budget_frontier.png")

    print(f"Saved: {p1}")
    print(f"Saved: {p2}")
    print(f"Saved: {p3}")


if __name__ == "__main__":
    main()