"""Run the walk-forward backtest and write reports/backtest_summary.json and a figure.

Usage: uv run python scripts/run_backtest.py
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cyber_tail_risk_engine.backtest import BacktestConfig, run_backtest_from_db
from cyber_tail_risk_engine.db import DEFAULT_DB_PATH

REPORTS = Path("reports")


def main() -> None:
    base = BacktestConfig()
    # Weekly is the main run; 4-weekly shows sensitivity to the window length.
    # Hawkes uses all history; the Poisson benchmark is shown with all history and a 1-year window.
    runs = {
        "weekly": base,
        "four_weekly": replace(base, window_years=4.0 / 52.0, refit_every=1),
    }
    results = {name: run_backtest_from_db(DEFAULT_DB_PATH, cfg) for name, cfg in runs.items()}

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "backtest_summary.json").write_text(
        json.dumps({k: v.to_dict() for k, v in results.items()}, indent=2)
    )

    res = results["weekly"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    t = res.first_forecast_year + np.arange(res.n_windows) * res.config.window_years
    ax = axes[0]
    ax.plot(t, res.realised_losses / 1e3, lw=0.8, color="0.3", label="Realised weekly loss")
    ax.plot(t, res.var_paths["hawkes"][0.99] / 1e3, color="C0", lw=1.2, label="Hawkes 99% VaR")
    ax.plot(t, res.var_paths["poisson"][0.99] / 1e3, color="C3", lw=1.2, ls="--", label="Poisson 99% VaR (all history)")
    ax.set_xlabel("Years since first incident")
    ax.set_ylabel("Loss (USD thousands)")
    ax.set_title("Weekly loss vs Hawkes 99% VaR forecast")
    ax.legend(fontsize=8)
    ax = axes[1]
    bins = np.linspace(0, 1, 11)
    ax.hist(res.pits["hawkes"], bins=bins, alpha=0.6, label="Hawkes", color="C0")
    ax.hist(res.pits["poisson"], bins=bins, alpha=0.6, label="Poisson (all history)", color="C3")
    ax.axhline(res.n_windows / 10, color="k", lw=0.8, ls=":")
    ax.set_xlabel("PIT value")
    ax.set_ylabel("Windows")
    ax.set_title("PIT histogram (flat = calibrated)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    (REPORTS / "figures").mkdir(exist_ok=True)
    fig.savefig(REPORTS / "figures" / "backtest.png", dpi=150)

    for name, r in results.items():
        print(f"\n{name}: {r.n_windows} windows, {r.mean_events_per_window:.1f} events/window")
        for m in r.models:
            print(f"  {m.name}: PIT KS p={m.pit_ks_pvalue:.4f}")
            for c in m.coverage:
                print(
                    f"    q={c.confidence}: {c.n_exceedances} exceedances "
                    f"(expected {c.expected_exceedances:.1f}), Kupiec p={c.kupiec_pvalue:.3f}, "
                    f"CC p={c.conditional_coverage_pvalue:.3f}, pinball={c.mean_pinball_loss:,.0f}"
                )


if __name__ == "__main__":
    main()
