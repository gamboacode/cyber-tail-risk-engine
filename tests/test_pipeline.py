from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from cyber_tail_risk_engine.db import init_db
from cyber_tail_risk_engine.pipeline import export_summary_json, run_risk_pipeline


def test_run_risk_pipeline_deterministic_on_seeded_db() -> None:
    s1 = run_risk_pipeline(n_paths=400, seed=42)
    s2 = run_risk_pipeline(n_paths=400, seed=42)

    assert s1.n_incidents == 2000
    assert s1.horizon_years > 0.0
    assert 0.0 <= s1.hawkes_branching_ratio < 1.0
    assert s1.pareto_alpha > 1.0
    assert s1.pareto_scale > 0.0
    assert len(s1.top_risk_assets) == 10
    assert len(s1.stress_scenarios) == 4

    assert s1.baseline_mean_loss == pytest.approx(s2.baseline_mean_loss)
    assert s1.baseline_var_95 == pytest.approx(s2.baseline_var_95)
    assert s1.baseline_es_99 == pytest.approx(s2.baseline_es_99)
    assert s1.baseline_es_99 >= s1.baseline_var_99


def test_export_summary_json_writes_valid_payload(tmp_path: Path) -> None:
    summary = run_risk_pipeline(n_paths=200, seed=7)
    out_file = export_summary_json(summary, tmp_path / "nested" / "risk_summary.json")

    assert out_file.exists()
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["n_incidents"] == summary.n_incidents
    assert len(payload["stress_scenarios"]) == 4
    assert len(payload["top_risk_assets"]) == 10


def test_run_risk_pipeline_rejects_empty_incidents(tmp_path: Path) -> None:
    empty_db = tmp_path / "empty_incidents.sqlite"
    init_db(empty_db)
    with sqlite3.connect(empty_db) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.commit()

    with pytest.raises(ValueError):
        run_risk_pipeline(db_path=empty_db, n_paths=100, seed=42)

def test_pipeline_uses_recent_arrival_rate_and_hawkes_counts() -> None:
    recent = run_risk_pipeline(n_paths=300, seed=1, arrival_window_years=1.0)
    full = run_risk_pipeline(n_paths=300, seed=1, arrival_window_years=None)

    assert recent.baseline_arrival_model == "hawkes"
    assert recent.arrival_window_years == 1.0
    # Incident rate trends up in the seeded data, so the recent rate exceeds the full-history rate.
    assert recent.annual_arrival_rate > full.annual_arrival_rate
    # Hawkes is fitted on the full history either way.
    assert recent.hawkes_branching_ratio == pytest.approx(full.hawkes_branching_ratio)
    assert recent.poisson_baseline_var_99 is not None


def test_pipeline_rejects_non_positive_arrival_window() -> None:
    with pytest.raises(ValueError):
        run_risk_pipeline(n_paths=100, seed=1, arrival_window_years=0.0)
