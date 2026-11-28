import numpy as np
import pytest

from cyber_tail_risk_engine.contagion import (
    StressScenario,
    compute_asset_risk_scores,
    run_stress_scenarios,
)
from cyber_tail_risk_engine.db import init_db


def test_compute_asset_risk_scores_empty_db(tmp_path) -> None:
    db_file = tmp_path / "empty.sqlite"
    init_db(db_file)
    scores = compute_asset_risk_scores(db_path=db_file)
    assert scores == []


def test_compute_asset_risk_scores_seeded_db() -> None:
    scores = compute_asset_risk_scores()
    assert len(scores) == 500
    assert all(s.intrinsic_exposure > 0.0 for s in scores)
    assert all(s.blast_radius_3hop >= 0.0 for s in scores)
    assert all(s.coupled_risk_score >= s.intrinsic_exposure for s in scores)


def test_run_stress_scenarios_ordering_and_validation() -> None:
    scores = compute_asset_risk_scores()
    scenarios = [
        StressScenario("baseline", 1.0, 1.0),
        StressScenario("elevated_arrivals", 1.5, 1.0),
        StressScenario("severe_tail", 1.0, 1.4),
        StressScenario("compound_storm", 1.5, 1.4),
    ]
    results = run_stress_scenarios(
        scores=scores,
        scenarios=scenarios,
        base_annual_rate=400.0,
        pareto_alpha=2.48,
        pareto_scale=25_000.0,
        n_paths=1000,
        seed=42,
    )
    by_name = {r.scenario_name: r for r in results}

    assert by_name["elevated_arrivals"].mean_annual_loss > by_name["baseline"].mean_annual_loss
    assert by_name["severe_tail"].mean_annual_loss > by_name["baseline"].mean_annual_loss
    assert by_name["compound_storm"].var_99 > by_name["elevated_arrivals"].var_99
    assert by_name["compound_storm"].var_99 > by_name["severe_tail"].var_99

    for r in results:
        assert r.es_95 >= r.var_95
        assert r.es_99 >= r.var_99
        assert np.isfinite(r.mean_annual_loss)

    with pytest.raises(ValueError):
        run_stress_scenarios(
            scores=[],
            scenarios=scenarios,
            base_annual_rate=400.0,
            pareto_alpha=2.48,
            pareto_scale=25_000.0,
        )