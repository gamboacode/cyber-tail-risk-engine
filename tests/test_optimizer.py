from __future__ import annotations

import numpy as np
import pytest

from cyber_tail_risk_engine.copula_sim import CopulaSimConfig
from cyber_tail_risk_engine.optimizer import (
    SecurityControlParams,
    build_segmented_correlation_matrix,
    effective_arrival_multiplier,
    optimize_security_budget,
    trace_efficient_frontier,
)


def _base_corr() -> np.ndarray:
    return np.array(
        [
            [1.0, 0.70, 0.45],
            [0.70, 1.0, 0.55],
            [0.45, 0.55, 1.0],
        ],
        dtype=np.float64,
    )


def test_segmented_correlation_preserves_pd_and_shrinks_off_diagonals() -> None:
    base = _base_corr()
    r_zero = build_segmented_correlation_matrix(base, segmentation_effort=0.0, max_corr_reduction=0.60)
    r_mid = build_segmented_correlation_matrix(base, segmentation_effort=0.5, max_corr_reduction=0.60)
    r_full = build_segmented_correlation_matrix(base, segmentation_effort=1.0, max_corr_reduction=0.60)

    assert np.allclose(r_zero, base)
    assert np.allclose(np.diag(r_mid), 1.0)
    assert np.allclose(np.diag(r_full), 1.0)

    # Off-diagonal magnitudes strictly decrease as segmentation increases
    assert abs(r_full[0, 1]) < abs(r_mid[0, 1]) < abs(r_zero[0, 1])
    assert abs(r_full[1, 2]) < abs(r_mid[1, 2]) < abs(r_zero[1, 2])

    # Positive definiteness check via eigenvalues
    assert np.all(np.linalg.eigvalsh(r_mid) > 0.0)
    assert np.all(np.linalg.eigvalsh(r_full) > 0.0)


def test_effective_arrival_multiplier_decreases_with_effort() -> None:
    m_base = effective_arrival_multiplier(0.0, 0.0, mu_0=0.5, alpha_0=0.8, beta_0=1.2)
    m_perim = effective_arrival_multiplier(0.8, 0.0, mu_0=0.5, alpha_0=0.8, beta_0=1.2)
    m_patch = effective_arrival_multiplier(0.0, 0.8, mu_0=0.5, alpha_0=0.8, beta_0=1.2)
    m_both = effective_arrival_multiplier(0.8, 0.8, mu_0=0.5, alpha_0=0.8, beta_0=1.2)

    assert pytest.approx(m_base) == 1.0
    assert m_perim < 1.0
    assert m_patch < 1.0
    assert m_both < min(m_perim, m_patch)


def test_optimize_security_budget_respects_bounds_and_budget() -> None:
    params = SecurityControlParams()
    base = _base_corr()

    zero_alloc = optimize_security_budget(0.0, base, params=params)
    assert zero_alloc.effort_perimeter == pytest.approx(0.0, abs=1e-6)
    assert zero_alloc.effort_patching == pytest.approx(0.0, abs=1e-6)
    assert zero_alloc.effort_segmentation == pytest.approx(0.0, abs=1e-6)
    assert zero_alloc.total_spend == pytest.approx(0.0, abs=1e-5)

    budget = 650_000.0
    alloc = optimize_security_budget(budget, base, params=params)
    for eff in (alloc.effort_perimeter, alloc.effort_patching, alloc.effort_segmentation):
        assert 0.0 <= eff <= 1.0 + 1e-7
    assert alloc.total_spend <= budget + 1e-4
    assert alloc.effort_segmentation > 0.0


def test_trace_efficient_frontier_reduces_surrogate_and_tail_risk() -> None:
    base_cfg = CopulaSimConfig(
        tier_annual_rates=(30.0, 90.0, 180.0),
        pareto_alpha=2.45,
        pareto_scale=22_000.0,
        correlation_matrix=_base_corr(),
        df=3.5,
        n_paths=10_000,
        seed=42,
    )
    frontier = trace_efficient_frontier([0.0, 600_000.0, 1_250_000.0], base_cfg)

    allocs = [item[0] for item in frontier]
    sims = [item[1] for item in frontier]

    # Surrogate objective strictly decreases with higher budget
    assert allocs[0].surrogate_tail_risk > allocs[1].surrogate_tail_risk > allocs[2].surrogate_tail_risk
    # Simulated ES_99 drops substantially from zero budget to full budget
    assert sims[0].es_99 > sims[2].es_99