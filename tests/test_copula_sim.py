from __future__ import annotations

import numpy as np
import pytest

from cyber_tail_risk_engine.copula_sim import (
    CopulaSimConfig,
    run_copula_simulation,
    sample_gaussian_copula_uniforms,
    sample_student_t_copula_uniforms,
    student_t_upper_tail_dependence,
    validate_correlation_matrix,
)


def _sample_corr_3x3() -> np.ndarray:
    return np.array(
        [
            [1.0, 0.70, 0.45],
            [0.70, 1.0, 0.55],
            [0.45, 0.55, 1.0],
        ],
        dtype=np.float64,
    )


def test_validate_correlation_matrix_checks_invariants() -> None:
    valid = _sample_corr_3x3()
    validated = validate_correlation_matrix(valid, dim=3)
    assert validated.shape == (3, 3)
    assert np.allclose(validated, valid)

    # Asymmetric matrix
    asym = valid.copy()
    asym[0, 1] = 0.2
    with pytest.raises(ValueError, match="symmetric"):
        validate_correlation_matrix(asym, dim=3)

    # Non-unit diagonal
    bad_diag = valid.copy()
    bad_diag[1, 1] = 0.95
    with pytest.raises(ValueError, match="diagonal"):
        validate_correlation_matrix(bad_diag, dim=3)

    # Not positive definite (e.g., all pairwise correlations = 1.0)
    singular = np.ones((3, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="positive definite"):
        validate_correlation_matrix(singular, dim=3)


def test_upper_tail_dependence_decreases_with_df_and_increases_with_rho() -> None:
    low_df = student_t_upper_tail_dependence(rho=0.65, df=3.0)
    high_df = student_t_upper_tail_dependence(rho=0.65, df=20.0)
    low_rho = student_t_upper_tail_dependence(rho=0.20, df=4.0)
    high_rho = student_t_upper_tail_dependence(rho=0.80, df=4.0)

    assert 0.0 < high_df < low_df < 1.0
    assert 0.0 < low_rho < high_rho < 1.0


def test_student_t_uniforms_preserve_rank_and_tail_co_occurrence() -> None:
    rng_t = np.random.default_rng(123)
    rng_g = np.random.default_rng(123)
    corr = _sample_corr_3x3()

    u_t = sample_student_t_copula_uniforms(n_paths=60_000, correlation_matrix=corr, df=3.0, rng=rng_t)
    u_g = sample_gaussian_copula_uniforms(n_paths=60_000, correlation_matrix=corr, rng=rng_g)

    assert u_t.shape == (60_000, 3)
    assert np.all((u_t > 0.0) & (u_t < 1.0))

    # Empirical rank correlations should reflect positive cross-tier dependence
    emp_corr_t = np.corrcoef(u_t, rowvar=False)
    assert emp_corr_t[0, 1] > 0.45
    assert emp_corr_t[1, 2] > 0.35

    # Joint upper-tail co-exceedance P(U_1 > 0.98, U_2 > 0.98) should be higher for Student-t
    joint_t = float(np.mean((u_t[:, 0] > 0.98) & (u_t[:, 1] > 0.98)))
    joint_g = float(np.mean((u_g[:, 0] > 0.98) & (u_g[:, 1] > 0.98)))
    assert joint_t > joint_g


def test_run_copula_simulation_risk_ordering_and_reproducibility() -> None:
    cfg = CopulaSimConfig(
        tier_annual_rates=(25.0, 75.0, 150.0),
        pareto_alpha=2.4,
        pareto_scale=20_000.0,
        correlation_matrix=_sample_corr_3x3(),
        df=4.0,
        tier_severity_multipliers=(2.5, 1.3, 0.8),
        n_paths=15_000,
        seed=99,
    )

    res_a = run_copula_simulation(cfg, use_gaussian_benchmark=False)
    res_b = run_copula_simulation(cfg, use_gaussian_benchmark=False)

    assert res_a.total_losses.shape == (15_000,)
    assert res_a.tier_losses.shape == (15_000, 3)
    assert np.allclose(res_a.total_losses, res_b.total_losses)

    # Standard tail-risk monotonicity invariants
    assert res_a.var_999 >= res_a.var_99 >= res_a.var_95
    assert res_a.es_99 >= res_a.var_99
    assert res_a.es_95 >= res_a.var_95
    assert res_a.mean_total_loss > 0.0
    assert res_a.upper_tail_dependence_12 > 0.0


def test_run_copula_simulation_rejects_invalid_config() -> None:
    bad_cfg = CopulaSimConfig(
        tier_annual_rates=(10.0, 20.0, 30.0),
        pareto_alpha=-1.5,
        pareto_scale=10_000.0,
        correlation_matrix=np.eye(3),
        df=4.0,
        n_paths=100,
    )
    with pytest.raises(ValueError, match="pareto_alpha"):
        run_copula_simulation(bad_cfg)