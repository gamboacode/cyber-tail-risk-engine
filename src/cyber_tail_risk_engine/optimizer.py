from __future__ import annotations

from dataclasses import dataclass
import cvxpy as cp
import numpy as np

from cyber_tail_risk_engine.copula_sim import (
    CopulaSimConfig,
    CopulaSimResult,
    run_copula_simulation,
    validate_correlation_matrix,
)


@dataclass(frozen=True)
class SecurityControlParams:
    """Cost, effectiveness, and baseline risk weights for security budget optimization."""

    # Costs ($) for full (1.0) deployment of each lever
    cost_perimeter: float = 400_000.0   # lowers baseline arrival rate mu
    cost_patching: float = 350_000.0    # increases patch decay rate beta
    cost_segmentation: float = 500_000.0  # lowers cross-tier correlation R(s)

    # Convex surrogate tail-risk weights ($ of ES_99 exposure addressed by each lever)
    weight_perimeter: float = 4_500_000.0
    weight_patching: float = 3_800_000.0
    weight_segmentation: float = 5_200_000.0

    # Diminishing-returns curvature rates (higher = steeper initial risk reduction)
    decay_perimeter: float = 1.6
    decay_patching: float = 1.5
    decay_segmentation: float = 1.8

    # Structural mapping into Hawkes & Student-t copula parameters
    max_mu_reduction: float = 0.45      # up to 45% reduction in baseline arrivals
    max_beta_gain: float = 0.80         # up to +80% faster patch decay beta
    max_corr_reduction: float = 0.60    # up to 60% reduction in off-diagonal R(s)


@dataclass(frozen=True)
class BudgetAllocationResult:
    """Optimal security budget allocation and resulting structural parameters."""

    budget: float
    total_spend: float
    effort_perimeter: float
    effort_patching: float
    effort_segmentation: float  # segmentation parameter s in [0, 1]
    spend_perimeter: float
    spend_patching: float
    spend_segmentation: float
    surrogate_tail_risk: float
    segmented_correlation_matrix: np.ndarray
    effective_rate_multiplier: float
    solver_status: str


def build_segmented_correlation_matrix(
    base_corr: np.ndarray,
    segmentation_effort: float,
    max_corr_reduction: float = 0.60,
) -> np.ndarray:
    """Scale off-diagonal correlations by (1 - max_corr_reduction * s) and validate PD."""
    if not (0.0 <= segmentation_effort <= 1.0):
        raise ValueError("segmentation_effort must be in [0.0, 1.0]")
    if not (0.0 <= max_corr_reduction < 1.0):
        raise ValueError("max_corr_reduction must be in [0.0, 1.0)")

    base = validate_correlation_matrix(base_corr, dim=base_corr.shape[0])
    shrink = 1.0 - max_corr_reduction * segmentation_effort
    scaled = base * shrink
    np.fill_diagonal(scaled, 1.0)
    return validate_correlation_matrix(scaled, dim=base.shape[0])


def effective_arrival_multiplier(
    effort_perimeter: float,
    effort_patching: float,
    mu_0: float,
    alpha_0: float,
    beta_0: float,
    max_mu_reduction: float = 0.45,
    max_beta_gain: float = 0.80,
) -> float:
    """Compute ratio of post-control stationary Hawkes rate to baseline stationary rate."""
    if mu_0 <= 0.0 or beta_0 <= 0.0 or alpha_0 < 0.0:
        raise ValueError("mu_0 and beta_0 must be positive, alpha_0 non-negative")
    if alpha_0 >= beta_0:
        raise ValueError("Baseline Hawkes process must be stationary (alpha_0 < beta_0)")

    base_stationary = mu_0 / (1.0 - alpha_0 / beta_0)
    mu_eff = mu_0 * (1.0 - max_mu_reduction * effort_perimeter)
    beta_eff = beta_0 * (1.0 + max_beta_gain * effort_patching)
    new_stationary = mu_eff / (1.0 - alpha_0 / beta_eff)
    return float(new_stationary / base_stationary)


def optimize_security_budget(
    budget: float,
    base_correlation_matrix: np.ndarray,
    params: SecurityControlParams | None = None,
    hawkes_baseline: tuple[float, float, float] = (0.5, 0.8, 1.2),
) -> BudgetAllocationResult:
    """Solve convex budget allocation across perimeter, patching, and segmentation (s)."""
    if budget < 0.0:
        raise ValueError("budget must be non-negative")

    p = params or SecurityControlParams()
    base_corr = validate_correlation_matrix(base_correlation_matrix, dim=3)

    x_mu = cp.Variable(nonneg=True, name="effort_perimeter")
    x_beta = cp.Variable(nonneg=True, name="effort_patching")
    x_s = cp.Variable(nonneg=True, name="effort_segmentation")

    objective = cp.Minimize(
        p.weight_perimeter * cp.exp(-p.decay_perimeter * x_mu)
        + p.weight_patching * cp.exp(-p.decay_patching * x_beta)
        + p.weight_segmentation * cp.exp(-p.decay_segmentation * x_s)
    )

    constraints = [
        x_mu <= 1.0,
        x_beta <= 1.0,
        x_s <= 1.0,
        p.cost_perimeter * x_mu + p.cost_patching * x_beta + p.cost_segmentation * x_s <= budget,
    ]

    problem = cp.Problem(objective, constraints)
    problem.solve()

    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(f"cvxpy optimization failed with status: {problem.status}")

    e_mu = float(np.clip(x_mu.value, 0.0, 1.0))
    e_beta = float(np.clip(x_beta.value, 0.0, 1.0))
    e_s = float(np.clip(x_s.value, 0.0, 1.0))

    r_seg = build_segmented_correlation_matrix(
        base_corr, segmentation_effort=e_s, max_corr_reduction=p.max_corr_reduction
    )
    rate_mult = effective_arrival_multiplier(
        effort_perimeter=e_mu,
        effort_patching=e_beta,
        mu_0=hawkes_baseline[0],
        alpha_0=hawkes_baseline[1],
        beta_0=hawkes_baseline[2],
        max_mu_reduction=p.max_mu_reduction,
        max_beta_gain=p.max_beta_gain,
    )

    spend_mu = p.cost_perimeter * e_mu
    spend_beta = p.cost_patching * e_beta
    spend_s = p.cost_segmentation * e_s

    return BudgetAllocationResult(
        budget=float(budget),
        total_spend=float(spend_mu + spend_beta + spend_s),
        effort_perimeter=e_mu,
        effort_patching=e_beta,
        effort_segmentation=e_s,
        spend_perimeter=float(spend_mu),
        spend_patching=float(spend_beta),
        spend_segmentation=float(spend_s),
        surrogate_tail_risk=float(problem.value),
        segmented_correlation_matrix=r_seg,
        effective_rate_multiplier=rate_mult,
        solver_status=str(problem.status),
    )


def trace_efficient_frontier(
    budgets: list[float] | np.ndarray,
    base_sim_config: CopulaSimConfig,
    params: SecurityControlParams | None = None,
    hawkes_baseline: tuple[float, float, float] = (0.5, 0.8, 1.2),
) -> list[tuple[BudgetAllocationResult, CopulaSimResult]]:
    """Evaluate optimal spend allocations and simulate resulting Student-t tail risk."""
    frontier: list[tuple[BudgetAllocationResult, CopulaSimResult]] = []
    for b in budgets:
        alloc = optimize_security_budget(
            budget=float(b),
            base_correlation_matrix=base_sim_config.correlation_matrix,
            params=params,
            hawkes_baseline=hawkes_baseline,
        )
        scaled_rates = tuple(
            r * alloc.effective_rate_multiplier for r in base_sim_config.tier_annual_rates
        )
        sim_cfg = CopulaSimConfig(
            tier_annual_rates=(scaled_rates[0], scaled_rates[1], scaled_rates[2]),
            pareto_alpha=base_sim_config.pareto_alpha,
            pareto_scale=base_sim_config.pareto_scale,
            correlation_matrix=alloc.segmented_correlation_matrix,
            df=base_sim_config.df,
            tier_severity_multipliers=base_sim_config.tier_severity_multipliers,
            n_paths=base_sim_config.n_paths,
            seed=base_sim_config.seed,
        )
        sim_res = run_copula_simulation(sim_cfg)
        frontier.append((alloc, sim_res))
    return frontier