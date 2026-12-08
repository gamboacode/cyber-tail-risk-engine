from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import norm, poisson, t as student_t

from cyber_tail_risk_engine.severity import compute_var_es


@dataclass(frozen=True)
class CopulaSimConfig:
    """Configuration for Student-t copula Monte Carlo simulation across asset tiers."""

    tier_annual_rates: tuple[float, float, float]  # (Tier 1, Tier 2, Tier 3)
    pareto_alpha: float
    pareto_scale: float
    correlation_matrix: np.ndarray
    df: float = 4.0  # Student-t degrees of freedom (lower = stronger tail dependence)
    tier_severity_multipliers: tuple[float, float, float] = (2.5, 1.2, 0.7)
    n_paths: int = 100_000
    seed: int = 42


@dataclass(frozen=True)
class CopulaSimResult:
    """Aggregate and per-tier tail risk outputs from copula Monte Carlo simulation."""

    n_paths: int
    df: float
    upper_tail_dependence_12: float
    mean_total_loss: float
    std_total_loss: float
    var_95: float
    es_95: float
    var_99: float
    es_99: float
    var_999: float
    tier_mean_losses: tuple[float, float, float]
    total_losses: np.ndarray
    tier_losses: np.ndarray  # shape (n_paths, 3)


def validate_correlation_matrix(corr: np.ndarray, dim: int = 3) -> np.ndarray:
    """Validate symmetry, unit diagonal, and positive definiteness."""
    mat = np.asarray(corr, dtype=np.float64)
    if mat.shape != (dim, dim):
        raise ValueError(f"correlation_matrix must have shape ({dim}, {dim}), got {mat.shape}")
    if not np.allclose(mat, mat.T, atol=1e-8):
        raise ValueError("correlation_matrix must be symmetric")
    if not np.allclose(np.diag(mat), 1.0, atol=1e-8):
        raise ValueError("correlation_matrix diagonal entries must equal 1.0")
    try:
        np.linalg.cholesky(mat)
    except np.linalg.LinAlgError as exc:
        raise ValueError("correlation_matrix must be positive definite") from exc
    return mat


def student_t_upper_tail_dependence(rho: float, df: float) -> float:
    """Theoretical bivariate upper tail dependence coefficient lambda_U for a Student-t copula."""
    if df <= 0.0:
        raise ValueError("df must be strictly positive")
    if not (-1.0 < rho < 1.0):
        raise ValueError("rho must be strictly inside (-1, 1)")
    arg = -np.sqrt((df + 1.0) * (1.0 - rho) / (1.0 + rho))
    return float(2.0 * student_t.cdf(arg, df=df + 1.0))


def sample_student_t_copula_uniforms(
    n_paths: int,
    correlation_matrix: np.ndarray,
    df: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw correlated U(0, 1)^d uniforms from a Student-t copula (vectorized)."""
    if n_paths < 1:
        raise ValueError("n_paths must be at least 1")
    if df <= 0.0:
        raise ValueError("df must be strictly positive")

    dim = correlation_matrix.shape[0]
    chol = validate_correlation_matrix(correlation_matrix, dim=dim)
    chol = np.linalg.cholesky(chol)

    # Correlated Gaussian draws Z ~ N(0, R)
    z = rng.standard_normal(size=(n_paths, dim)) @ chol.T
    # Independent chi-square scaling W ~ Chi2(df)
    w = rng.chisquare(df=df, size=(n_paths, 1))
    t_draws = z / np.sqrt(w / df)

    # Clip slightly away from {0, 1} to prevent infinite inverse-CDF quantiles
    u = student_t.cdf(t_draws, df=df)
    return np.clip(u, 1e-12, 1.0 - 1e-12)


def sample_gaussian_copula_uniforms(
    n_paths: int,
    correlation_matrix: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw correlated U(0, 1)^d uniforms from a Gaussian copula (benchmark for tail dependence)."""
    if n_paths < 1:
        raise ValueError("n_paths must be at least 1")

    dim = correlation_matrix.shape[0]
    corr = validate_correlation_matrix(correlation_matrix, dim=dim)
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal(size=(n_paths, dim)) @ chol.T
    u = norm.cdf(z)
    return np.clip(u, 1e-12, 1.0 - 1e-12)


def run_copula_simulation(
    config: CopulaSimConfig,
    use_gaussian_benchmark: bool = False,
) -> CopulaSimResult:
    """Run fully vectorized Monte Carlo simulation of correlated tier losses."""
    if config.pareto_alpha <= 0.0 or config.pareto_scale <= 0.0:
        raise ValueError("pareto_alpha and pareto_scale must be strictly positive")
    if any(r <= 0.0 for r in config.tier_annual_rates):
        raise ValueError("all tier_annual_rates must be strictly positive")
    if any(m <= 0.0 for m in config.tier_severity_multipliers):
        raise ValueError("all tier_severity_multipliers must be strictly positive")

    corr = validate_correlation_matrix(config.correlation_matrix, dim=3)
    rng = np.random.default_rng(config.seed)

    if use_gaussian_benchmark:
        uniforms = sample_gaussian_copula_uniforms(config.n_paths, corr, rng)
        tail_dep_12 = 0.0
        effective_df = float("inf")
    else:
        uniforms = sample_student_t_copula_uniforms(config.n_paths, corr, config.df, rng)
        tail_dep_12 = student_t_upper_tail_dependence(float(corr[0, 1]), config.df)
        effective_df = float(config.df)

    # Correlated annual event counts per tier via inverse Poisson CDF
    rates = np.asarray(config.tier_annual_rates, dtype=np.float64)
    counts = poisson.ppf(uniforms, mu=rates).astype(np.int64)  # shape (n_paths, 3)

    # Vectorized heavy-tail severity aggregation per tier (no Python loop over n_paths)
    tier_losses = np.zeros((config.n_paths, 3), dtype=np.float64)
    for tier_idx in range(3):
        tier_counts = counts[:, tier_idx]
        total_events = int(tier_counts.sum())
        if total_events == 0:
            continue

        scale = config.pareto_scale * config.tier_severity_multipliers[tier_idx]
        severities = scale * (1.0 + rng.pareto(a=config.pareto_alpha, size=total_events))
        path_indices = np.repeat(np.arange(config.n_paths, dtype=np.int64), tier_counts)
        tier_losses[:, tier_idx] = np.bincount(
            path_indices, weights=severities, minlength=config.n_paths
        )

    total_losses = tier_losses.sum(axis=1)
    m95 = compute_var_es(total_losses, confidence=0.95)
    m99 = compute_var_es(total_losses, confidence=0.99)
    m999 = compute_var_es(total_losses, confidence=0.999)

    return CopulaSimResult(
        n_paths=config.n_paths,
        df=effective_df,
        upper_tail_dependence_12=tail_dep_12,
        mean_total_loss=float(np.mean(total_losses)),
        std_total_loss=float(np.std(total_losses, ddof=1)) if config.n_paths > 1 else 0.0,
        var_95=m95.var,
        es_95=m95.es,
        var_99=m99.var,
        es_99=m99.es,
        var_999=m999.var,
        tier_mean_losses=(
            float(np.mean(tier_losses[:, 0])),
            float(np.mean(tier_losses[:, 1])),
            float(np.mean(tier_losses[:, 2])),
        ),
        total_losses=total_losses,
        tier_losses=tier_losses,
    )