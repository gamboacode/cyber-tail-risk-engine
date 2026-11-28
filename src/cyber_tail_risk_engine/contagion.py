from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import numpy as np

from cyber_tail_risk_engine.db import get_connection
from cyber_tail_risk_engine.db import DEFAULT_DB_PATH, get_connection

from cyber_tail_risk_engine.severity import (
    TailRiskMetrics,
    compute_var_es,
    sample_pareto,
    simulate_compound_losses,
)


@dataclass(frozen=True)
class AssetRiskScore:
    """Topology-aware risk profile for a single asset."""

    asset_id: int
    hostname: str
    asset_tier: int
    unpatched_vulns: int
    kev_exposures: int
    mean_epss: float
    intrinsic_exposure: float
    blast_radius_3hop: float
    coupled_risk_score: float


def compute_asset_risk_scores(
    db_path=DEFAULT_DB_PATH,
    max_hops: int = 3,
    hop_decay: float = 0.5,
    contagion_weight: float = 0.35,
) -> list[AssetRiskScore]:
    """Compute intrinsic exposure, cycle-free multi-hop blast radius, and coupled risk."""
    resolved_db = DEFAULT_DB_PATH if db_path is None else db_path
    if max_hops < 1:
        raise ValueError("max_hops must be at least 1")
    if not (0.0 < hop_decay <= 1.0):
        raise ValueError("hop_decay must lie in (0, 1]")
    if contagion_weight < 0.0:
        raise ValueError("contagion_weight must be non-negative")

    tier_mult = {1: 1.5, 2: 1.15, 3: 1.0}

    with get_connection(resolved_db) as conn:
        asset_rows = conn.execute(
            """
            SELECT
                a.asset_id,
                a.hostname,
                a.asset_tier,
                a.replacement_value,
                a.daily_downtime_cost,
                COALESCE(SUM(CASE WHEN av.patched_at IS NULL THEN 1 ELSE 0 END), 0) AS unpatched_vulns,
                COALESCE(SUM(CASE WHEN av.patched_at IS NULL AND v.is_kev = 1 THEN 1 ELSE 0 END), 0) AS kev_exposures,
                COALESCE(AVG(v.epss_score), 0.0) AS mean_epss,
                COALESCE(AVG(v.cvss_base_score), 0.0) AS mean_cvss
            FROM assets AS a
            LEFT JOIN asset_vulnerabilities AS av
                ON av.asset_id = a.asset_id
            LEFT JOIN vulnerabilities AS v
                ON v.cve_id = av.cve_id
            GROUP BY
                a.asset_id, a.hostname, a.asset_tier,
                a.replacement_value, a.daily_downtime_cost
            ORDER BY a.asset_id ASC;
            """
        ).fetchall()

        edge_rows = conn.execute(
            """
            SELECT source_asset_id, target_asset_id, trust_weight
            FROM network_edges;
            """
        ).fetchall()

    if not asset_rows:
        return []

    intrinsic: dict[int, float] = {}
    meta: dict[int, tuple[str, int, int, int, float]] = {}

    for row in asset_rows:
        aid = int(row[0])
        hostname = str(row[1])
        tier = int(row[2])
        repl_val = float(row[3] or 0.0)
        downtime_cost = float(row[4] or 0.0)
        unpatched = int(row[5] or 0)
        kev_exp = int(row[6] or 0)
        mean_epss = float(row[7] or 0.0)
        mean_cvss = float(row[8] or 0.0)

        # Normalize financial & vulnerability signals onto a clean dimensionless exposure scale
        financial_factor = np.log1p(max(repl_val, 0.0) / 100_000.0) + 0.1 * np.log1p(
            max(downtime_cost, 0.0) / 1_000.0
        )
        vuln_factor = (
            1.0
            + 0.15 * unpatched
            + 0.40 * kev_exp
            + 0.50 * mean_epss
            + 0.05 * mean_cvss
        )
        exposure = float(financial_factor * vuln_factor)
        intrinsic[aid] = exposure
        meta[aid] = (hostname, tier, unpatched, kev_exp, mean_epss)

    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for src, dst, weight in edge_rows:
        adj[int(src)].append((int(dst), float(weight if weight is not None else 0.5)))

    results: list[AssetRiskScore] = []
    for aid in sorted(meta.keys()):
        hostname, tier, unpatched, kev_exp, mean_epss = meta[aid]
        base_exp = intrinsic[aid]

        # Cycle-free BFS up to max_hops tracking path trust product and visited nodes
        blast = 0.0
        queue: deque[tuple[int, int, float, frozenset[int]]] = deque(
            [(aid, 0, 1.0, frozenset({aid}))]
        )
        while queue:
            curr_id, hop, path_trust, visited = queue.popleft()
            if hop >= max_hops:
                continue
            next_hop = hop + 1
            attenuation = hop_decay ** (next_hop - 1)
            for nxt_id, edge_w in adj.get(curr_id, ()):
                if nxt_id in visited:
                    continue
                next_trust = path_trust * edge_w
                blast += attenuation * next_trust * intrinsic.get(nxt_id, 0.0)
                queue.append((nxt_id, next_hop, next_trust, visited | {nxt_id}))

        t_mult = tier_mult.get(tier, 1.0)
        coupled = float(t_mult * (base_exp + contagion_weight * blast))
        results.append(
            AssetRiskScore(
                asset_id=aid,
                hostname=hostname,
                asset_tier=tier,
                unpatched_vulns=unpatched,
                kev_exposures=kev_exp,
                mean_epss=mean_epss,
                intrinsic_exposure=base_exp,
                blast_radius_3hop=float(blast),
                coupled_risk_score=coupled,
            )
        )

    return results



@dataclass(frozen=True)
class StressScenario:
    """Stress multipliers applied to arrival rate and severity scale."""

    name: str
    arrival_multiplier: float = 1.0
    severity_multiplier: float = 1.0


@dataclass(frozen=True)
class StressScenarioResult:
    """Compound tail-risk summary for a single stress scenario."""

    scenario_name: str
    mean_annual_loss: float
    var_95: float
    es_95: float
    var_99: float
    es_99: float


def run_stress_scenarios(
    scores: list[AssetRiskScore],
    scenarios: list[StressScenario],
    base_annual_rate: float,
    pareto_alpha: float,
    pareto_scale: float,
    n_paths: int = 2000,
    seed: int = 42,
) -> list[StressScenarioResult]:
    """Simulate compound annual losses under baseline and stressed topology/rate regimes."""
    if not scores:
        raise ValueError("scores must be non-empty")
    if base_annual_rate <= 0.0:
        raise ValueError("base_annual_rate must be positive")
    if n_paths < 1:
        raise ValueError("n_paths must be at least 1")

    mean_coupled = float(np.mean([s.coupled_risk_score for s in scores]))
    # Subtle topology coupling factor around 1.0 so higher-risk topologies lift severity modestly
    topo_factor = 1.0 + 0.02 * np.log1p(max(mean_coupled, 0.0))

    rng = np.random.default_rng(seed)
    results: list[StressScenarioResult] = []

    for sc in scenarios:
        if sc.arrival_multiplier <= 0.0 or sc.severity_multiplier <= 0.0:
            raise ValueError("scenario multipliers must be strictly positive")

        lam = base_annual_rate * sc.arrival_multiplier
        counts = rng.poisson(lam=lam, size=n_paths)
        stressed_scale = pareto_scale * sc.severity_multiplier * topo_factor

        losses = simulate_compound_losses(
            counts,
            severity_sampler=lambda g, n, a=pareto_alpha, s=stressed_scale: sample_pareto(
                g, n, alpha=a, scale=s
            ),
            rng=rng,
        )
        m95: TailRiskMetrics = compute_var_es(losses, confidence=0.95)
        m99: TailRiskMetrics = compute_var_es(losses, confidence=0.99)

        results.append(
            StressScenarioResult(
                scenario_name=sc.name,
                mean_annual_loss=float(np.mean(losses)),
                var_95=m95.var,
                es_95=m95.es,
                var_99=m99.var,
                es_99=m99.es,
            )
        )

    return results