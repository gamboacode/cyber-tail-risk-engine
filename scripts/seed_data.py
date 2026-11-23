from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from urllib.request import urlopen

import networkx as nx
import numpy as np

from cyber_tail_risk_engine.db import DEFAULT_DB_PATH, get_connection, init_db

CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"

# Ground-truth parameters for later estimator validation
HAWKES_MU = 0.5
HAWKES_ALPHA = 0.8
HAWKES_BETA = 1.2
PARETO_XI = 0.4

ATTACK_VECTORS = ["Ransomware", "Zero-Day", "Phishing", "Misconfiguration"]
OS_FAMILIES = ["Linux", "Windows Server", "macOS", "NetworkOS"]


def fetch_cisa_kev(url: str = CISA_KEV_URL) -> list[dict]:
    """Fetch vulnerability records from the CISA KEV JSON feed."""
    with urlopen(url, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload.get("vulnerabilities", [])


def simulate_hawkes_exp(
    mu: float,
    alpha: float,
    beta: float,
    horizon_years: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Ogata's thinning algorithm for a univariate exponential Hawkes process."""
    if alpha >= beta:
        raise ValueError("Require alpha < beta for stationary Hawkes process.")

    events: list[float] = []
    t = 0.0
    lambda_star = mu

    while t < horizon_years:
        u = rng.uniform()
        w = -np.log(u) / lambda_star
        t += w
        if t >= horizon_years:
            break

        decay_sum = (
            float(np.sum(np.exp(-beta * (t - np.array(events, dtype=float)))))
            if events
            else 0.0
        )
        lambda_t = mu + alpha * decay_sum

        d = rng.uniform()
        if d <= lambda_t / lambda_star:
            events.append(t)
            lambda_star = lambda_t + alpha
        else:
            lambda_star = lambda_t

    return np.array(events, dtype=float)


def generate_network(
    rng: np.random.Generator, n_nodes: int = 500
) -> tuple[list[tuple], list[tuple]]:
    """Generate 500 assets across tiers 1-3 and directed network edges."""
    n_tier1 = 20
    n_tier2 = 130
    n_tier3 = n_nodes - n_tier1 - n_tier2

    tiers = [1] * n_tier1 + [2] * n_tier2 + [3] * n_tier3

    assets: list[tuple] = []
    for idx, tier in enumerate(tiers, start=1):
        hostname = f"t{tier}-{'node' if tier != 1 else 'core'}-{idx:03d}.corp.local"
        os_family = str(rng.choice(OS_FAMILIES))
        if tier == 1:
            replacement_value = float(rng.uniform(80_000, 350_000))
            daily_downtime_cost = float(rng.uniform(25_000, 120_000))
        elif tier == 2:
            replacement_value = float(rng.uniform(15_000, 80_000))
            daily_downtime_cost = float(rng.uniform(4_000, 25_000))
        else:
            replacement_value = float(rng.uniform(1_500, 15_000))
            daily_downtime_cost = float(rng.uniform(500, 4_000))

        assets.append(
            (
                idx,
                hostname,
                tier,
                os_family,
                round(replacement_value, 2),
                round(daily_downtime_cost, 2),
            )
        )

    ba_graph = nx.barabasi_albert_graph(
        n=n_nodes, m=3, seed=int(rng.integers(0, 10**9))
    )
    edges_set: set[tuple[int, int, float]] = set()
    for u, v in ba_graph.edges():
        src, dst = u + 1, v + 1
        if tiers[src - 1] < tiers[dst - 1] and rng.random() < 0.7:
            src, dst = dst, src
        weight = round(float(rng.uniform(0.05, 0.85)), 3)
        edges_set.add((src, dst, weight))

    return assets, sorted(edges_set)


def _reset_tables(conn: sqlite3.Connection) -> None:
    """Delete existing seeded rows in FK-safe order for idempotent re-runs."""
    conn.execute("DELETE FROM incidents;")
    conn.execute("DELETE FROM asset_vulnerabilities;")
    conn.execute("DELETE FROM network_edges;")
    conn.execute("DELETE FROM vulnerabilities;")
    conn.execute("DELETE FROM assets;")

    has_seq_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
    ).fetchone()
    if has_seq_table:
        conn.execute("DELETE FROM sqlite_sequence WHERE name='incidents';")


def seed_database(
    db_path=DEFAULT_DB_PATH,
    seed: int = 42,
    horizon_years: float = 5.0,
) -> None:
    """Populate SQLite with real CISA KEV entries plus synthetic topology and incidents."""
    init_db(db_path)
    rng = np.random.default_rng(seed)

    kev_items = fetch_cisa_kev()
    vulns: list[tuple] = []
    seen_cves: set[str] = set()

    for item in kev_items:
        cve_id = item.get("cveID")
        date_added = item.get("dateAdded")
        if not cve_id or not date_added or cve_id in seen_cves:
            continue
        seen_cves.add(cve_id)
        published_str = f"{date_added} 00:00:00"
        cvss = round(float(rng.uniform(6.5, 9.8)), 1)
        epss = round(float(rng.beta(2.0, 5.0)), 4)
        vulns.append((cve_id, cvss, epss, published_str, 1))

    assets, edges = generate_network(rng, n_nodes=500)
    asset_ids = [row[0] for row in assets]
    cve_ids = [row[0] for row in vulns]

    asset_vulns: list[tuple] = []
    if cve_ids:
        n_pairs = min(2500, len(asset_ids) * len(cve_ids))
        chosen_assets = rng.choice(asset_ids, size=n_pairs, replace=True)
        chosen_cves = rng.choice(cve_ids, size=n_pairs, replace=True)
        unique_pairs = set(zip(chosen_assets.tolist(), chosen_cves.tolist()))

        base_start = datetime(2021, 11, 23, 0, 0, 0)
        for aid, cid in sorted(unique_pairs):
            detected_dt = base_start + timedelta(
                days=float(rng.uniform(0, horizon_years * 365.25))
            )
            if rng.random() < 0.75:
                days_to_patch = float(rng.exponential(scale=21.0))
                patched_str: str | None = (
                    detected_dt + timedelta(days=days_to_patch)
                ).isoformat(sep=" ", timespec="seconds")
            else:
                patched_str = None

            asset_vulns.append(
                (
                    aid,
                    cid,
                    detected_dt.isoformat(sep=" ", timespec="seconds"),
                    patched_str,
                )
            )

    raw_times = simulate_hawkes_exp(
        mu=HAWKES_MU,
        alpha=HAWKES_ALPHA,
        beta=HAWKES_BETA,
        horizon_years=horizon_years,
        rng=rng,
    )
    if len(raw_times) > 0:
        event_times = list(raw_times)
        while len(event_times) < 2000:
            extra = simulate_hawkes_exp(
                mu=HAWKES_MU * 1.5,
                alpha=HAWKES_ALPHA,
                beta=HAWKES_BETA,
                horizon_years=horizon_years,
                rng=rng,
            )
            event_times.extend(extra.tolist())
        arr_times = np.sort(np.array(event_times[:2000], dtype=float))
        arr_times = np.clip(arr_times, 0.0, horizon_years - 1e-4)
    else:
        arr_times = np.sort(rng.uniform(0.0, horizon_years, size=2000))

    pareto_alpha = 1.0 / PARETO_XI
    scale_usd = 25_000.0
    total_losses = scale_usd * (rng.pareto(a=pareto_alpha, size=len(arr_times)) + 1.0)

    start_dt = datetime(2021, 11, 23, 0, 0, 0)
    incidents: list[tuple] = []
    primary_asset_choices = rng.choice(asset_ids, size=len(arr_times), replace=True)
    vector_choices = rng.choice(ATTACK_VECTORS, size=len(arr_times), replace=True)

    for t_yr, vector, primary_aid, loss in zip(
        arr_times, vector_choices, primary_asset_choices, total_losses
    ):
        occurred_str = (
            start_dt + timedelta(days=float(t_yr) * 365.25)
        ).isoformat(sep=" ", timespec="seconds")
        weights = rng.dirichlet([0.45, 0.35, 0.20])
        direct_loss = round(float(loss * weights[0]), 2)
        bi_loss = round(float(loss * weights[1]), 2)
        reg_fine = round(float(loss * weights[2]), 2)
        records = int(max(10, round(float(loss / 180.0) * rng.uniform(0.4, 2.2))))

        incidents.append(
            (
                occurred_str,
                str(vector),
                int(primary_aid),
                records,
                direct_loss,
                bi_loss,
                reg_fine,
            )
        )

    with get_connection(db_path) as conn:
        _reset_tables(conn)
        conn.executemany(
            """
            INSERT INTO assets (
                asset_id, hostname, asset_tier, os_family,
                replacement_value, daily_downtime_cost
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            assets,
        )
        conn.executemany(
            """
            INSERT INTO network_edges (
                source_asset_id, target_asset_id, trust_weight
            ) VALUES (?, ?, ?)
            """,
            edges,
        )
        conn.executemany(
            """
            INSERT INTO vulnerabilities (
                cve_id, cvss_base_score, epss_score, published_at, is_kev
            ) VALUES (?, ?, ?, ?, ?)
            """,
            vulns,
        )
        conn.executemany(
            """
            INSERT INTO asset_vulnerabilities (
                asset_id, cve_id, detected_at, patched_at
            ) VALUES (?, ?, ?, ?)
            """,
            asset_vulns,
        )
        conn.executemany(
            """
            INSERT INTO incidents (
                occurred_at, attack_vector, primary_asset_id,
                records_compromised, direct_loss_usd,
                business_interruption_usd, regulatory_fine_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            incidents,
        )
        conn.commit()

    print(
        f"Seeded {db_path}: {len(assets)} assets, {len(edges)} edges, "
        f"{len(vulns)} KEV vulnerabilities, {len(asset_vulns)} asset-vulns, "
        f"{len(incidents)} incidents."
    )


if __name__ == "__main__":
    seed_database()