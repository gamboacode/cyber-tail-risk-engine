from pathlib import Path
import sqlite3

import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT_DIR / "sql" / "schema.sql"
QUERIES_PATH = ROOT_DIR / "sql" / "feature_extraction.sql"


def _load_sql_statements(sql_path: Path) -> list[str]:
    raw_sql = sql_path.read_text(encoding="utf-8")
    statements = []
    for chunk in raw_sql.split(";"):
        non_comment_lines = [
            line for line in chunk.splitlines() if not line.strip().startswith("--")
        ]
        cleaned = "\n".join(non_comment_lines).strip()
        if cleaned:
            statements.append(cleaned + ";")
    return statements


@pytest.fixture()
def populated_db(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "test_cyber_risk.sqlite"
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON;")
    con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    assets = [
        (1, "core-db-01", 1, "linux", 250000.0, 45000.0),
        (2, "app-srv-01", 2, "linux", 80000.0, 12000.0),
        (3, "edge-gw-01", 3, "linux", 15000.0, 3000.0),
        (4, "workstation-02", 3, "windows", 4000.0, 800.0),
        (5, "isolated-edge-03", 3, "windows", 3500.0, 500.0),
    ]
    con.executemany(
        """
        INSERT INTO assets (
            asset_id, hostname, asset_tier, os_family, replacement_value, daily_downtime_cost
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        assets,
    )

    edges = [
        (3, 2, 0.8),
        (2, 1, 0.9),
        (1, 3, 0.5),
        (4, 4, 0.7),
    ]
    con.executemany(
        """
        INSERT INTO network_edges (source_asset_id, target_asset_id, trust_weight)
        VALUES (?, ?, ?)
        """,
        edges,
    )

    vulns = [
        ("CVE-2024-0001", 9.8, 0.85, "2024-12-15T00:00:00Z", 1),
        ("CVE-2024-0002", 7.5, 0.20, "2024-12-20T00:00:00Z", 0),
    ]
    con.executemany(
        """
        INSERT INTO vulnerabilities (
            cve_id, cvss_base_score, epss_score, published_at, is_kev
        ) VALUES (?, ?, ?, ?, ?)
        """,
        vulns,
    )

    exposures = [
        (1, "CVE-2024-0001", "2025-01-01T00:00:00Z", "2025-01-06T00:00:00Z"),
        (2, "CVE-2024-0002", "2025-01-03T00:00:00Z", None),
        (3, "CVE-2024-0001", "2025-01-02T00:00:00Z", "2025-01-04T00:00:00Z"),
        (3, "CVE-2024-0002", "2025-01-05T00:00:00Z", "2025-01-09T00:00:00Z"),
    ]
    con.executemany(
        """
        INSERT INTO asset_vulnerabilities (asset_id, cve_id, detected_at, patched_at)
        VALUES (?, ?, ?, ?)
        """,
        exposures,
    )

    incidents = [
        (1, "2025-01-01T00:00:00Z", "phishing", 3, 1200, 10000.0, 2500.0, 0.0),
        (2, "2025-01-01T12:00:00Z", "exploit", 2, 8500, 50000.0, 15000.0, 5000.0),
        (3, "2025-01-03T00:00:00Z", "phishing", 4, 300, 15000.0, 1000.0, 0.0),
    ]
    con.executemany(
        """
        INSERT INTO incidents (
            incident_id,
            occurred_at,
            attack_vector,
            primary_asset_id,
            records_compromised,
            direct_loss_usd,
            business_interruption_usd,
            regulatory_fine_usd
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        incidents,
    )

    con.commit()
    try:
        yield con
    finally:
        con.close()


def test_feature_extraction_has_three_queries() -> None:
    statements = _load_sql_statements(QUERIES_PATH)
    assert len(statements) == 3, f"Expected 3 SQL queries, found {len(statements)}"


def test_query1_inter_arrival_deltas(populated_db: sqlite3.Connection) -> None:
    q1 = _load_sql_statements(QUERIES_PATH)[0]
    cur = populated_db.execute(q1)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()

    assert "t_years" in cols
    assert "delta_t_days" in cols
    assert len(rows) == 3

    t_idx = cols.index("t_years")
    dt_idx = cols.index("delta_t_days")

    assert rows[0][t_idx] == pytest.approx(0.0)
    assert rows[0][dt_idx] is None

    prev_t = rows[0][t_idx]
    for row in rows[1:]:
        assert row[t_idx] >= prev_t
        assert row[dt_idx] is not None and row[dt_idx] >= 0.0
        prev_t = row[t_idx]


def test_query2_remediation_by_tier(populated_db: sqlite3.Connection) -> None:
    q2 = _load_sql_statements(QUERIES_PATH)[1]
    cur = populated_db.execute(q2)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()

    assert len(rows) >= 1

    total_idx = cols.index("total_exposure_records")
    patched_idx = cols.index("patched_count")
    open_idx = cols.index("open_unpatched_count")
    pct_idx = cols.index("pct_patched")
    mean_idx = cols.index("mean_days_to_patch")
    min_idx = cols.index("min_days_to_patch")
    max_idx = cols.index("max_days_to_patch")

    for row in rows:
        assert row[patched_idx] + row[open_idx] == row[total_idx]
        assert 0.0 <= row[pct_idx] <= 100.0
        if row[patched_idx] > 0:
            assert row[min_idx] <= row[mean_idx] <= row[max_idx]


def test_query3_blast_radius_cycle_safe_and_complete(populated_db: sqlite3.Connection) -> None:
    q3 = _load_sql_statements(QUERIES_PATH)[2]
    cur = populated_db.execute(q3)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()

    assert len(rows) == 3

    id_idx = cols.index("source_asset_id")
    reach_idx = cols.index("reachable_assets_3hops")
    exp_idx = cols.index("trust_weighted_exposure_3hops")

    by_id = {row[id_idx]: row for row in rows}
    assert set(by_id.keys()) == {3, 4, 5}

    assert by_id[5][reach_idx] == 0
    assert by_id[5][exp_idx] == pytest.approx(0.0)

    assert by_id[3][reach_idx] == 2
    assert by_id[3][exp_idx] > 0.0

    for row in rows:
        assert row[reach_idx] >= 0
        assert row[exp_idx] >= 0.0