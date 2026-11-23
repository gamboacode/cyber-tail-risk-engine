from cyber_tail_risk_engine.db import get_connection, init_db
from scripts.seed_data import seed_database


def test_schema_creation(tmp_path):
    test_db = tmp_path / "test.sqlite"
    init_db(test_db)
    with get_connection(test_db) as con:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    tables = {row[0] for row in rows}
    expected = {
        "assets",
        "network_edges",
        "vulnerabilities",
        "asset_vulnerabilities",
        "incidents",
    }
    assert expected.issubset(tables)


def test_seed_database_idempotent(tmp_path, monkeypatch):
    sample_kev = [
        {"cveID": "CVE-2021-44228", "dateAdded": "2021-12-10"},
        {"cveID": "CVE-2023-23397", "dateAdded": "2023-03-14"},
    ]
    monkeypatch.setattr(
        "scripts.seed_data.fetch_cisa_kev", lambda *args, **kwargs: sample_kev
    )

    test_db = tmp_path / "seeded.sqlite"
    seed_database(db_path=test_db, seed=42, horizon_years=5.0)
    seed_database(db_path=test_db, seed=42, horizon_years=5.0)

    with get_connection(test_db) as con:
        asset_count = con.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
        edge_count = con.execute("SELECT COUNT(*) FROM network_edges").fetchone()[0]
        vuln_count = con.execute("SELECT COUNT(*) FROM vulnerabilities").fetchone()[0]
        incident_count = con.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]

    assert asset_count == 500
    assert edge_count > 0
    assert vuln_count == 2
    assert incident_count == 2000