from cyber_tail_risk_engine.db import get_connection, init_db


def test_schema_creation(tmp_path):
    test_db = tmp_path / "test.duckdb"
    init_db(test_db)
    with get_connection(test_db) as con:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    expected = {
        "assets",
        "network_edges",
        "vulnerabilities",
        "asset_vulnerabilities",
        "incidents",
    }
    assert expected.issubset(tables)