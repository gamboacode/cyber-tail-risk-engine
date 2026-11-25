from pathlib import Path
import sqlite3

from cyber_tail_risk_engine.db import get_connection
from scripts.seed_data import seed_database


ROOT_DIR = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT_DIR / "sql" / "schema.sql"


def test_schema_creates_expected_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "schema_check.sqlite"
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA foreign_keys = ON;")
        con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }
        expected = {
            "assets",
            "network_edges",
            "vulnerabilities",
            "asset_vulnerabilities",
            "incidents",
        }
        assert expected.issubset(tables)
    finally:
        con.close()


def test_foreign_keys_enforced_in_connection() -> None:
    with get_connection() as con:
        fk_status = con.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_status == 1


def test_seed_database_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "idempotent_seed.sqlite"

    seed_database(db_path)
    with get_connection(db_path) as con:
        first_counts = {
            table: con.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
            for table in ("assets", "network_edges", "vulnerabilities", "incidents")
        }

    seed_database(db_path)
    with get_connection(db_path) as con:
        second_counts = {
            table: con.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
            for table in ("assets", "network_edges", "vulnerabilities", "incidents")
        }

    assert first_counts == second_counts