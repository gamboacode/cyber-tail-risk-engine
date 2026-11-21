from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "cyber_risk.duckdb"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection, ensuring the parent directory exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Initialize database tables from sql/schema.sql."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as con:
        con.execute(schema_sql)


if __name__ == "__main__":
    init_db()
    print(f"Database initialized successfully at {DEFAULT_DB_PATH}")