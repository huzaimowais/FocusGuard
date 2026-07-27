import argparse
import json
import sqlite3
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the focus monitoring SQLite database")
    parser.add_argument("--db-path", type=str, default="focus_monitor.db", help="Path to the SQLite database")
    parser.add_argument("--limit", type=int, default=5, help="How many recent rows to show per table")
    return parser.parse_args()


def resolve_db_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate

    script_candidate = Path(__file__).resolve().parent / raw_path
    if script_candidate.exists():
        return script_candidate

    return candidate


def show_schema(conn: sqlite3.Connection) -> None:
    tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    print("Tables:")
    for table in tables:
        print(f"- {table}")


def show_recent_rows(conn: sqlite3.Connection, table: str, limit: int) -> None:
    try:
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY 1 DESC LIMIT ?", (limit,)).fetchall()
    except sqlite3.OperationalError as exc:
        print(f"[{table}] skipped: {exc}")
        return

    print(f"\n[{table}] latest {len(rows)} row(s)")
    for row in rows:
        data = dict(row)
        if "metadata_json" in data and data["metadata_json"]:
            try:
                data["metadata_json"] = json.loads(data["metadata_json"])
            except json.JSONDecodeError:
                pass
        if "details" in data and data["details"]:
            try:
                data["details"] = json.loads(data["details"])
            except json.JSONDecodeError:
                pass
        print(json.dumps(data, indent=2, default=str))


def main() -> None:
    args = parse_args()
    db_path = resolve_db_path(args.db_path)
    if not db_path.exists():
        raise SystemExit(
            f"Database not found: {db_path}\n"
            f"Run the camera pipeline first with --db-path {args.db_path}, or pass the exact path to an existing .db file."
        )

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        show_schema(conn)
        for table in ["user", "subject", "detection_config", "focus_session", "distraction_event", "score_snapshot", "recommendation"]:
            show_recent_rows(conn, table, args.limit)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
