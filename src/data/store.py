import os
import sqlite3
from typing import Any, Dict

DB_NAME = "sportsbetting.db"


class Store:
    def __init__(self, project_root: str) -> None:
        self.project_root = project_root
        self.db_path = os.path.join(project_root, DB_NAME)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    market_id TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    note TEXT NOT NULL,
                    payload TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def insert_snapshot(self, payload: Dict[str, Any]) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO snapshots (market_id, ts, note, payload) VALUES (?, ?, ?, ?)",
                (
                    payload["market_id"],
                    payload["ts"],
                    payload.get("note", "entry"),
                    __import__("json").dumps(payload),
                ),
            )
            conn.commit()
        finally:
            conn.close()
