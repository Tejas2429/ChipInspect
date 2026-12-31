import json
import sqlite3
from pathlib import Path


class Store:
    def __init__(self, database: Path):
        self.database = database
        database.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""CREATE TABLE IF NOT EXISTS inspections (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, mode TEXT NOT NULL,
                outcome TEXT NOT NULL, filename TEXT NOT NULL, payload TEXT NOT NULL,
                review TEXT)""")
            conn.execute("CREATE INDEX IF NOT EXISTS inspections_time ON inspections(created_at DESC)")
            conn.execute("""CREATE TABLE IF NOT EXISTS review_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_id TEXT NOT NULL REFERENCES inspections(id),
                reviewer TEXT NOT NULL, reviewed_at TEXT NOT NULL,
                origin TEXT NOT NULL, payload TEXT NOT NULL)""")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS review_events_inspection ON review_events(inspection_id, event_id)"
            )
            conn.execute("""INSERT INTO review_events(inspection_id, reviewer, reviewed_at, origin, payload)
                SELECT id, COALESCE(json_extract(review,'$.reviewer'),'legacy-unspecified'),
                COALESCE(json_extract(review,'$.reviewed_at'),created_at),'legacy_snapshot',review
                FROM inspections WHERE review IS NOT NULL AND NOT EXISTS
                (SELECT 1 FROM review_events WHERE inspection_id=inspections.id)""")
            for operation in ["UPDATE", "DELETE"]:
                conn.execute(f"""CREATE TRIGGER IF NOT EXISTS review_events_no_{operation.lower()}
                    BEFORE {operation} ON review_events BEGIN
                    SELECT RAISE(ABORT, 'Review events are append-only'); END""")

    def connect(self):
        conn = sqlite3.connect(self.database, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def add(self, result: dict):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO inspections VALUES (?, ?, ?, ?, ?, ?, NULL)",
                (
                    result["id"],
                    result["created_at"],
                    result["mode"],
                    result["outcome"],
                    result["filename"],
                    json.dumps(result, allow_nan=False),
                ),
            )

    @staticmethod
    def unpack(row):
        result = json.loads(row["payload"])
        result["review"] = json.loads(row["review"]) if row["review"] else None
        return result

    def get(self, inspection_id):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM inspections WHERE id=?", (inspection_id,)).fetchone()
        return self.unpack(row) if row else None

    def list(self, limit=50, offset=0, outcome=None, mode=None, class_name=None):
        conditions, values = [], []
        for name, value in [("outcome", outcome), ("mode", mode)]:
            if value:
                conditions.append(f"{name}=?")
                values.append(value)
        if class_name:
            conditions.append(
                "EXISTS (SELECT 1 FROM json_each(inspections.payload, '$.detections') WHERE json_extract(value, '$.class_name')=?)"
            )
            values.append(class_name)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM inspections" + where, values).fetchone()[0]
            rows = conn.execute(
                "SELECT * FROM inspections" + where + " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                [*values, limit, offset],
            ).fetchall()
        return {"total": total, "items": [self.unpack(row) for row in rows]}

    def review(self, inspection_id, review):
        with self.connect() as conn:
            cursor = conn.execute(
                "UPDATE inspections SET review=? WHERE id=?", (json.dumps(review), inspection_id)
            )
            if cursor.rowcount:
                conn.execute(
                    "INSERT INTO review_events(inspection_id,reviewer,reviewed_at,origin,payload) VALUES(?,?,?,?,?)",
                    (
                        inspection_id,
                        review.get("reviewer", "local-user"),
                        review["reviewed_at"],
                        "review",
                        json.dumps(review),
                    ),
                )
            return cursor.rowcount > 0

    def reviews(self, inspection_id, limit=100):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM review_events WHERE inspection_id=? ORDER BY event_id DESC LIMIT ?",
                (inspection_id, limit),
            ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "origin": r["origin"],
                "reviewer": r["reviewer"],
                "reviewed_at": r["reviewed_at"],
                "review": json.loads(r["payload"]),
            }
            for r in rows
        ]

    def label_snapshot(self, limit=1000, mode=None, offset=0):
        clause = " AND i.mode=?" if mode else ""
        values = [mode, limit, offset] if mode else [limit, offset]
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT i.*, e.event_id AS label_event_id, e.payload AS label_review
                FROM inspections i JOIN review_events e ON e.inspection_id=i.id
                WHERE e.event_id=(SELECT MAX(event_id) FROM review_events WHERE inspection_id=i.id)"""
                + clause
                + " ORDER BY i.created_at DESC,i.id DESC LIMIT ? OFFSET ?",
                values,
            ).fetchall()
        result = []
        for row in rows:
            record = self.unpack(row)
            record["review"] = json.loads(row["label_review"])
            record["review_event_id"] = row["label_event_id"]
            result.append(record)
        return result
