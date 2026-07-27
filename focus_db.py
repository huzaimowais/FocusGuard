import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FocusDatabase:
    """SQLite helper aligned with the reference database design.

    The current deliverable uses:
    - user
    - focus_session
    - distraction_event
    - score_snapshot
    - detection_config

    The methods below keep a small ergonomic API for the live pipeline while
    storing data in the normalized schema from the design document.
    """

    def __init__(self, db_path: str = "focus_monitor.db") -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._create_schema()
        self.default_user_id = self._ensure_default_user()

    def _create_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('student', 'guardian')),
                email TEXT UNIQUE,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS focus_session (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject_id INTEGER,
                start_time DATETIME NOT NULL,
                end_time DATETIME,
                avg_focus_score REAL,
                min_focus_score REAL,
                total_distraction_sec INTEGER DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'completed')),
                metadata_json TEXT,
                FOREIGN KEY (user_id) REFERENCES user(user_id) ON DELETE CASCADE
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS subject (
                subject_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES user(user_id) ON DELETE CASCADE
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS distraction_event (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                event_type TEXT NOT NULL CHECK(event_type IN ('PHONE', 'LOOKING_AWAY', 'HEAD_DOWN', 'DROWSY')),
                start_time DATETIME NOT NULL,
                duration_sec REAL NOT NULL CHECK(duration_sec > 0),
                score_impact REAL NOT NULL,
                details TEXT,
                FOREIGN KEY (session_id) REFERENCES focus_session(session_id) ON DELETE CASCADE
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recommendation (
                rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                pattern_type TEXT NOT NULL,
                suggestion TEXT NOT NULL,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES user(user_id) ON DELETE CASCADE
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS score_snapshot (
                snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                captured_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                focus_score REAL NOT NULL CHECK(focus_score >= 0 AND focus_score <= 100),
                FOREIGN KEY (session_id) REFERENCES focus_session(session_id) ON DELETE CASCADE
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_config (
                config_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE,
                ear_threshold REAL NOT NULL DEFAULT 0.2,
                drowsy_duration_sec REAL NOT NULL DEFAULT 3.0,
                gaze_away_limit_sec REAL NOT NULL DEFAULT 5.0,
                pitch_threshold_deg REAL NOT NULL,
                yaw_threshold_deg REAL NOT NULL,
                deduction_rate REAL NOT NULL,
                recovery_rate REAL NOT NULL,
                phone_confidence REAL NOT NULL DEFAULT 0.25,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES user(user_id) ON DELETE CASCADE
            )
            """
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_session_user ON focus_session(user_id)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_subject_user ON subject(user_id)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_event_session ON distraction_event(session_id)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_event_type ON distraction_event(event_type)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_recommendation_user ON recommendation(user_id)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_snapshot_session ON score_snapshot(session_id, captured_at)")
        self.conn.commit()

    def _ensure_default_user(self) -> int:
        row = self.conn.execute("SELECT user_id FROM user ORDER BY user_id LIMIT 1").fetchone()
        if row is not None:
            return int(row["user_id"])

        cur = self.conn.execute(
            "INSERT INTO user (name, role) VALUES (?, ?)",
            ("Local Student", "student"),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def upsert_detection_config(self, user_id: int, config: dict[str, Any]) -> None:
        payload = {
            "ear_threshold": float(config.get("ear_threshold", 0.2)),
            "drowsy_duration_sec": float(config.get("drowsy_duration_sec", 3.0)),
            "gaze_away_limit_sec": float(config.get("gaze_away_limit_sec", 5.0)),
            "pitch_threshold_deg": float(config["pitch_threshold_deg"]),
            "yaw_threshold_deg": float(config["yaw_threshold_deg"]),
            "deduction_rate": float(config["deduction_rate"]),
            "recovery_rate": float(config["recovery_rate"]),
            "phone_confidence": float(config.get("phone_confidence", 0.25)),
        }
        self.conn.execute(
            """
            INSERT INTO detection_config (
                user_id, ear_threshold, drowsy_duration_sec, gaze_away_limit_sec,
                pitch_threshold_deg, yaw_threshold_deg, deduction_rate, recovery_rate,
                phone_confidence, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id) DO UPDATE SET
                ear_threshold = excluded.ear_threshold,
                drowsy_duration_sec = excluded.drowsy_duration_sec,
                gaze_away_limit_sec = excluded.gaze_away_limit_sec,
                pitch_threshold_deg = excluded.pitch_threshold_deg,
                yaw_threshold_deg = excluded.yaw_threshold_deg,
                deduction_rate = excluded.deduction_rate,
                recovery_rate = excluded.recovery_rate,
                phone_confidence = excluded.phone_confidence,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                int(user_id),
                payload["ear_threshold"],
                payload["drowsy_duration_sec"],
                payload["gaze_away_limit_sec"],
                payload["pitch_threshold_deg"],
                payload["yaw_threshold_deg"],
                payload["deduction_rate"],
                payload["recovery_rate"],
                payload["phone_confidence"],
            ),
        )
        self.conn.commit()

    def start_session(
        self,
        user_id: Optional[int] = None,
        subject_id: Optional[int] = None,
        start_time: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        ts = start_time or _utc_now_iso()
        metadata_json = json.dumps(metadata or {}, separators=(",", ":"))
        cur = self.conn.execute(
            """
            INSERT INTO focus_session (user_id, subject_id, start_time, metadata_json, status)
            VALUES (?, ?, ?, ?, 'active')
            """,
            (int(user_id or self.default_user_id), subject_id, ts, metadata_json),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def end_session(
        self,
        session_id: int,
        average_focus_score: float,
        min_focus_score: Optional[float] = None,
        total_distraction_sec: Optional[int] = None,
        end_time: Optional[str] = None,
    ) -> None:
        ts = end_time or _utc_now_iso()
        self.conn.execute(
            """
            UPDATE focus_session
            SET end_time = ?,
                avg_focus_score = ?,
                min_focus_score = ?,
                total_distraction_sec = COALESCE(?, total_distraction_sec),
                status = 'completed'
            WHERE session_id = ?
            """,
            (
                ts,
                float(average_focus_score),
                None if min_focus_score is None else float(min_focus_score),
                None if total_distraction_sec is None else int(total_distraction_sec),
                int(session_id),
            ),
        )
        self.conn.commit()

    def log_distraction_event(
        self,
        session_id: int,
        event_type: str,
        start_time: Optional[str] = None,
        duration_sec: float = 0.1,
        score_impact: float = 0.0,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        ts = start_time or _utc_now_iso()
        details_json = json.dumps(details or {}, separators=(",", ":"))
        self.conn.execute(
            """
            INSERT INTO distraction_event (session_id, event_type, start_time, duration_sec, score_impact, details)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                int(session_id),
                event_type,
                ts,
                max(float(duration_sec), 0.1),
                float(score_impact),
                details_json,
            ),
        )
        self.conn.commit()

    def log_snapshot(self, session_id: int, focus_score: float, captured_at: Optional[str] = None) -> None:
        ts = captured_at or _utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO score_snapshot (session_id, captured_at, focus_score)
            VALUES (?, ?, ?)
            """,
            (int(session_id), ts, float(focus_score)),
        )
        self.conn.commit()

    def save_detection_config(self, user_id: Optional[int], config: dict[str, Any]) -> None:
        self.upsert_detection_config(int(user_id or self.default_user_id), config)

    def create_subject(self, name: str, user_id: Optional[int] = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO subject (user_id, name) VALUES (?, ?)",
            (int(user_id or self.default_user_id), name),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def create_recommendation(self, pattern_type: str, suggestion: str, user_id: Optional[int] = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO recommendation (user_id, pattern_type, suggestion) VALUES (?, ?, ?)",
            (int(user_id or self.default_user_id), pattern_type, suggestion),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    # Backward-compatible helper used by the earlier prototype.
    def log_event(
        self,
        session_id: int,
        event_type: str,
        duration: Optional[float] = None,
        details: Optional[dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        mapped_type = {
            "phone_visible_start": "PHONE",
            "phone_visible_end": "PHONE",
            "looking_away_penalty_start": "LOOKING_AWAY",
            "looking_away_end": "LOOKING_AWAY",
            "gaze_away_start": "LOOKING_AWAY",
            "gaze_away_end": "LOOKING_AWAY",
            "drowsiness_penalty_start": "DROWSY",
            "drowsiness_end": "DROWSY",
        }.get(event_type, event_type)
        self.log_distraction_event(
            session_id=session_id,
            event_type=mapped_type,
            start_time=timestamp,
            duration_sec=0.1 if duration is None else duration,
            score_impact=0.0,
            details={"legacy_event_type": event_type, **(details or {})},
        )

    def close(self) -> None:
        self.conn.close()