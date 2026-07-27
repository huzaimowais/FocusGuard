import os
import tempfile
import unittest

from focus_db import FocusDatabase


class TestFocusDatabase(unittest.TestCase):
    def test_session_and_event_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "focus_test.db")
            db = FocusDatabase(db_path)

            db.save_detection_config(
                user_id=None,
                config={
                    "ear_threshold": 0.2,
                    "drowsy_duration_sec": 3.0,
                    "gaze_away_limit_sec": 5.0,
                    "pitch_threshold_deg": 20,
                    "yaw_threshold_deg": 30,
                    "deduction_rate": 1.0,
                    "recovery_rate": 1.0,
                },
            )

            subject_id = db.create_subject("Math", user_id=None)
            rec_id = db.create_recommendation("PHONE_EVERY_15_MIN", "Put the phone away for short study blocks.")

            session_id = db.start_session(metadata={"source": 0})
            db.conn.execute("UPDATE focus_session SET subject_id = ? WHERE session_id = ?", (subject_id, session_id))
            db.log_distraction_event(session_id, "PHONE", duration_sec=1.25, details={"ok": True})
            db.log_snapshot(session_id, 91.5)
            db.end_session(session_id, average_focus_score=91.5, min_focus_score=75.0, total_distraction_sec=1)

            session_row = db.conn.execute(
                "SELECT start_time, end_time, avg_focus_score, min_focus_score, total_distraction_sec, status FROM focus_session WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            self.assertIsNotNone(session_row)
            self.assertIsNotNone(session_row["end_time"])
            self.assertAlmostEqual(float(session_row["avg_focus_score"]), 91.5, places=3)
            self.assertAlmostEqual(float(session_row["min_focus_score"]), 75.0, places=3)
            self.assertEqual(str(session_row["status"]), "completed")

            event_count = db.conn.execute(
                "SELECT COUNT(*) AS c FROM distraction_event WHERE session_id = ?",
                (session_id,),
            ).fetchone()["c"]
            self.assertEqual(int(event_count), 1)

            snapshot_count = db.conn.execute(
                "SELECT COUNT(*) AS c FROM score_snapshot WHERE session_id = ?",
                (session_id,),
            ).fetchone()["c"]
            self.assertEqual(int(snapshot_count), 1)

            subject_row = db.conn.execute(
                "SELECT name FROM subject WHERE subject_id = ?",
                (subject_id,),
            ).fetchone()
            self.assertIsNotNone(subject_row)
            self.assertEqual(subject_row["name"], "Math")

            rec_row = db.conn.execute(
                "SELECT pattern_type, suggestion FROM recommendation WHERE rec_id = ?",
                (rec_id,),
            ).fetchone()
            self.assertIsNotNone(rec_row)
            self.assertEqual(rec_row["pattern_type"], "PHONE_EVERY_15_MIN")

            db.close()


if __name__ == "__main__":
    unittest.main()
