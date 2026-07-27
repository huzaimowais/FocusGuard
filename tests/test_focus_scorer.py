import unittest
from focus_scorer import FocusScorer


class TestFocusScorer(unittest.TestCase):
    def test_phone_penalty(self):
        scorer = FocusScorer()
        start = scorer.get_score()
        # simulate 2 seconds of phone visible
        for _ in range(20):
            scorer.update(phone_visible=True, is_looking_away=False, ear=0.3, dt=0.1)
        end = scorer.get_score()
        expected_drop = 2.0 * 5.0  # 2s * 5.0 per sec
        self.assertAlmostEqual(start - end, expected_drop, delta=0.6)

    def test_looking_away_penalty_immediate(self):
        cfg = {"looking_away_threshold": 0.0, "looking_away_penalty_per_sec": 2.0}
        scorer = FocusScorer(config=cfg)
        start = scorer.get_score()
        # simulate 1 second of looking away
        for _ in range(10):
            scorer.update(phone_visible=False, is_looking_away=True, ear=0.3, dt=0.1)
        end = scorer.get_score()
        expected_drop = 1.0 * 2.0
        self.assertAlmostEqual(start - end, expected_drop, delta=0.4)

    def test_drowsiness_penalty_immediate(self):
        cfg = {"drowsiness_threshold": 0.0, "drowsiness_penalty_per_sec": 4.0, "ear_threshold": 0.25}
        scorer = FocusScorer(config=cfg)
        start = scorer.get_score()
        # simulate 1 second of low EAR (drowsy)
        for _ in range(10):
            scorer.update(phone_visible=False, is_looking_away=False, ear=0.1, dt=0.1)
        end = scorer.get_score()
        expected_drop = 1.0 * 4.0
        self.assertAlmostEqual(start - end, expected_drop, delta=0.5)

    def test_restore_after_focus(self):
        cfg = {"phone_penalty_per_sec": 5.0, "restore_per_sec": 1.0}
        scorer = FocusScorer(config=cfg)
        # apply 1s phone penalty
        for _ in range(10):
            scorer.update(phone_visible=True, is_looking_away=False, ear=0.3, dt=0.1)
        mid = scorer.get_score()
        # now 2s of focused (no penalty) should restore ~2 points
        for _ in range(20):
            scorer.update(phone_visible=False, is_looking_away=False, ear=0.3, dt=0.1)
        end = scorer.get_score()
        self.assertTrue(end > mid)

    def test_focus_does_not_restore_on_short_blips(self):
        cfg = {"restore_per_sec": 1.0, "focus_restore_threshold": 1.0}
        scorer = FocusScorer(config=cfg)
        scorer.update(phone_visible=True, is_looking_away=False, ear=0.3, dt=0.5)
        mid = scorer.get_score()

        # Short focus blip should not immediately restore the score.
        scorer.update(phone_visible=False, is_looking_away=False, ear=0.3, dt=0.2)
        end = scorer.get_score()

        self.assertLessEqual(end, mid)


if __name__ == "__main__":
    unittest.main()
