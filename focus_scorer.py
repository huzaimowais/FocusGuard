import time
from typing import Optional, Dict, Any, List


class FocusScorer:
    """Stateful focus scoring utility.

    Usage:
        scorer = FocusScorer()
        while capturing:
            dt = time_since_last_frame
            scorer.update(phone_visible=phone_seen,
                          is_looking_away=looking_away,
                          ear=avg_ear,
                          dt=dt)
            score = scorer.get_score()

    The class logs simple events in-memory for later persistence.
    """

    def __init__(self, config: Optional[Dict[str, float]] = None) -> None:
        defaults = {
            "start_score": 100.0,
            "phone_penalty_per_sec": 5.0,
            "looking_away_penalty_per_sec": 2.0,
            "looking_away_threshold": 5.0,  # seconds before penalty
            "drowsiness_penalty_per_sec": 4.0,
            "drowsiness_threshold": 3.0,  # seconds before penalty
            "ear_threshold": 0.2,
            "focus_restore_threshold": 1.0,  # seconds of stable focus before recovery starts
            "restore_per_sec": 1.0,  # regain per second when focused
        }
        self.config = defaults if config is None else {**defaults, **config}

        self.score: float = float(self.config["start_score"])

        # internal timers (seconds)
        self.phone_timer: float = 0.0
        self.looking_away_timer: float = 0.0
        self.drowsiness_timer: float = 0.0
        self.focus_timer: float = 0.0

        # previous-state flags
        self.phone_prev: bool = False
        self.looking_prev: bool = False
        self.drowsy_prev: bool = False

        # simple event log for later DB persisting
        self.events: List[Dict[str, Any]] = []

    def _now(self) -> float:
        return time.time()

    def _log_event(self, event_type: str, timestamp: Optional[float] = None, details: Optional[Dict] = None) -> None:
        if timestamp is None:
            timestamp = self._now()
        self.events.append({"event_type": event_type, "timestamp": timestamp, "details": details or {}})

    def update(self, phone_visible: bool = False, is_looking_away: bool = False, ear: Optional[float] = None, dt: float = 0.033, timestamp: Optional[float] = None) -> None:
        """Update scorer state for the new frame.

        Args:
            phone_visible: whether a phone/person-held-phone was detected this frame
            is_looking_away: whether head-pose detection says user is looking away
            ear: average eye aspect ratio (optional)
            dt: elapsed seconds since last update
            timestamp: optional explicit timestamp for events
        """
        if dt <= 0:
            return

        if timestamp is None:
            timestamp = self._now()

        # Determine drowsy from EAR if provided
        is_drowsy = False
        if ear is not None:
            is_drowsy = ear < float(self.config["ear_threshold"])

        # Phone handling: immediate per-second penalty while visible
        if phone_visible:
            self.phone_timer += dt
            penalty = float(self.config["phone_penalty_per_sec"]) * dt
            self.score -= penalty
            if not self.phone_prev:
                self._log_event("phone_visible_start", timestamp)
            self.phone_prev = True
        else:
            if self.phone_prev:
                self._log_event("phone_visible_end", timestamp, {"duration": self.phone_timer})
            self.phone_timer = 0.0
            self.phone_prev = False

        # Looking away handling: only apply penalty after sustained threshold
        if is_looking_away:
            self.looking_away_timer += dt
            if self.looking_away_timer >= float(self.config["looking_away_threshold"]):
                penalty = float(self.config["looking_away_penalty_per_sec"]) * dt
                self.score -= penalty
                if not self.looking_prev:
                    self._log_event("looking_away_penalty_start", timestamp)
            self.looking_prev = True
        else:
            if self.looking_prev and self.looking_away_timer > 0.0:
                self._log_event("looking_away_end", timestamp, {"duration": self.looking_away_timer})
            self.looking_away_timer = 0.0
            self.looking_prev = False

        # Drowsiness handling: only apply penalty after sustained threshold
        if is_drowsy:
            self.drowsiness_timer += dt
            if self.drowsiness_timer >= float(self.config["drowsiness_threshold"]):
                penalty = float(self.config["drowsiness_penalty_per_sec"]) * dt
                self.score -= penalty
                if not self.drowsy_prev:
                    self._log_event("drowsiness_penalty_start", timestamp)
            self.drowsy_prev = True
        else:
            if self.drowsy_prev and self.drowsiness_timer > 0.0:
                self._log_event("drowsiness_end", timestamp, {"duration": self.drowsiness_timer})
            self.drowsiness_timer = 0.0
            self.drowsy_prev = False

        # Restore points when fully focused
        if (not phone_visible) and (not is_looking_away) and (not is_drowsy):
            self.focus_timer += dt
            if self.focus_timer >= float(self.config["focus_restore_threshold"]):
                self.score += float(self.config["restore_per_sec"]) * dt
        else:
            self.focus_timer = 0.0

        # Clamp
        self.score = max(0.0, min(100.0, self.score))

    def get_score(self) -> float:
        return float(self.score)

    def reset(self) -> None:
        self.score = float(self.config["start_score"])
        self.phone_timer = 0.0
        self.looking_away_timer = 0.0
        self.drowsiness_timer = 0.0
        self.focus_timer = 0.0
        self.phone_prev = False
        self.looking_prev = False
        self.drowsy_prev = False
        self.events = []

    def pop_events(self) -> List[Dict[str, Any]]:
        """Return and clear in-memory events for persistence."""
        ev = list(self.events)
        self.events = []
        return ev
