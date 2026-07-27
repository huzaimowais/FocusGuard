import argparse
import json
import os
import sqlite3
import threading
import time
from typing import Any, Optional

import cv2
import mediapipe as mp
from flask import Flask, Response, jsonify, render_template_string, request
from flask_cors import CORS
from ultralytics import YOLO

from focus_db import FocusDatabase
from focus_scorer import FocusScorer
from test_mediapipe import calculate_ear, ensure_model_asset, get_face_landmarks, get_head_pose, open_camera


HTML_PAGE = """
<!doctype html>
<html lang="en">
    <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>Focus Monitor Dashboard</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
        <style>
            :root {
                --bg: #07111f;
                --panel: rgba(13, 23, 40, 0.9);
                --panel-2: rgba(15, 33, 58, 0.92);
                --line: rgba(148, 163, 184, 0.18);
                --text: #e5eefc;
                --muted: #94a3b8;
                --accent: #7dd3fc;
                --accent-2: #34d399;
                --warn: #f97316;
                --danger: #fb7185;
                --shadow: 0 24px 80px rgba(0, 0, 0, 0.35);
            }
            * { box-sizing: border-box; }
            body {
                margin: 0;
                color: var(--text);
                font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                background:
                    radial-gradient(circle at top left, rgba(45, 212, 191, 0.16), transparent 28%),
                    radial-gradient(circle at 80% 10%, rgba(125, 211, 252, 0.18), transparent 24%),
                    linear-gradient(180deg, #030712 0%, var(--bg) 100%);
                min-height: 100vh;
            }
            .shell { max-width: 1440px; margin: 0 auto; padding: 24px; }
            .hero {
                display: grid;
                grid-template-columns: 1.2fr 0.8fr;
                gap: 20px;
                margin-bottom: 20px;
            }
            .panel {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 24px;
                box-shadow: var(--shadow);
                backdrop-filter: blur(16px);
            }
            .hero-main { padding: 28px; position: relative; overflow: hidden; }
            .hero-main:before {
                content: "";
                position: absolute;
                inset: -80px -100px auto auto;
                width: 240px;
                height: 240px;
                background: radial-gradient(circle, rgba(125, 211, 252, 0.22), transparent 70%);
                pointer-events: none;
            }
            .eyebrow { letter-spacing: 0.16em; text-transform: uppercase; font-size: 12px; color: var(--muted); }
            h1 { margin: 10px 0 10px; font-size: clamp(30px, 3.5vw, 48px); line-height: 1.05; }
            .lede { max-width: 62ch; color: #cbd5e1; line-height: 1.6; margin: 0; }
            .toolbar { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 22px; }
            .btn {
                appearance: none;
                border: 0;
                border-radius: 14px;
                padding: 12px 18px;
                font-weight: 700;
                cursor: pointer;
                transition: transform .15s ease, filter .15s ease, opacity .15s ease;
            }
            .btn:hover { transform: translateY(-1px); filter: brightness(1.04); }
            .btn:active { transform: translateY(0); }
            .btn.primary { background: linear-gradient(135deg, #7dd3fc, #34d399); color: #04111f; }
            .btn.secondary { background: rgba(148, 163, 184, 0.14); color: var(--text); border: 1px solid var(--line); }
            .btn.danger { background: linear-gradient(135deg, #fb7185, #f97316); color: white; }
            .hero-side { padding: 22px; display: grid; gap: 14px; }
            .metric-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
            .metric {
                padding: 16px;
                border-radius: 18px;
                background: var(--panel-2);
                border: 1px solid var(--line);
            }
            .metric .label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; }
            .metric .value { margin-top: 10px; font-size: 30px; font-weight: 800; }
            .metric .sub { margin-top: 6px; color: #cbd5e1; font-size: 13px; }
            .status-row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; }
            .pill {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                padding: 10px 14px;
                border-radius: 999px;
                background: rgba(148, 163, 184, 0.12);
                border: 1px solid var(--line);
                color: var(--text);
                font-weight: 700;
                font-size: 13px;
            }
            .pill:before {
                content: "";
                width: 10px;
                height: 10px;
                border-radius: 999px;
                background: #64748b;
            }
            .pill.good:before { background: var(--accent-2); }
            .pill.warn:before { background: var(--warn); }
            .pill.bad:before { background: var(--danger); }
            .status-dot { display: inline-flex; align-items: center; gap: 8px; }
            .status-dot:before { content: ""; width: 10px; height: 10px; border-radius: 999px; background: #64748b; box-shadow: 0 0 0 5px rgba(100, 116, 139, 0.12); }
            .status-dot.running:before { background: var(--accent-2); box-shadow: 0 0 0 5px rgba(52, 211, 153, 0.15); }
            .status-dot.stopped:before { background: #fb7185; box-shadow: 0 0 0 5px rgba(251, 113, 133, 0.15); }
            .dashboard {
                display: grid;
                grid-template-columns: 1.3fr 0.7fr;
                gap: 20px;
                margin-bottom: 20px;
            }
            .card { padding: 20px; }
            .card h2 { margin: 0 0 14px; font-size: 18px; }
            .video-frame {
                overflow: hidden;
                border-radius: 20px;
                border: 1px solid var(--line);
                background: #000;
            }
            .video-frame img { display: block; width: 100%; aspect-ratio: 16 / 10; object-fit: cover; }
            .score-ring {
                display: grid;
                place-items: center;
                aspect-ratio: 1;
                border-radius: 24px;
                background:
                    radial-gradient(circle at center, rgba(7, 17, 31, 0.35) 0 58%, transparent 59%),
                    conic-gradient(var(--accent-2) 0deg, var(--accent) 180deg, rgba(148, 163, 184, 0.14) 180deg 360deg);
                padding: 24px;
            }
            .score-core {
                width: 100%; height: 100%; border-radius: 20px; display: grid; place-items: center;
                background: linear-gradient(180deg, rgba(15, 23, 42, 0.95), rgba(2, 6, 23, 0.9));
                border: 1px solid var(--line);
                text-align: center;
            }
            .score-core .big { font-size: clamp(46px, 6vw, 72px); font-weight: 900; line-height: 1; }
            .score-core .small { margin-top: 8px; color: var(--muted); }
            .chart-wrap { height: 320px; }
            .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
            .list { display: grid; gap: 10px; }
            .event {
                padding: 14px 16px;
                border-radius: 16px;
                background: rgba(15, 23, 42, 0.66);
                border: 1px solid var(--line);
            }
            .event .top { display: flex; justify-content: space-between; gap: 12px; align-items: center; }
            .event .type { font-weight: 700; }
            .event .meta { color: var(--muted); font-size: 13px; margin-top: 6px; }
            .sessions { overflow: auto; max-height: 360px; }
            table { width: 100%; border-collapse: collapse; }
            th, td { text-align: left; padding: 12px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
            th { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .08em; position: sticky; top: 0; background: rgba(7, 17, 31, 0.95); }
            td { color: #e2e8f0; font-size: 14px; }
            .muted { color: var(--muted); }
            .foot { margin-top: 18px; color: var(--muted); font-size: 13px; }
            @media (max-width: 1080px) {
                .hero, .dashboard, .grid-2 { grid-template-columns: 1fr; }
            }
        </style>
    </head>
    <body>
        <div class="shell">
            <section class="hero">
                <div class="panel hero-main">
                    <div class="eyebrow">Step 6 Dashboard</div>
                    <h1>Focus Monitor Dashboard</h1>
                    <p class="lede">
                        This dashboard presents the live camera feed, real-time focus score, session timer, and recent event history.
                        Use it to run the study session, observe distractions as they happen, and review the last recorded sessions.
                    </p>
                    <div class="toolbar">
                        <button class="btn primary" onclick="startSession()">Start Session</button>
                        <button class="btn danger" onclick="stopSession()">Stop Session</button>
                        <button class="btn secondary" onclick="refreshAll()">Refresh</button>
                    </div>
                    <div class="foot" id="backend-note">Backend connected: waiting for status...</div>
                </div>

                <div class="panel hero-side">
                    <div class="metric-grid">
                        <div class="metric">
                            <div class="label">Status</div>
                            <div class="value status-dot stopped" id="status">Stopped</div>
                            <div class="sub" id="session-id">Session: -</div>
                        </div>
                        <div class="metric">
                            <div class="label">Timer</div>
                            <div class="value" id="timer">00:00</div>
                            <div class="sub">Current session uptime</div>
                        </div>
                        <div class="metric">
                            <div class="label">Average Focus</div>
                            <div class="value" id="average-focus">100%</div>
                            <div class="sub">Rolling session average</div>
                        </div>
                        <div class="metric">
                            <div class="label">Events</div>
                            <div class="value" id="events-count">0</div>
                            <div class="sub">Recent distraction events</div>
                        </div>
                    </div>
                    <div class="status-row">
                        <div class="pill good" id="pill-focus">Focused</div>
                        <div class="pill good" id="pill-awake">Awake</div>
                        <div class="pill good" id="pill-looking">Looking forward</div>
                        <div class="pill" id="pill-phone">No phone</div>
                        <div class="pill" id="pill-ear">EAR: -</div>
                    </div>
                </div>
            </section>

            <section class="dashboard">
                <div class="panel card">
                    <h2>Live Video</h2>
                    <div class="video-frame">
                        <img src="/video_feed" alt="Live camera feed" />
                    </div>
                </div>

                <div class="panel card">
                    <h2>Focus Gauge</h2>
                    <div class="score-ring" id="ring">
                        <div class="score-core">
                            <div>
                                <div class="big" id="focus-score">100</div>
                                <div class="small">Current focus score</div>
                            </div>
                        </div>
                    </div>
                    <div class="foot">Score updates are pulled from the backend every second.</div>
                </div>
            </section>

            <section class="grid-2">
                <div class="panel card">
                    <h2>Focus Score Over Time</h2>
                    <div class="chart-wrap"><canvas id="focusChart"></canvas></div>
                </div>

                <div class="panel card">
                    <h2>Recent Events</h2>
                    <div class="list" id="event-list"></div>
                </div>
            </section>

            <section class="panel card sessions" style="margin-top:20px;">
                <h2>Historical Sessions</h2>
                <table>
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Status</th>
                            <th>Start</th>
                            <th>End</th>
                            <th>Avg Focus</th>
                            <th>Min Focus</th>
                            <th>Distraction Time</th>
                        </tr>
                    </thead>
                    <tbody id="session-table"></tbody>
                </table>
            </section>
        </div>

        <script>
            const scoreHistory = [];
            const timeLabels = [];
            let chart;
            let activeStartedAt = null;

            function pad(n) {
                return String(n).padStart(2, '0');
            }

            function formatDuration(seconds) {
                seconds = Math.max(0, Math.floor(seconds || 0));
                const minutes = Math.floor(seconds / 60);
                const remaining = seconds % 60;
                return `${pad(minutes)}:${pad(remaining)}`;
            }

            function setScore(value) {
                const score = Math.max(0, Math.min(100, Number(value || 0)));
                document.getElementById('focus-score').textContent = score.toFixed(0);
                const degree = score * 3.6;
                document.getElementById('ring').style.background = `radial-gradient(circle at center, rgba(7, 17, 31, 0.35) 0 58%, transparent 59%), conic-gradient(var(--accent-2) 0deg, var(--accent) ${degree}deg, rgba(148, 163, 184, 0.14) ${degree}deg 360deg)`;
            }

            function appendChartPoint(value) {
                const score = Math.max(0, Math.min(100, Number(value || 0)));
                const now = new Date();
                timeLabels.push(now.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', second: '2-digit'}));
                scoreHistory.push(score);
                if (timeLabels.length > 60) {
                    timeLabels.shift();
                    scoreHistory.shift();
                }
                chart.data.labels = [...timeLabels];
                chart.data.datasets[0].data = [...scoreHistory];
                chart.update('none');
            }

            function renderEvents(events) {
                const container = document.getElementById('event-list');
                if (!events.length) {
                    container.innerHTML = '<div class="event"><div class="type">No events yet</div><div class="meta">Start a session to begin logging distractions.</div></div>';
                    return;
                }
                container.innerHTML = events.map((event) => {
                    const details = event.details ? JSON.stringify(event.details) : '{}';
                    return `
                        <div class="event">
                            <div class="top">
                                <div class="type">${event.event_type}</div>
                                <div class="muted">${Number(event.duration_sec || 0).toFixed(1)}s</div>
                            </div>
                            <div class="meta">Session ${event.session_id} · ${event.start_time}</div>
                            <div class="meta"><code>${details}</code></div>
                        </div>`;
                }).join('');
            }

            function renderSessions(rows) {
                const tbody = document.getElementById('session-table');
                if (!rows.length) {
                    tbody.innerHTML = '<tr><td colspan="7" class="muted">No saved sessions yet</td></tr>';
                    return;
                }
                tbody.innerHTML = rows.map((row) => `
                    <tr>
                        <td>${row.session_id}</td>
                        <td>${row.status}</td>
                        <td>${row.start_time || '-'}</td>
                        <td>${row.end_time || '-'}</td>
                        <td>${row.avg_focus_score != null ? Number(row.avg_focus_score).toFixed(1) : '-'}</td>
                        <td>${row.min_focus_score != null ? Number(row.min_focus_score).toFixed(1) : '-'}</td>
                        <td>${row.total_distraction_sec != null ? Number(row.total_distraction_sec).toFixed(0) + 's' : '-'}</td>
                    </tr>`).join('');
            }

            function updatePill(id, text, kind) {
                const pill = document.getElementById(id);
                pill.textContent = text;
                pill.classList.remove('good', 'warn', 'bad');
                if (kind) {
                    pill.classList.add(kind);
                }
            }

            async function refreshAll() {
                const current = await fetch('/api/session/current').then(r => r.json());
                const events = await fetch('/api/events/recent?limit=8').then(r => r.json());
                const sessions = await fetch('/api/sessions?limit=8').then(r => r.json());

                document.getElementById('status').textContent = current.running ? 'Running' : 'Stopped';
                document.getElementById('status').classList.toggle('running', !!current.running);
                document.getElementById('status').classList.toggle('stopped', !current.running);
                document.getElementById('session-id').textContent = `Session: ${current.session_id ?? '-'}`;
                document.getElementById('average-focus').textContent = `${Number(current.average_focus_score || 0).toFixed(1)}%`;
                document.getElementById('events-count').textContent = String(events.length);
                document.getElementById('backend-note').textContent = current.error ? `Backend warning: ${current.error}` : 'Backend connected and ready.';
                updatePill('pill-focus', current.focus_label || (current.focus_score >= 70 ? 'Focused' : 'Unfocused'), current.focus_score >= 70 ? 'good' : 'warn');
                updatePill('pill-awake', current.eye_label || (current.drowsy ? 'Drowsy' : 'Awake'), current.drowsy ? 'warn' : 'good');
                updatePill('pill-looking', current.gaze_label || (current.looking_away ? 'Looking away' : 'Looking forward'), current.looking_away ? 'bad' : 'good');
                updatePill('pill-phone', current.phone_visible ? 'Phone visible' : 'No phone', current.phone_visible ? 'warn' : 'good');
                updatePill('pill-ear', current.ear != null ? `EAR: ${Number(current.ear).toFixed(2)}` : 'EAR: -', current.drowsy ? 'warn' : 'good');

                if (current.running && current.started_at) {
                    activeStartedAt = current.started_at * 1000;
                } else if (!current.running) {
                    activeStartedAt = null;
                }

                setScore(current.focus_score || 0);
                appendChartPoint(current.focus_score || 0);
                renderEvents(events);
                renderSessions(sessions);
            }

            async function startSession() {
                await fetch('/api/session/start', { method: 'POST' });
                await refreshAll();
            }

            async function stopSession() {
                await fetch('/api/session/stop', { method: 'POST' });
                await refreshAll();
            }

            function updateTimer() {
                if (!activeStartedAt) {
                    document.getElementById('timer').textContent = '00:00';
                    return;
                }
                document.getElementById('timer').textContent = formatDuration((Date.now() - activeStartedAt) / 1000);
            }

            window.addEventListener('DOMContentLoaded', () => {
                const ctx = document.getElementById('focusChart');
                chart = new Chart(ctx, {
                    type: 'line',
                    data: {
                        labels: [],
                        datasets: [{
                            label: 'Focus Score',
                            data: [],
                            borderColor: '#7dd3fc',
                            backgroundColor: 'rgba(125, 211, 252, 0.15)',
                            fill: true,
                            tension: 0.35,
                            pointRadius: 0,
                            borderWidth: 3,
                        }],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        animation: false,
                        scales: {
                            x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.12)' } },
                            y: { min: 0, max: 100, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.12)' } },
                        },
                        plugins: {
                            legend: { labels: { color: '#e5eefc' } },
                            tooltip: { enabled: true },
                        },
                    },
                });

                refreshAll();
                setInterval(refreshAll, 1500);
                setInterval(updateTimer, 1000);
            });
        </script>
    </body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flask backend for the focus monitoring project")
    parser.add_argument("--source", type=int, default=0, help="Camera index")
    parser.add_argument("--model-asset", type=str, default="face_landmarker.task", help="Path to the MediaPipe model asset")
    parser.add_argument("--phone-model", type=str, default="yolov8n.pt", help="Path to the YOLO phone model")
    parser.add_argument("--phone-confidence", type=float, default=0.25, help="Confidence threshold for phone detection")
    parser.add_argument("--camera-backend", type=str, default="auto", choices=["auto", "dshow", "msmf", "any"], help="OpenCV backend to try")
    parser.add_argument("--scan-sources", action="store_true", help="Try nearby camera indices if the requested one fails")
    parser.add_argument("--ear-threshold", type=float, default=0.2, help="EAR threshold for drowsiness")
    parser.add_argument("--yaw-threshold", type=float, default=30.0, help="Yaw angle threshold for looking away")
    parser.add_argument("--pitch-threshold", type=float, default=20.0, help="Pitch angle threshold for looking down")
    parser.add_argument("--db-path", type=str, default="focus_monitor.db", help="SQLite database path")
    parser.add_argument("--disable-db", action="store_true", help="Disable SQLite logging")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Flask host")
    parser.add_argument("--port", type=int, default=5000, help="Flask port")
    parser.add_argument("--debug", action="store_true", help="Run Flask in debug mode")
    return parser.parse_args()


def query_recent_sessions(db_path: str, limit: int = 5) -> list[dict[str, Any]]:
    if not os.path.exists(db_path):
        return []

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT session_id, start_time, end_time, avg_focus_score, min_focus_score,
                   total_distraction_sec, status, metadata_json
            FROM focus_session
            ORDER BY session_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            if item.get("metadata_json"):
                try:
                    item["metadata_json"] = json.loads(item["metadata_json"])
                except Exception:
                    pass
            result.append(item)
        return result
    finally:
        conn.close()


class LiveFocusService:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False
        self._started_at: Optional[float] = None
        self._session_id: Optional[int] = None
        self._summary: dict[str, Any] = {}
        self._error: Optional[str] = None
        self._latest_frame_jpeg: Optional[bytes] = None
        self._latest_score = 100.0
        self._average_score = 100.0
        self._min_score = 100.0
        self._last_ear: Optional[float] = None
        self._is_looking_away = False
        self._is_drowsy = False
        self._phone_visible = False
        self._focus_label = "Focused"
        self._eye_label = "Awake"
        self._gaze_label = "Looking forward"
        self._focus_sum = 0.0
        self._focus_samples = 0
        self._last_frame_time: Optional[float] = None

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._running:
                return {"running": True, "session_id": self._session_id}
            self._stop_event.clear()
            self._error = None
            self._summary = {}
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            self._running = True
            self._started_at = time.time()
            return {"running": True, "session_id": self._session_id}

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=10)
        with self._lock:
            self._running = False
            self._thread = None
            summary = dict(self._summary)
            if self._error:
                summary["error"] = self._error
            return summary or self.current_state()

    def current_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "session_id": self._session_id,
                "focus_score": self._latest_score,
                "ear": self._last_ear,
                "average_focus_score": self._average_score,
                "min_focus_score": self._min_score,
                "looking_away": self._is_looking_away,
                "drowsy": self._is_drowsy,
                "phone_visible": self._phone_visible,
                "focus_label": self._focus_label,
                "eye_label": self._eye_label,
                "gaze_label": self._gaze_label,
                "started_at": self._started_at,
                "error": self._error,
            }

    def get_frame(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_frame_jpeg

    def _finalize_session(self, db: Optional[FocusDatabase]) -> None:
        if db is None or self._session_id is None:
            return

        total_distraction_sec = int(
            sum(
                row[0]
                for row in db.conn.execute(
                    "SELECT duration_sec FROM distraction_event WHERE session_id = ?",
                    (self._session_id,),
                ).fetchall()
            )
        )

        db.end_session(
            session_id=self._session_id,
            average_focus_score=self._average_score,
            min_focus_score=self._min_score,
            total_distraction_sec=total_distraction_sec,
        )
        db.close()

        with self._lock:
            self._summary = {
                "running": False,
                "session_id": self._session_id,
                "average_focus_score": self._average_score,
                "min_focus_score": self._min_score,
                "total_distraction_sec": total_distraction_sec,
            }

    def _run(self) -> None:
        capture = None
        face_landmarker = None
        db: Optional[FocusDatabase] = None
        session_id: Optional[int] = None
        scorer = FocusScorer()
        last_time = time.time()
        smoothed_pitch = 0.0
        smoothed_yaw = 0.0
        pose_alpha = 0.18
        effective_yaw_threshold = max(40.0, float(self.args.yaw_threshold) * 1.4)
        effective_pitch_threshold = max(28.0, float(self.args.pitch_threshold) * 1.4)

        drowsiness_counter = 0
        phone_event_active = False
        phone_event_start = 0.0
        look_away_event_active = False
        look_away_event_start = 0.0
        drowsy_event_active = False
        drowsy_event_start = 0.0

        try:
            model_asset_path = ensure_model_asset(self.args.model_asset)
            base_options = mp.tasks.BaseOptions(model_asset_path=model_asset_path)
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_faces=1,
            )
            face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

            phone_model = YOLO(self.args.phone_model)
            capture, opened_source, opened_backend = open_camera(self.args.source, self.args.camera_backend, self.args.scan_sources)

            if not self.args.disable_db:
                db = FocusDatabase(self.args.db_path)
                session_id = db.start_session(
                    metadata={
                        "source": opened_source,
                        "backend": opened_backend,
                        "yaw_threshold": self.args.yaw_threshold,
                        "pitch_threshold": self.args.pitch_threshold,
                        "ear_threshold": self.args.ear_threshold,
                        "phone_confidence": self.args.phone_confidence,
                    }
                )
                db.save_detection_config(
                    user_id=None,
                    config={
                        "ear_threshold": self.args.ear_threshold,
                        "drowsy_duration_sec": 3.0,
                        "gaze_away_limit_sec": 5.0,
                        "pitch_threshold_deg": self.args.pitch_threshold,
                        "yaw_threshold_deg": self.args.yaw_threshold,
                        "deduction_rate": 1.0,
                        "recovery_rate": 1.0,
                    },
                )

            with self._lock:
                self._session_id = session_id

            while not self._stop_event.is_set():
                success, frame = capture.read()
                if not success:
                    self._error = "Failed to read frame from camera"
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                results = face_landmarker.detect(mp_image)

                current_time = time.time()
                dt = current_time - last_time
                last_time = current_time
                fps = 1.0 / max(dt, 1e-6)

                h, w, _ = frame.shape
                face_landmarks = get_face_landmarks(results)

                pitch = yaw = roll = 0.0
                avg_ear = 0.0
                is_drowsy = False
                is_looking_away = False

                if face_landmarks is not None:
                    pitch, yaw, roll = get_head_pose(face_landmarks)
                    right_eye = [
                        (face_landmarks[33].x * w, face_landmarks[33].y * h),
                        (face_landmarks[160].x * w, face_landmarks[160].y * h),
                        (face_landmarks[158].x * w, face_landmarks[158].y * h),
                        (face_landmarks[133].x * w, face_landmarks[133].y * h),
                        (face_landmarks[153].x * w, face_landmarks[153].y * h),
                        (face_landmarks[144].x * w, face_landmarks[144].y * h),
                    ]
                    left_eye = [
                        (face_landmarks[362].x * w, face_landmarks[362].y * h),
                        (face_landmarks[385].x * w, face_landmarks[385].y * h),
                        (face_landmarks[387].x * w, face_landmarks[387].y * h),
                        (face_landmarks[263].x * w, face_landmarks[263].y * h),
                        (face_landmarks[373].x * w, face_landmarks[373].y * h),
                        (face_landmarks[380].x * w, face_landmarks[380].y * h),
                    ]
                    avg_ear = (calculate_ear(right_eye) + calculate_ear(left_eye)) / 2

                    is_drowsy = avg_ear < float(self.args.ear_threshold)
                    if is_drowsy:
                        drowsiness_counter += 1
                    else:
                        drowsiness_counter = max(0, drowsiness_counter - 1)

                    smoothed_pitch = (1.0 - pose_alpha) * smoothed_pitch + pose_alpha * pitch
                    smoothed_yaw = (1.0 - pose_alpha) * smoothed_yaw + pose_alpha * yaw
                    is_looking_away = abs(smoothed_yaw) > effective_yaw_threshold or abs(smoothed_pitch) > effective_pitch_threshold

                phone_results = phone_model.predict(frame, conf=float(self.args.phone_confidence), verbose=False)
                phone_visible = False
                phone_boxes: list[tuple[int, int, int, int]] = []
                for box in phone_results[0].boxes:
                    class_id = int(box.cls[0]) if box.cls is not None else -1
                    if class_id == 67:
                        phone_visible = True
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        phone_boxes.append((x1, y1, x2, y2))

                scorer.update(phone_visible=phone_visible, is_looking_away=is_looking_away, ear=avg_ear if face_landmarks is not None else None, dt=dt)
                focus_score = scorer.get_score()

                # Lightweight runtime logging for debugging dashboard values
                try:
                    print(f"[LiveFocus] dt={dt:.3f} ear={avg_ear:.3f} drowsy={is_drowsy} looking_away={is_looking_away} phone={phone_visible} score={focus_score:.1f}")
                except Exception:
                    # Avoid any logging error breaking the loop
                    pass

                with self._lock:
                    self._latest_score = focus_score
                    self._last_ear = avg_ear if face_landmarks is not None else None
                    self._focus_sum += focus_score
                    self._focus_samples += 1
                    self._average_score = self._focus_sum / max(self._focus_samples, 1)
                    self._min_score = min(self._min_score, focus_score)
                    self._last_frame_time = current_time
                    self._is_looking_away = is_looking_away
                    self._is_drowsy = is_drowsy
                    self._phone_visible = phone_visible
                    self._focus_label = "Focused" if (not is_looking_away and not is_drowsy and not phone_visible) else "Unfocused"
                    self._eye_label = "Awake" if not is_drowsy else "Drowsy"
                    self._gaze_label = "Looking forward" if not is_looking_away else "Looking away"

                if db is not None and session_id is not None:
                    db.log_snapshot(session_id, focus_score)

                if db is not None and session_id is not None:
                    if phone_visible and not phone_event_active:
                        phone_event_active = True
                        phone_event_start = current_time
                        db.log_distraction_event(session_id, "PHONE", start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(current_time)), duration_sec=0.1, score_impact=0.0, details={"state": "start"})
                    elif (not phone_visible) and phone_event_active:
                        phone_event_active = False
                        db.log_distraction_event(session_id, "PHONE", start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(phone_event_start)), duration_sec=max(current_time - phone_event_start, 0.1), score_impact=0.0, details={"state": "end"})

                    if is_looking_away and not look_away_event_active:
                        look_away_event_active = True
                        look_away_event_start = current_time
                        db.log_distraction_event(session_id, "LOOKING_AWAY", start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(current_time)), duration_sec=0.1, score_impact=0.0, details={"yaw": smoothed_yaw, "pitch": smoothed_pitch, "state": "start"})
                    elif (not is_looking_away) and look_away_event_active:
                        look_away_event_active = False
                        db.log_distraction_event(session_id, "LOOKING_AWAY", start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(look_away_event_start)), duration_sec=max(current_time - look_away_event_start, 0.1), score_impact=0.0, details={"yaw": smoothed_yaw, "pitch": smoothed_pitch, "state": "end"})

                    if is_drowsy and not drowsy_event_active:
                        drowsy_event_active = True
                        drowsy_event_start = current_time
                        db.log_distraction_event(session_id, "DROWSY", start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(current_time)), duration_sec=0.1, score_impact=0.0, details={"ear": avg_ear, "state": "start"})
                    elif (not is_drowsy) and drowsy_event_active:
                        drowsy_event_active = False
                        db.log_distraction_event(session_id, "DROWSY", start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(drowsy_event_start)), duration_sec=max(current_time - drowsy_event_start, 0.1), score_impact=0.0, details={"ear": avg_ear, "state": "end"})

                for landmark in face_landmarks or []:
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

                for x1, y1, x2, y2 in phone_boxes:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                    cv2.putText(frame, "PHONE", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Focus: {focus_score:.0f}%", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 3)
                cv2.putText(frame, f"Pitch: {pitch:.1f}  Yaw: {yaw:.1f}  Roll: {roll:.1f}", (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                if face_landmarks is None:
                    cv2.putText(frame, "No face detected", (10, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                ok, buffer = cv2.imencode(".jpg", frame)
                if ok:
                    with self._lock:
                        self._latest_frame_jpeg = buffer.tobytes()

        except Exception as exc:
            self._error = str(exc)
            try:
                print(f"[LiveFocus] exception: {exc}")
            except Exception:
                pass
        finally:
            if capture is not None:
                capture.release()
            if face_landmarker is not None:
                face_landmarker.close()
            if db is not None:
                try:
                    self._finalize_session(db)
                except Exception as exc:
                    self._error = f"{self._error or 'session finalize failed'}: {exc}"
            with self._lock:
                self._running = False
                self._thread = None


def create_app(args: argparse.Namespace) -> Flask:
    app = Flask(__name__)
    CORS(app)
    service = LiveFocusService(args)

    def ensure_started() -> None:
        state = service.current_state()
        if not state["running"]:
            service.start()

    @app.get("/")
    def index() -> str:
        return render_template_string(HTML_PAGE)

    @app.post("/api/session/start")
    def start_session() -> tuple[Any, int]:
        return jsonify(service.start()), 200

    @app.post("/api/session/stop")
    def stop_session() -> tuple[Any, int]:
        return jsonify(service.stop()), 200

    @app.get("/api/session/current")
    def current_session() -> tuple[Any, int]:
        return jsonify(service.current_state()), 200

    @app.get("/api/sessions")
    def session_history() -> tuple[Any, int]:
        limit = int(request.args.get("limit", 5))
        return jsonify(query_recent_sessions(args.db_path, limit=limit)), 200

    @app.get("/api/events/recent")
    def recent_events() -> tuple[Any, int]:
        limit = int(request.args.get("limit", 20))
        conn = sqlite3.connect(args.db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT event_id, session_id, event_type, start_time, duration_sec, score_impact, details
                FROM distraction_event
                ORDER BY event_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            payload = []
            for row in rows:
                item = dict(row)
                if item.get("details"):
                    try:
                        item["details"] = json.loads(item["details"])
                    except Exception:
                        pass
                payload.append(item)
            return jsonify(payload), 200
        finally:
            conn.close()

    @app.get("/video_feed")
    def video_feed() -> Response:
        ensure_started()

        def generate_frames() -> Any:
            while True:
                frame = service.get_frame()
                if frame is None:
                    if not service.current_state()["running"]:
                        break
                    time.sleep(0.05)
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"

        return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def main() -> None:
    args = parse_args()
    app = create_app(args)
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()