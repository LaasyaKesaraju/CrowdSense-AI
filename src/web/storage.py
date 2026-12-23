"""
SQLite persistence for the live dashboard.

  events  - one row per alert-level change (the incident log)
  metrics - one sample per second (people, worst-zone CRI, level, FPS),
            used to redraw the dashboard charts after a page reload

Written from the processing thread, read from API request threads, so a
single connection is shared behind a lock.
"""
import sqlite3
import threading
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    source     TEXT,
    level      TEXT NOT NULL,
    prev_level TEXT,
    zone       TEXT,
    score      REAL,
    reason     TEXT,
    action     TEXT,
    people     INTEGER
);
CREATE TABLE IF NOT EXISTS metrics (
    ts      REAL NOT NULL,
    source  TEXT,
    people  INTEGER,
    max_cri REAL,
    level   TEXT,
    fps     REAL
);
CREATE INDEX IF NOT EXISTS idx_metrics_ts ON metrics(ts);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
"""


class Store:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def add_event(self, source, level, prev_level, zone, score, reason, action, people, ts=None):
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (ts, source, level, prev_level, zone, score, reason, action, people) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ts or time.time(), source, level, prev_level,
                 None if zone is None else str(tuple(zone)), score, reason, action, people))
            self._conn.commit()

    def add_metric(self, source, people, max_cri, level, fps, ts=None):
        with self._lock:
            self._conn.execute(
                "INSERT INTO metrics (ts, source, people, max_cri, level, fps) VALUES (?, ?, ?, ?, ?, ?)",
                (ts or time.time(), source, people, max_cri, level, fps))
            self._conn.commit()

    def recent_events(self, limit=50):
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def metrics_since(self, since_ts):
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, people, max_cri, level FROM metrics WHERE ts >= ? ORDER BY ts",
                (since_ts,)).fetchall()
        return [dict(r) for r in rows]

    def close(self):
        with self._lock:
            self._conn.close()
