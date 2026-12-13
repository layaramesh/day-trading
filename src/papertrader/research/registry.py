"""Experiment registry: every run is recorded so any result can be reproduced.

The final holdout can be opened once per strategy version. Opening it again
for the same version is refused; changing the strategy means a new version,
which must pass every gate again.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import subprocess
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    git_commit TEXT NOT NULL,
    git_dirty INTEGER NOT NULL,
    strategy_id TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    params TEXT NOT NULL,
    symbols TEXT NOT NULL,
    data_hash TEXT NOT NULL,
    start TEXT NOT NULL,
    end TEXT NOT NULL,
    seed INTEGER,
    cost_multiplier REAL NOT NULL,
    metrics TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS holdout_access (
    strategy_id TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    PRIMARY KEY (strategy_id, strategy_version)
);
CREATE TABLE IF NOT EXISTS trial_counts (
    strategy_id TEXT PRIMARY KEY,
    trials INTEGER NOT NULL
);
"""


class HoldoutAlreadyUsed(RuntimeError):
    pass


def git_state(repo: str | Path = ".") -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True,
                                    text=True, check=True, timeout=10).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", True


class Registry:
    def __init__(self, path: str | Path, repo: str | Path = "."):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.repo = repo

    def record(self, *, kind: str, strategy_id: str, strategy_version: str, params: dict, symbols: list[str],
               data_hash: str, start: dt.date, end: dt.date, metrics: dict, cost_multiplier: float = 1.0,
               seed: int | None = None, notes: str = "") -> int:
        commit, dirty = git_state(self.repo)
        cur = self.conn.execute(
            "INSERT INTO experiments (ts, kind, git_commit, git_dirty, strategy_id, strategy_version, params, symbols,"
            " data_hash, start, end, seed, cost_multiplier, metrics, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (dt.datetime.now(dt.timezone.utc).isoformat(), kind, commit, int(dirty), strategy_id, strategy_version,
             json.dumps(params, sort_keys=True, default=str), json.dumps(symbols), data_hash, start.isoformat(),
             end.isoformat(), seed, cost_multiplier, json.dumps(metrics, default=float), notes))
        return int(cur.lastrowid)

    def add_trials(self, strategy_id: str, n: int) -> int:
        """Count every parameter set ever evaluated for a strategy family (feeds the deflated Sharpe ratio)."""
        self.conn.execute("INSERT INTO trial_counts VALUES (?, ?) ON CONFLICT(strategy_id) DO UPDATE SET trials = trials + ?",
                          (strategy_id, n, n))
        return self.trials(strategy_id)

    def trials(self, strategy_id: str) -> int:
        row = self.conn.execute("SELECT trials FROM trial_counts WHERE strategy_id=?", (strategy_id,)).fetchone()
        return int(row[0]) if row else 0

    def open_holdout(self, strategy_id: str, strategy_version: str) -> None:
        try:
            self.conn.execute("INSERT INTO holdout_access VALUES (?,?,?)",
                              (strategy_id, strategy_version, dt.datetime.now(dt.timezone.utc).isoformat()))
        except sqlite3.IntegrityError as exc:
            raise HoldoutAlreadyUsed(f"holdout already opened for {strategy_id} v{strategy_version}") from exc

    def experiments(self, strategy_id: str | None = None) -> list[sqlite3.Row]:
        if strategy_id:
            return self.conn.execute("SELECT * FROM experiments WHERE strategy_id=? ORDER BY id", (strategy_id,)).fetchall()
        return self.conn.execute("SELECT * FROM experiments ORDER BY id").fetchall()
