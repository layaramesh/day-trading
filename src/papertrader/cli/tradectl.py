"""tradectl: the one command Herc uses. Every subcommand prints JSON.

    tradectl status                  state, equity, positions, open orders, health, recent alerts
    tradectl pause  --reason TEXT    stop new entries (exits and protective stops keep working)
    tradectl resume                  clear a pause (cannot clear a kill switch or suspension)
    tradectl kill   --reason TEXT    emergency stop: runner cancels everything and closes positions
    tradectl alerts --after ID       alert outbox since an event id (for Herc's 5-minute check)
    tradectl report daily [--date D] deterministic daily summary (Markdown + numbers)
    tradectl release                 HUMAN ONLY, interactive terminal: clears kill switch / suspension.
                                     Not in Herc's allowlist.

State lives in --state-dir (default ./var/state): journal.sqlite3 and the KILL file.
tradectl never needs broker keys and never talks to the broker itself; the runner does.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

from ..journal.db import Journal
from ..risk.control import RELEASE_PHRASE, ControlError, Controls


def _controls(state_dir: str) -> Controls:
    return Controls(Journal(Path(state_dir) / "journal.sqlite3"), state_dir)


def _rows(rows) -> list[dict]:
    return [dict(r) for r in rows]


def status(c: Controls) -> dict:
    j = c.journal
    snap = j.conn.execute("SELECT * FROM equity_snapshots ORDER BY ts DESC LIMIT 1").fetchone()
    heartbeat = j.get_control("heartbeat")
    flags = {k: (j.get_control(k)["value"] == "1" if j.get_control(k) else False) for k in ("paused", "suspended")}
    flags["kill_switch"] = c.kill_engaged()
    reasons = {k: dict(j.get_control(k)) for k in ("paused", "suspended", "kill_switch") if j.get_control(k)}
    return {
        "state": "killed" if flags["kill_switch"] else "suspended" if flags["suspended"] else "paused" if flags["paused"] else "running",
        "flags": flags, "flag_details": reasons,
        "heartbeat": dict(heartbeat) if heartbeat else None,
        "equity": dict(snap) if snap else None,
        "peak_equity": j.peak_equity(),
        "open_orders": _rows(j.open_orders()),
        "recent_alerts": _rows(j.conn.execute("SELECT id, ts, level, code, message FROM events ORDER BY id DESC LIMIT 10")),
    }


def daily_report(c: Controls, day: dt.date) -> dict:
    """Equity-based (the broker's account value is the truth), plus decisions and alerts.

    Per-strategy attribution is added once fills from bracket legs are journaled.
    """
    j = c.journal
    d = day.isoformat()
    decisions = j.conn.execute(
        "SELECT approved, COUNT(*) n FROM decisions WHERE kind='risk' AND substr(ts, 1, 10) = ? GROUP BY approved", (d,)).fetchall()
    orders = j.conn.execute("SELECT side, status, COUNT(*) n FROM orders WHERE trading_day = ? GROUP BY side, status", (d,)).fetchall()
    snaps = j.conn.execute("SELECT equity FROM equity_snapshots WHERE substr(ts, 1, 10) = ? ORDER BY ts", (d,)).fetchall()
    start, end = (snaps[0][0], snaps[-1][0]) if snaps else (None, None)
    alerts = _rows(j.conn.execute("SELECT ts, level, code, message FROM events WHERE substr(ts, 1, 10) = ? AND level != 'info'", (d,)))
    lines = [f"Paper trading, {day:%A %d %B %Y}", ""]
    lines.append(f"Equity {start:,.2f} -> {end:,.2f} ({(end / start - 1):+.2%})." if start else
                 "No equity snapshots: the runner did not run today.")
    approved = {bool(r["approved"]): r["n"] for r in decisions}
    lines.append(f"Signals approved {approved.get(True, 0)}, refused {approved.get(False, 0)}.")
    if orders:
        lines.append("Orders: " + ", ".join(f"{r['n']} {r['side']} {r['status']}" for r in orders) + ".")
    if alerts:
        lines += ["", "Alerts:"] + [f"- {a['ts'][11:16]}Z {a['level']}: {a['message']}" for a in alerts]
    lines += ["", f"State now: {status(c)['state']}."]
    return {"date": d, "equity_start": start, "equity_end": end,
            "signals": {"approved": approved.get(True, 0), "refused": approved.get(False, 0)},
            "orders": _rows(orders), "alerts": alerts, "markdown": "\n".join(lines)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="tradectl")
    p.add_argument("--state-dir", default=os.environ.get("PAPERTRADER_STATE_DIR", "var/state"))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    for name in ("pause", "kill"):
        sp = sub.add_parser(name)
        sp.add_argument("--reason", required=True)
        sp.add_argument("--by", default="herc")
    sp = sub.add_parser("resume")
    sp.add_argument("--by", default="herc")
    sp = sub.add_parser("alerts")
    sp.add_argument("--after", type=int, default=0)
    sp = sub.add_parser("report")
    sp.add_argument("period", choices=["daily"])
    sp.add_argument("--date", type=dt.date.fromisoformat, default=dt.date.today())
    sp = sub.add_parser("release")
    sp.add_argument("--operator", required=True)
    a = p.parse_args(argv)
    c = _controls(a.state_dir)
    try:
        if a.cmd == "status":
            out = status(c)
        elif a.cmd == "pause":
            c.pause(a.reason, a.by)
            out = {"ok": True, "state": status(c)["state"]}
        elif a.cmd == "resume":
            c.resume(a.by)
            out = {"ok": True, "state": status(c)["state"]}
        elif a.cmd == "kill":
            c.engage_kill(a.reason, a.by)
            out = {"ok": True, "state": "killed"}
        elif a.cmd == "alerts":
            out = {"alerts": _rows(c.journal.events_after(a.after))}
        elif a.cmd == "report":
            out = daily_report(c, a.date)
        elif a.cmd == "release":
            interactive = sys.stdin.isatty() and sys.stdout.isatty()
            phrase = input(f"Type '{RELEASE_PHRASE}' to release the safety stop: ") if interactive else ""
            c.release(phrase, interactive=interactive, operator=a.operator)
            out = {"ok": True, "state": status(c)["state"]}
    except ControlError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
