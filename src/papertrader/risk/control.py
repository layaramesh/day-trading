"""Kill switch, suspension and pause.

Who can do what:

* Anyone (the runner, Herc via ``tradectl``, a human) can engage the kill
  switch, suspend, or pause. Making the system safer is never restricted.
* ``resume`` only clears an operator pause. It cannot clear a kill switch or a
  suspension.
* ``release`` clears a kill switch or suspension. It requires an interactive
  terminal and a typed confirmation phrase; the ``tradectl`` command that calls
  it is excluded from Herc's exec allowlist (see docs). This is the only path
  back to trading after a safety stop.

The kill switch is stored twice: a ``KILL`` file in the state folder (which a
human can also create with ``touch``) and a row in the journal. Either one
being present means engaged; releasing removes both.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from ..journal.db import Journal
from .engine import ControlState

RELEASE_PHRASE = "RESUME PAPER TRADING"


class ControlError(RuntimeError):
    pass


class Controls:
    def __init__(self, journal: Journal, state_dir: str | Path):
        self.journal = journal
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.kill_file = self.state_dir / "KILL"

    # ---------------------------------------------------------------- safer
    def engage_kill(self, reason: str, set_by: str) -> None:
        tmp = self.kill_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"reason": reason, "set_by": set_by,
                                   "ts": dt.datetime.now(dt.timezone.utc).isoformat()}))
        os.replace(tmp, self.kill_file)
        self.journal.set_control("kill_switch", "1", reason=reason, set_by=set_by)
        self.journal.add_event("critical", "kill_switch", f"Kill switch engaged by {set_by}: {reason}")

    def suspend(self, reason: str, set_by: str) -> None:
        self.journal.set_control("suspended", "1", reason=reason, set_by=set_by)
        self.journal.add_event("critical", "suspended", f"Trading suspended by {set_by}: {reason}")

    def pause(self, reason: str, set_by: str) -> None:
        self.journal.set_control("paused", "1", reason=reason, set_by=set_by)
        self.journal.add_event("warning", "paused", f"Trading paused by {set_by}: {reason}")

    # ---------------------------------------------------------------- less safe
    def resume(self, set_by: str) -> None:
        if self.kill_engaged() or self._flag("suspended"):
            raise ControlError("resume cannot clear a kill switch or suspension; a human must run release")
        self.journal.set_control("paused", "0", reason="resumed", set_by=set_by)
        self.journal.add_event("info", "resumed", f"Trading resumed by {set_by}")

    def release(self, confirmation: str, *, interactive: bool, operator: str) -> None:
        if not interactive:
            raise ControlError("release needs an interactive terminal")
        if confirmation.strip() != RELEASE_PHRASE:
            raise ControlError(f"type exactly: {RELEASE_PHRASE}")
        self.kill_file.unlink(missing_ok=True)
        for key in ("kill_switch", "suspended", "paused"):
            self.journal.set_control(key, "0", reason="released by human", set_by=operator)
        self.journal.add_event("warning", "released", f"Safety stop released by {operator}")

    # ---------------------------------------------------------------- state
    def _flag(self, key: str) -> bool:
        row = self.journal.get_control(key)
        return row is not None and row["value"] == "1"

    def kill_engaged(self) -> bool:
        return self.kill_file.exists() or self._flag("kill_switch")

    def snapshot(self, *, data_healthy: bool, broker_healthy: bool) -> ControlState:
        return ControlState(kill_switch=self.kill_engaged(), suspended=self._flag("suspended"),
                            paused=self._flag("paused"), data_healthy=data_healthy,
                            broker_healthy=broker_healthy)
