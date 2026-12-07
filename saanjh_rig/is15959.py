"""Emulated IS 16444 / IS 15959 single-phase smart meter: only the objects Saanjh v3.1 uses.

* Limiter, class 71, OBIS 0.0.17.0.0.255: monitored value = active import power;
  threshold_normal = the Saanjh limit (W); min_over_threshold_duration = how long the home may stay
  over the limit before the action runs (5 minutes in v2.1/v3.1).
* Disconnect control, class 70, OBIS 0.0.96.3.10.255: control_state and control_mode. In
  "warning" mode disconnection is disabled and the meter only raises its over-limit indication
  (display, LED/buzzer on the bench, SMS in the field). In "trip" mode (Stage B only) the meter
  disconnects for a 3-6 minute lockout and then reconnects by itself.
* Block load profile (15 or 30 minutes): average voltage and power, which the topology learner
  and the MDM use.

There is no pre-loaded emergency profile (IS 15959 meters do not have one): every change is a
head-end write that arrives late or not at all. Commands carry a sequence number; a late command
older than one already applied is ignored, so a delayed limit can never undo a lift.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

OBIS_LIMITER = "0.0.17.0.0.255"
OBIS_DISCONNECT = "0.0.96.3.10.255"


class SmartMeter:
    def __init__(self, meter_id: str, home_id: str, saanjh: dict, rng: np.random.Generator, block_min: float):
        self.id = meter_id
        self.home = home_id
        self.rng = rng
        self.tol = float(saanjh["limit_tolerance"])
        self.over_min = float(saanjh["over_threshold_min"])
        self.lockout_rng = saanjh["lockout_min"]
        self.block_min = block_min
        # class 71
        self.threshold: Optional[float] = None
        # class 70
        self.mode = "warning"
        self.control_state = "connected"
        self.lockout_until: Optional[float] = None
        self.over_since: Optional[float] = None
        self.indicator = False
        self.last_seq = 0
        self.intent: Optional[int] = None
        self.trips = 0
        self.events: List[tuple] = []
        self.profile: List[dict] = []
        self._acc = None

    # head-end side ------------------------------------------------------------------------
    def apply(self, t: float, cmd: dict) -> bool:
        """Apply a delivered command; returns False for a stale (out-of-order) one."""
        if cmd["seq"] <= self.last_seq:
            self.events.append((t, "stale_ignored", cmd["kind"], cmd["seq"]))
            return False
        self.last_seq = cmd["seq"]
        self.intent = cmd.get("intent")
        if cmd["kind"] == "limit":
            self.threshold = float(cmd["threshold"])
            self.mode = cmd.get("mode", self.mode)
        elif cmd["kind"] == "lift":
            self.threshold = None
            self.mode = "warning"
            self.indicator = False
            self.over_since = None
            if self.control_state != "connected":
                self.control_state = "connected"
                self.lockout_until = None
        elif cmd["kind"] == "mode":
            self.mode = cmd["mode"]
        self.events.append((t, "applied", cmd["kind"], cmd.get("threshold"), cmd.get("mode")))
        return True

    # local logic, once per tick -----------------------------------------------------------
    def locked_out(self, t: float) -> bool:
        return self.control_state != "connected"

    def step(self, t: float, p_grid: float, v: float, dt: float) -> Optional[str]:
        """Returns 'trip' or 'reconnect' when the load switch changes, else None."""
        self._profile(t, p_grid, v, dt)
        if self.control_state != "connected":
            if t >= self.lockout_until:
                self.control_state = "connected"
                self.lockout_until = None
                self.over_since = None
                self.events.append((t, "reconnect"))
                return "reconnect"
            return None
        over = self.threshold is not None and p_grid > self.threshold * (1 + self.tol)
        if not over:
            self.over_since = None
            self.indicator = False
            return None
        if self.over_since is None:
            self.over_since = t
            self.events.append((t, "warning", round(p_grid, 1), self.threshold))
        self.indicator = True
        if self.mode == "trip" and t - self.over_since >= self.over_min - 1e-9:
            lo, hi = self.lockout_rng
            self.control_state = "disconnected"
            self.lockout_until = t + float(self.rng.uniform(lo, hi))
            self.indicator = False
            self.over_since = None
            self.trips += 1
            self.events.append((t, "trip", round(p_grid, 1), self.threshold))
            return "trip"
        return None

    def _profile(self, t: float, p: float, v: float, dt: float) -> None:
        if self._acc is None or t >= self._acc["t0"] + self.block_min - 1e-9:
            if self._acc and self._acc["n"]:
                a = self._acc
                self.profile.append(dict(t0=a["t0"], p=a["p"] / a["n"], v=a["v"] / max(a["nv"], 1), n=a["n"]))
            k = 0 if self._acc is None else int((t - self._acc["t0"]) // self.block_min)
            t0 = t if self._acc is None else self._acc["t0"] + k * self.block_min
            self._acc = dict(t0=t0, p=0.0, v=0.0, n=0, nv=0)
        self._acc["p"] += p
        self._acc["n"] += 1
        if v > 0:
            self._acc["v"] += v
            self._acc["nv"] += 1
