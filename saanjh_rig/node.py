"""Saanjh Node at the DT (on the bench: the Raspberry Pi 5).

The Node reads the DT meter locally every minute (on the panel: the PZEM on each source; in the
field: the RDSS DT meter over its optical or RS-485 port, read-only) and does the fast balancing
that slow AMI cannot:

1. relay rungs: opted-in e-rickshaw chargers / pumps are held from the moment limits go out until
   the window ends, so they never push a home over a limit;
2. inverter shifts: a home with an opted-in inverter runs on its battery for a slot, after a
   charge check (battery voltage and state of charge);
3. DT battery: on the bench a lab inverter cannot run in parallel with the AC source, so battery
   discharge is emulated by moving one home onto the battery inverter (break-before-make), which
   removes the same load from the DT;
4. residual rotation: as a last resort, one home at a time for a 15-minute slot, never past its
   darkness ceiling (cut events only; DT protection never rotates).

It escalates one step when the 5-minute average is over budget for 3 minutes, and releases one
step when the load has been well under budget for 10 minutes. At the end of the window it returns
homes to the grid one at a time, so they do not all come back in the same minute.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional

import numpy as np

from .config import Config, hm_str


class Node:
    def __init__(self, cfg: Config, rig, cloud):
        self.cfg = cfg
        self.n = cfg.node
        self.rig = rig
        self.cloud = cloud
        self.hist: Dict[str, deque] = {ph: deque(maxlen=5) for ph in cfg.phases()}
        self._acc: Dict[str, Dict[float, list]] = {ph: defaultdict(lambda: [0.0, 0]) for ph in cfg.phases()}
        self.block_avgs: Dict[str, Dict[float, float]] = {ph: {} for ph in cfg.phases()}
        self.actions: List[dict] = []
        self.rung_held: set = set()
        self.over_since: Dict[str, Optional[float]] = {ph: None for ph in cfg.phases()}
        self.under_since: Dict[str, Optional[float]] = {ph: None for ph in cfg.phases()}
        self.last_step: Dict[str, float] = {ph: -1e9 for ph in cfg.phases()}
        self.last_return = -1e9
        self.log: List[tuple] = []
        self.dark_min: Dict[str, float] = {h: 0.0 for h in cfg.homes}
        self.rung_homes = [h for h, home in cfg.homes.items() if any(c.kind == "ev" and c.opted_in for c in home.circuits.values())]
        self.spent: set = set()

    def say(self, t, msg):
        self.log.append((t, msg))

    # helpers ---------------------------------------------------------------------------------
    def _battery_ok(self, src: str, m: dict, start_w: float = 0.0) -> bool:
        """Charge check. To START a transfer the battery must stay above the cut-off with the extra load
        (voltage sags about 4 mV per watt on a small 12 V battery) plus a margin; a battery that ran low
        once is not used again this evening, so it cannot flap on and off."""
        if src in self.spent:
            return False
        d = m["dc"].get(src)
        if d is None:
            return True
        if d.get("tripped"):
            return False
        soc = d.get("soc")
        v = d["v"]
        if start_w > 0:
            v = v - 0.004 * start_w / 0.85 - self.n["start_margin_v"]
        return v >= self.n["inverter_min_v"] and (soc is None or soc >= self.n["battery_min_soc"])

    def _on_backup(self, h: str) -> bool:
        return self.rig.arb[h]["backup"] is not None

    def _candidates(self, ph: str, m: dict) -> List[str]:
        return [h for h in self.cfg.homes if self.rig.source_of(h) == ph and self.rig.arb[h]["meter_on"]
                and not self.rig.arb[h]["rotation"] and not self._on_backup(h)]

    def _load_on(self, src: str, m: dict) -> float:
        return sum(x["p"] for h, x in m["homes"].items() if x.get("source") == src)

    # escalation ladder -------------------------------------------------------------------------
    def _escalate(self, t: float, ph: str, m: dict, allow_rotation: bool) -> bool:
        cfg = self.cfg
        cands = sorted(self._candidates(ph, m), key=lambda h: -m["homes"][h]["p"])
        # 1 inverter shift
        for h in cands:
            inv = cfg.homes[h].inverter
            if inv and self._battery_ok(inv, m, m["homes"][h]["p"]) and m["homes"][h]["p"] <= 0.9 * cfg.sources[inv].rating_w:
                self._start(t, "shift", h, inv, self.n["shift_min"])
                return True
        # 2 DT battery
        for b, so in cfg.sources.items():
            if so.kind != "dt_battery":
                continue
            room = 0.9 * so.rating_w - self._load_on(b, m)
            for h in cands:
                if b in cfg.homes[h].supply and 0 < m["homes"][h]["p"] <= room and \
                        self._battery_ok(b, m, self._load_on(b, m) + m["homes"][h]["p"]):
                    self._start(t, "battery", h, b, self.n["slot_min"])
                    return True
        # 3 residual rotation (cut events only)
        if allow_rotation:
            ceiling = cfg.saanjh["darkness_ceiling_min"]
            for h in cands:
                if self.dark_min[h] + self.n["slot_min"] <= ceiling and m["homes"][h]["p"] > 0:
                    self._start(t, "rotate", h, None, self.n["slot_min"])
                    return True
        return False

    def _start(self, t, kind, h, src, dur):
        a = dict(kind=kind, home=h, src=src, t0=t, until=t + dur)
        self.actions.append(a)
        if kind == "rotate":
            self.rig.arb[h]["rotation"] = True
        else:
            self.rig.arb[h]["backup"] = src
        self.say(t, f"{kind}: {h}" + (f" -> {src}" if src else " off for a slot") + f" until {hm_str(a['until'])}")

    def _end(self, t, a, why=""):
        h = a["home"]
        if a["kind"] == "rotate":
            self.rig.arb[h]["rotation"] = False
        else:
            self.rig.arb[h]["backup"] = None
        self.actions.remove(a)
        self.last_return = t
        self.say(t, f"end {a['kind']}: {h} back on grid{(' (' + why + ')') if why else ''}")

    # per tick ----------------------------------------------------------------------------------
    def step(self, t: float, m: dict, dark_min: Dict[str, float]) -> None:
        cfg = self.cfg
        self.dark_min = dark_min
        b = cfg.block_start(t)
        for ph in cfg.phases():
            p = m["sources"][ph]["p"]
            self.hist[ph].append(p)
            acc = self._acc[ph][b]
            acc[0] += p
            acc[1] += 1
            prev = b - cfg.block_min
            if prev in self._acc[ph] and prev not in self.block_avgs[ph]:
                s, n = self._acc[ph][prev]
                self.block_avgs[ph][prev] = s / max(n, 1)
        ev = self.cloud.event
        in_window = bool(ev and ev["t0"] <= t < ev["t1"])
        # 1 rung relays held from the moment limits go out until the window ends
        hold = bool(ev and ev.get("plan_sent") and t < ev["t1"])
        want_hold = set(self.rung_homes) if hold else set()
        for h in sorted(want_hold - self.rung_held):
            self.rung_held.add(h)
            self.say(t, f"relay rung: holding {h}'s e-rickshaw charger")
        for h in sorted(self.rung_held - want_hold):
            self.rung_held.discard(h)
            self.say(t, f"relay rung: released {h}'s charger")
        # safety: battery checks on running actions
        for a in list(self.actions):
            if a["src"] and not self._battery_ok(a["src"], m):
                self.spent.add(a["src"])
                self._end(t, a, "battery low")
        budgets = self.cloud.budgets_now(t)
        allow_rot = bool(in_window and ev["kind"] == "cut")
        if budgets:
            for ph in cfg.phases():
                bud = budgets.get(ph)
                if bud is None:
                    continue
                avg = float(np.mean(self.hist[ph]))
                if avg > bud * (1 + self.n["escalate_over"]):
                    self.under_since[ph] = None
                    if self.over_since[ph] is None:
                        self.over_since[ph] = t
                    if (t - self.over_since[ph] >= self.n["escalate_after_min"]
                            and t - self.last_step[ph] >= self.n["escalate_after_min"]):
                        if self._escalate(t, ph, m, allow_rot):
                            self.last_step[ph] = t
                elif avg < bud * self.n["release_under"]:
                    self.over_since[ph] = None
                    if self.under_since[ph] is None:
                        self.under_since[ph] = t
                    if t - self.under_since[ph] >= self.n["release_after_min"]:
                        self._release_one(t, ph)
                        self.under_since[ph] = t
                else:
                    self.over_since[ph] = None
                    self.under_since[ph] = None
        # time-outs: rotation slots end; shifts/battery end after their minimum once not needed
        for a in list(self.actions):
            if t >= a["until"] and a["kind"] == "rotate":
                self._end(t, a, "slot over")
        if not in_window:
            # after the window: bring homes back one at a time
            if self.actions and t - self.last_return >= self.n["return_stagger_min"]:
                self._end(t, self.actions[0], "window over")

    def _release_one(self, t: float, ph: str) -> None:
        for kind in ("battery", "shift"):
            for a in self.actions:
                if a["kind"] == kind and t >= a["until"] and self.rig.arb[a["home"]]["phase"] == ph:
                    self._end(t, a, "load under budget")
                    return
