"""Household simulator: who switches what on, and how people react to a limit warning.

Each evening every home draws its own schedule from the ranges in the config (comfort loads on
in the evening, a heavy appliance such as a geyser or cooler for an hour or two, an e-rickshaw
charger after work). Reaction model, as in Saanjh v2.1/v3.1: half of households respond to a
warning (after 1-3 minutes); the rest ignore it until their meter trips, after which 80% start
responding. A responding household switches off as much as the meter display says it is over
(heaviest appliance first). It re-uses headroom when the meter display shows the limit has room, and
switches everything back on when the limit is lifted.

On the bench these households drive the homes-board appliance relays; on circuits that only have
a hand switch, a person plays the household.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .config import Home

SHED_KINDS = ("heavy", "comfort", "ev")


def _u(rng, pair):
    lo, hi = pair
    return float(rng.uniform(lo, hi)) if hi > lo else float(lo)


class Household:
    def __init__(self, home: Home, rng: np.random.Generator, saanjh: dict):
        self.home = home
        self.rng = rng
        self.react = saanjh["reaction_min"]
        self.learned_p = saanjh["learned_compliance"]
        self.sched: Dict[str, tuple] = {}
        for name, c in home.circuits.items():
            if c.kind == "essential":
                continue
            if c.on and c.off:
                self.sched[name] = (_u(rng, c.on), _u(rng, c.off))
            elif c.start and c.dur_min:
                s = _u(rng, c.start)
                self.sched[name] = (s, s + _u(rng, c.dur_min))
            else:
                self.sched[name] = (-1e9, 1e9)
        self.responsive = bool(rng.random() < saanjh["compliance"])
        self.shed: Dict[str, float] = {}
        self.pending: Optional[tuple] = None
        self.last_warning = -1e9
        self.was_locked = False
        self.order = [n for k in SHED_KINDS for n in sorted((n for n, c in home.circuits.items() if c.kind == k),
                                                               key=lambda n: -home.circuits[n].w)]

    # ------------------------------------------------------------------------------------
    def wants(self, t: float, name: str) -> bool:
        s, e = self.sched.get(name, (-1e9, 1e9))
        return s <= t < e

    def demand_w(self, t: float) -> float:
        """Unconstrained demand: what the household would draw with no Saanjh and no outage."""
        h = self.home
        return h.circuits["essential"].w + sum(c.w for n, c in h.circuits.items()
                                              if c.kind != "essential" and self.wants(t, n))

    def desired(self, t: float, rung_held: bool) -> Dict[str, bool]:
        out = {}
        for n, c in self.home.circuits.items():
            if c.kind == "essential":
                continue
            on = self.wants(t, n) and n not in self.shed
            if c.kind == "ev" and c.opted_in and rung_held:
                on = False
            out[n] = on
        return out

    def step(self, t: float, meter, p_now: float, rung_held: bool) -> Dict[str, bool]:
        warning = meter.indicator if meter else False
        locked = meter.locked_out(t) if meter else False
        threshold = meter.threshold if meter else None
        if warning:
            self.last_warning = t
        # a trip teaches: most non-responders start responding, and the offending load goes off
        if locked and not self.was_locked:
            if not self.responsive and self.rng.random() < self.learned_p:
                self.responsive = True
            if self.responsive:
                for n in self.order:
                    if self.wants(t, n) and n not in self.shed:
                        self.shed[n] = t
                        break
        self.was_locked = locked
        # respond to a warning after a reaction delay
        if warning and self.responsive and not locked:
            if self.pending is None:
                self.pending = (t + _u(self.rng, self.react), None)
            elif t >= self.pending[0]:
                need = p_now - (threshold or p_now) * 0.97
                for n in self.order:
                    if need <= 0:
                        break
                    held = self.home.circuits[n].kind == "ev" and self.home.circuits[n].opted_in and rung_held
                    if self.wants(t, n) and n not in self.shed and not held:
                        self.shed[n] = t
                        need -= self.home.circuits[n].w
                self.pending = None
        elif not warning:
            self.pending = None
        # use headroom, or switch back on when the limit is lifted
        if self.shed:
            if threshold is None:
                self.shed.clear()
            elif t - self.last_warning >= 10 and not locked:
                for n in sorted(self.shed, key=lambda k: self.home.circuits[k].w):
                    w = self.home.circuits[n].w
                    if p_now + w <= 0.95 * threshold:
                        del self.shed[n]
                        break
        return self.desired(t, rung_held)
