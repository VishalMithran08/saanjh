"""Mock electrical plant: what the crossbar panel would measure, computed from the relay states.

The plant reads the same relay channels the real panel uses, so mock runs exercise the real
switching code (channel map, interlocks, break-before-make). Model, per grid minute:

* each source has an open-circuit voltage that wanders slowly (grid more than inverters) and
  droops with the current drawn (inverters droop more);
* a home is fed by whichever of its source contactors is closed; two closed at once is a short
  between unsynchronised sources and raises ShortCircuit;
* a home's load is its essential circuit plus every appliance circuit that is switched on
  (LED-type loads, constant power); its voltage is the source voltage minus the drop on its line;
* inverter sources carry a 12 V battery: state of charge falls with the energy drawn (85% inverter
  efficiency) and the inverter shuts down when the battery is flat or it is overloaded by 20%;
* meters add PZEM-like noise and resolution (0.1 V, 0.1 W).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from .config import Config
from .hw.relays import RelayBank


class ShortCircuit(RuntimeError):
    pass


class Plant:
    INV_EFF = 0.85

    def __init__(self, cfg: Config, relays: RelayBank, rng: np.random.Generator):
        self.cfg = cfg
        self.relays = relays
        self.rng = rng
        self.voc = {s: src.v_nom for s, src in cfg.sources.items()}
        self.soc = {s: 1.0 for s, src in cfg.sources.items() if src.kind != "phase"}
        self.inv_tripped: Dict[str, bool] = {s: False for s in self.soc}
        self.manual: Dict[str, Dict[str, bool]] = {h: {} for h in cfg.homes}
        self.last_p: Dict[str, float] = {s: 0.0 for s in cfg.sources}
        self.events = []

    # --------------------------------------------------------------------------------------
    def circuit_on(self, h: str, name: str) -> bool:
        c = self.cfg.homes[h].circuits[name]
        if c.kind == "essential":
            return True
        if c.relay:
            return self.relays.is_on(c.relay)
        return self.manual[h].get(name, False)

    def home_source(self, h: str) -> Optional[str]:
        on = [s for s, ch in self.cfg.homes[h].supply.items() if ch and self.relays.is_on(ch)]
        if len(on) > 1:
            raise ShortCircuit(f"{h}: sources {on} closed together")
        return on[0] if on else None

    def home_load(self, h: str) -> float:
        return sum(c.w for n, c in self.cfg.homes[h].circuits.items() if self.circuit_on(h, n))

    # --------------------------------------------------------------------------------------
    def step(self, dt_min: float) -> None:
        """Advance voltage wander and battery state of charge by one tick."""
        for s, src in self.cfg.sources.items():
            sd = src.wander_v * 0.35 * math.sqrt(dt_min)
            self.voc[s] += 0.05 * dt_min * (src.v_nom - self.voc[s]) + self.rng.normal(0, sd)
        for s in self.soc:
            cap = self.cfg.sources[s].battery_wh
            if cap > 0 and not self.inv_tripped[s]:
                p_dc = self.last_p[s] / self.INV_EFF + (2.0 if self.last_p[s] > 0 else 0.5)  # standby draw
                self.soc[s] = max(0.0, self.soc[s] - p_dc * dt_min / 60.0 / cap)

    def battery_v(self, s: str) -> float:
        return 11.8 + 1.0 * self.soc[s] - 0.004 * self.last_p.get(s, 0.0) / self.INV_EFF

    def solve(self) -> dict:
        cfg = self.cfg
        src_of = {h: self.home_source(h) for h in cfg.homes}
        load = {h: self.home_load(h) for h in cfg.homes}
        # inverter shutdown: flat battery or 20% overload
        for s in self.soc:
            if self.soc[s] <= 0.05 and not self.inv_tripped[s]:
                self.inv_tripped[s] = True
                self.events.append(("inverter_flat", s))
        p_src = {s: 0.0 for s in cfg.sources}
        for h, s in src_of.items():
            if s is not None and not self.inv_tripped.get(s, False):
                p_src[s] += load[h]
        crit = cfg.critical or {}
        if crit:
            p_src[crit["source"]] += float(crit["w"])
        for s in self.soc:
            if p_src[s] > 1.2 * cfg.sources[s].rating_w and not self.inv_tripped[s]:
                self.inv_tripped[s] = True
                self.events.append(("inverter_overload", s))
        v_src, i_src = {}, {}
        for s, src in cfg.sources.items():
            if self.inv_tripped.get(s, False):
                v_src[s], i_src[s], p_src[s] = 0.0, 0.0, 0.0
                continue
            v = self.voc[s]
            for _ in range(3):
                i = p_src[s] / max(v, 50.0)
                v = self.voc[s] - src.droop_v_per_a * i
            v_src[s], i_src[s] = v, p_src[s] / max(v, 50.0)
        self.last_p = dict(p_src)
        homes = {}
        for h, home in cfg.homes.items():
            s = src_of[h]
            if s is None or v_src.get(s, 0.0) <= 0:
                homes[h] = dict(v=0.0, i=0.0, p=0.0, source=s, load_w=load[h], live=False)
                continue
            i = load[h] / v_src[s]
            v = v_src[s] - home.r_line * i
            homes[h] = dict(v=v, i=i, p=load[h], source=s, load_w=load[h], live=True)
        return dict(v_src=v_src, i_src=i_src, p_src=p_src, homes=homes,
                    soc=dict(self.soc), batt_v={s: self.battery_v(s) for s in self.soc},
                    inv_tripped=dict(self.inv_tripped))

    # meter-like noisy readings --------------------------------------------------------------
    def noisy(self, v: float, i: float, p: float) -> dict:
        r = self.rng
        if p <= 0 and v <= 0:
            return dict(v=0.0, i=0.0, p=0.0, stale=False)
        vv = round(v + r.normal(0, 0.15), 1)
        pp = max(0.0, round(p * (1 + r.normal(0, 0.005)) + r.normal(0, 0.1), 1))
        ii = round(i * (1 + r.normal(0, 0.005)), 3)
        return dict(v=vv, i=ii, p=pp, stale=False)
