"""Digital twin of the crossbar panel at field scale, driven by measured phase voltages.

A cluster of four outputs (health sub-centre, two groups of homes, water pump + street lights) can
be fed from three grid phases (R, Y, B: the measured 10-minute voltages) or a solar + battery
inverter. Five control policies run on the SAME voltages, demand and solar:

  fixed      each output stays on its default source (no panel)
  ats        the existing project's logic (source distribution): a source below 100 V has failed;
             its outputs go to the live source with the lowest current; they return as soon as the
             source is back. No capacity check, no load control.
  aps        uncoordinated automatic phase selectors (the common Indian retail device): each output
             independently jumps to the best phase when its own leaves 200-260 V.
  priority   Priority-based priority scheduling (load distribution only): fixed sources, battery backup
             for a dead source, outputs served strictly in priority order within each source's
             capacity.
  saanjh     v3.2: source and load distribution together (core.Dispatcher).

Plant: a source's voltage at the outputs is the measured voltage minus a droop for the extra load
this cluster puts on that phase compared with the fixed wiring (the recording already contains the
fixed wiring's own load). A source whose load exceeds its trip level trips for `reset_min`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .core import (BAND6, BAND10, DEAD_V, OV_TRIP_V, Circuit, Dispatcher, Output, Source,
                   SourceHealth)

# --------------------------------------------------------------------------------------------
# cluster definition (field scale, watts)
# --------------------------------------------------------------------------------------------
PHASES = ("R", "Y", "B")


@dataclass
class TwinConfig:
    dt_min: float = 10.0
    phase_cap_w: float = 3000.0          # planning capacity per phase for this cluster
    phase_trip_factor: float = 1.25      # MCB trips above 1.25 x capacity (about a 16 A MCB)
    inv_cap_w: float = 1500.0
    inv_trip_factor: float = 1.10
    batt_wh: float = 4800.0
    pv_kwp: float = 2.0
    soc0: float = 0.9
    lvd_soc: float = 0.10                # inverter low-voltage disconnect
    grid_charge_w: float = 500.0         # night charging from a healthy phase
    droop_v_per_kw: float = 2.0
    reset_min: float = 30.0              # a tripped MCB / inverter is reset after this long
    pump_kwh: float = 3.3
    pump_w: float = 1100.0
    pump_window: tuple = (6.0, 18.0)
    default: Dict[str, str] = field(default_factory=lambda: {"O1": "R", "O2": "Y", "O3": "B", "O4": "Y"})
    seed: int = 7


OUTPUTS = {
    "O1": dict(label="Health sub-centre", cls="critical", prio=1),
    "O2": dict(label="Homes A", cls="residential", prio=2),
    "O3": dict(label="Homes B", cls="residential", prio=2),
    "O4": dict(label="Water pump + street lights", cls="community", prio=3),
}
SOURCES = ("R", "Y", "B", "BAT")


def _win(h: np.ndarray, a: float, b: float) -> np.ndarray:
    return ((h >= a) & (h < b)) if a < b else ((h >= a) | (h < b))


def build_demand(index: pd.DatetimeIndex, cfg: TwinConfig) -> Dict[str, Dict[str, np.ndarray]]:
    """Synthetic but plain demand per circuit (W) on the voltage time index. Pump handled separately."""
    rng = np.random.default_rng(cfg.seed)
    h = index.hour.values + index.minute.values / 60.0
    day = (index.normalize() - index[0].normalize()).days.values
    nd = int(day.max()) + 1
    wkday = index.dayofweek.values < 6
    summer = np.isin(index.month.values, [3, 4, 5, 6])
    def daily(lo, hi):
        return rng.uniform(lo, hi, nd)[day]
    def daily_on(p):
        return (rng.random(nd) < p)[day]
    D: Dict[str, Dict[str, np.ndarray]] = {}
    # O1 health sub-centre
    D["O1"] = {
        "essential": 250.0 * daily(0.9, 1.1),
        "comfort": np.where(_win(h, 8, 20), 350.0 * daily(0.8, 1.1), 0.0),
        "heavy": np.where(_win(h, 10, 17) & wkday, 700.0 * daily(0.7, 1.1), 0.0),
    }
    # O2 / O3 homes
    for oid, heavy_w, s in (("O2", 900.0, 0.0), ("O3", 1000.0, 0.5)):
        ess = np.where(_win(h, 5.5, 8.5) | _win(h, 18, 23.5), 300.0, 120.0)
        ess = np.where(_win(h, 23.5, 5.5) & summer, 200.0, ess)
        comfort = np.where((_win(h, 6, 8) | _win(h, 18.5 + s, 22.5)) & daily_on(0.85), 350.0, 0.0)
        heavy = np.zeros_like(h)
        for (a, b, p) in ((6.5, 8.0, 0.6), (13.0, 16.0, 0.5 if True else 0), (19.0 + s / 2, 22.0, 0.7)):
            heavy = np.where(_win(h, a, b) & daily_on(p), heavy_w * daily(0.8, 1.1), heavy)
        D[oid] = {"essential": ess * daily(0.85, 1.15), "comfort": comfort, "heavy": heavy}
    # O4 street lights (+ pump, handled by quota)
    D["O4"] = {"essential": np.where(_win(h, 18.25, 5.75), 300.0, 0.0)}
    return D


def build_pv(index: pd.DatetimeIndex, cfg: TwinConfig) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed + 1)
    h = index.hour.values + index.minute.values / 60.0
    day = (index.normalize() - index[0].normalize()).days.values
    nd = int(day.max()) + 1
    monsoon = np.isin(index.month.values, [6, 7, 8, 9])
    cloud = np.where(monsoon, rng.uniform(0.3, 0.9, nd)[day], rng.uniform(0.6, 1.0, nd)[day])
    shape = np.clip(np.sin(math.pi * (h - 6.2) / 12.4), 0, None) ** 1.2
    return cfg.pv_kwp * 1000.0 * 0.8 * shape * cloud


# --------------------------------------------------------------------------------------------
# baseline policies (each returns assign, on)
# --------------------------------------------------------------------------------------------
class Policy:
    name = "base"

    def __init__(self, cfg: TwinConfig):
        self.cfg = cfg

    def reset(self) -> None:
        pass

    def step(self, obs: dict, outs: List[Output]):
        raise NotImplementedError


def _all_on(outs: List[Output]):
    return {o.id: {c.name: True for c in o.circuits} for o in outs}


class Fixed(Policy):
    name = "fixed"

    def step(self, obs, outs):
        return {o.id: self.cfg.default[o.id] for o in outs}, _all_on(outs)


class ExistingATS(Policy):
    """Section 7.3 of 'Smart Multi-Source Power Monitoring and Automatic Load Transfer System'."""
    name = "ats"

    def step(self, obs, outs):
        V, I = obs["v"], obs["load_w"]
        live = [s for s in SOURCES if V[s] >= DEAD_V]
        assign = {}
        if not live:
            return {o.id: self.cfg.default[o.id] for o in outs}, _all_on(outs)   # case 4: reset
        for o in outs:
            home = self.cfg.default[o.id]
            if V[home] >= DEAD_V:
                assign[o.id] = home                       # case 1 / case 5: on (or back to) default
            else:
                cur = o.current if (o.current in live) else None
                assign[o.id] = cur if cur else min(live, key=lambda s: I[s])   # case 2: lowest current
        return assign, _all_on(outs)


class UncoordinatedAPS(Policy):
    name = "aps"
    lo, hi = 200.0, 260.0

    def step(self, obs, outs):
        V = obs["v"]
        assign = {}
        for o in outs:
            cur = o.current or self.cfg.default[o.id]
            if cur == "BAT":
                cur = self.cfg.default[o.id]
            if not (self.lo <= V[cur] <= self.hi):
                ok = [p for p in PHASES if self.lo <= V[p] <= self.hi]
                if ok:
                    cur = min(ok, key=lambda p: abs(V[p] - 230.0))
            assign[o.id] = cur
        return assign, _all_on(outs)


class PriorityBaseline(Policy):
    """Load distribution only: fixed sources; a dead source's outputs fall to the battery inverter;
    within each source, outputs are served strictly by priority (whole output, else essential only).
    Solar first, as in the original panel software: the water pump output runs from the solar inverter while the battery
    is nearly full and the sun is up."""
    name = "priority"

    def reset(self):
        self.solar_pump = False

    def step(self, obs, outs):
        V, cap = obs["v"], obs["cap_w"]
        if obs["soc"] >= 0.9 and obs["pv_w"] >= 500:
            self.solar_pump = True
        elif obs["soc"] < 0.6 or obs["pv_w"] < 200:
            self.solar_pump = False
        assign = {}
        for o in outs:
            home = self.cfg.default[o.id]
            if o.id == "O4" and self.solar_pump and V["BAT"] >= DEAD_V:
                assign[o.id] = "BAT"
                continue
            assign[o.id] = home if V[home] >= DEAD_V else ("BAT" if V["BAT"] >= DEAD_V else None)
        on = {}
        for s in SOURCES:
            left = cap[s]
            for o in sorted([o for o in outs if assign[o.id] == s], key=lambda o: (OUTPUTS[o.id]["prio"], o.id)):
                if o.demand <= left:
                    on[o.id] = {c.name: True for c in o.circuits}
                    left -= o.demand
                elif o.essential <= left:
                    on[o.id] = {c.name: c.kind == "essential" or c.demand_w <= 0 for c in o.circuits}
                    left -= o.essential
                else:
                    on[o.id] = {c.name: False for c in o.circuits}
        for o in outs:
            on.setdefault(o.id, {c.name: False for c in o.circuits})
        return assign, on


class Saanjh(Policy):
    name = "saanjh"

    def __init__(self, cfg: TwinConfig, **kw):
        super().__init__(cfg)
        self.kw = kw
        self.reset()

    def reset(self):
        self.d = Dispatcher(list(SOURCES), dwell_min=self.kw.get("dwell_min", 60.0),
                            confirm_min=self.kw.get("confirm_min", 10.0),
                            restore_min=self.kw.get("restore_min", 20.0),
                            reserve_soc=self.kw.get("reserve_soc", 0.4),
                            weights=self.kw.get("weights"),
                            load_layer=self.kw.get("load_layer", True))

    def step(self, obs, outs):
        src = {}
        for s in SOURCES:
            src[s] = Source(id=s, kind="inverter" if s == "BAT" else "phase", v=obs["v"][s],
                            cap_w=obs["cap_w"][s], soc=obs["soc"] if s == "BAT" else None,
                            pv_w=obs["pv_w"] if s == "BAT" else 0.0)
        p = self.d.plan(src, outs, self.cfg.dt_min)
        return p.assign, p.on


class SourceOnly(Saanjh):
    """Ablation: v3.2's source layer without its load layer (nothing is ever shed)."""
    name = "source_only"

    def __init__(self, cfg, **kw):
        kw["load_layer"] = False
        super().__init__(cfg, **kw)


class LoadOnly(Saanjh):
    """Ablation: v3.2's load layer on fixed sources (default source; battery only if it is dead)."""
    name = "load_only"

    def step(self, obs, outs):
        for o in outs:
            home = self.cfg.default[o.id]
            o.allowed = [home] if obs["v"][home] >= DEAD_V else ["BAT"]
        try:
            return super().step(obs, outs)
        finally:
            for o in outs:
                o.allowed = list(SOURCES)


POLICIES = {c.name: c for c in (Fixed, ExistingATS, UncoordinatedAPS, PriorityBaseline, Saanjh)}
ABLATIONS = {c.name: c for c in (SourceOnly, LoadOnly, Saanjh)}


# --------------------------------------------------------------------------------------------
# events (stress tests) applied on top of the recording
# --------------------------------------------------------------------------------------------
def make_stress(index: pd.DatetimeIndex, seed: int = 11, limit_share: float = 0.2, limit_factor: float = 0.6,
                loss_share: float = 0.05):
    """DISCOM evening load limit on some days; an evening phase loss on a few others."""
    rng = np.random.default_rng(seed)
    days = index.normalize().unique()
    cap_factor = np.ones(len(index))
    dead = {p: np.zeros(len(index), bool) for p in PHASES}
    h = index.hour.values + index.minute.values / 60.0
    dn = index.normalize()
    for d in days:
        sel = dn == d
        if rng.random() < limit_share:
            cap_factor[sel & (h >= 18.5) & (h < 21.5)] = limit_factor
        if rng.random() < loss_share:
            p = PHASES[rng.integers(3)]
            a = rng.uniform(18.0, 21.0)
            dead[p][sel & (h >= a) & (h < a + rng.uniform(1.0, 2.0))] = True
    return cap_factor, dead


# --------------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------------
def run(volt: pd.DataFrame, policy: Policy, cfg: TwinConfig, stress=None, record: bool = False) -> dict:
    """volt: DataFrame indexed by IST time (10-min), columns R/Y/B in volts (NaN = no data)."""
    idx = volt.index
    E = {p: volt[p].values.astype(float) for p in PHASES}
    n = len(idx)
    D = build_demand(idx, cfg)
    pv = build_pv(idx, cfg)
    cap_factor, dead = stress if stress is not None else (np.ones(n), {p: np.zeros(n, bool) for p in PHASES})
    dt_h = cfg.dt_min / 60.0
    hours = idx.hour.values + idx.minute.values / 60.0
    dayno = (idx.normalize() - idx[0].normalize()).days.values
    policy.reset()
    outs = []
    for oid in OUTPUTS:
        circ = [Circuit(k, k, 0.0) for k in D[oid]]
        if oid == "O4":
            circ.append(Circuit("pump", "deferrable", 0.0))
        outs.append(Output(id=oid, cls=OUTPUTS[oid]["cls"], allowed=list(SOURCES), circuits=circ,
                           current=cfg.default[oid]))
    soc = cfg.soc0
    trip_until = {s: -1.0 for s in SOURCES}
    pump_left, pump_day = cfg.pump_kwh * 1000.0, -1
    prev_extra = {p: 0.0 for p in PHASES}
    prev_load = {s: 0.0 for s in SOURCES}
    M = _Metrics(cfg)
    rec = [] if record else None
    for t in range(n):
        tmin = t * cfg.dt_min
        if any(not np.isfinite(E[p][t]) for p in PHASES):
            M.skip += 1
            continue
        if dayno[t] != pump_day:
            if pump_day >= 0:
                M.pump_days += 1
                M.pump_met += pump_left <= 1.0
            pump_day, pump_left = dayno[t], cfg.pump_kwh * 1000.0
        e = {p: (0.0 if dead[p][t] else E[p][t]) for p in PHASES}
        for p in PHASES:
            if e[p] > 400:                       # logger artefact
                e[p] = 230.0
        # demand now
        for o in outs:
            for c in o.circuits:
                if c.name == "pump":
                    inwin = cfg.pump_window[0] <= hours[t] < cfg.pump_window[1]
                    c.demand_w = cfg.pump_w if (inwin and pump_left > 1.0) else 0.0
                else:
                    c.demand_w = float(D[o.id][c.name][t])
        # what the meters show before acting (droop from last step's extra loading)
        tripped = {s: tmin < trip_until[s] for s in SOURCES}
        bat_ok = soc > cfg.lvd_soc and not tripped["BAT"]
        v_obs = {p: (0.0 if tripped[p] else max(0.0, e[p] - cfg.droop_v_per_kw * prev_extra[p])) for p in PHASES}
        v_obs["BAT"] = 230.0 if bat_ok else 0.0
        cap = {p: cfg.phase_cap_w * cap_factor[t] for p in PHASES}
        cap["BAT"] = cfg.inv_cap_w
        obs = dict(t=t, v=v_obs, load_w=dict(prev_load), cap_w=cap, soc=soc, pv_w=float(pv[t]))
        assign, on = policy.step(obs, outs)
        # count operations
        for o in outs:
            if assign.get(o.id) != o.current:
                M.transfers += 1
                o.minutes_since_switch = 0.0
            else:
                o.minutes_since_switch += cfg.dt_min
            o.current = assign.get(o.id)
        # loads per source
        draw = {o.id: sum(c.demand_w for c in o.circuits if on[o.id].get(c.name, False)) for o in outs}
        load = {s: 0.0 for s in SOURCES}
        for o in outs:
            if o.current is not None:
                load[o.current] += draw[o.id]
        fixed_load = {p: 0.0 for p in PHASES}
        for o in outs:
            fixed_load[cfg.default[o.id]] += o.demand
        # protection
        live = {}
        for s in SOURCES:
            if s == "BAT":
                up = bat_ok
                limit = cfg.inv_cap_w * cfg.inv_trip_factor
            else:
                up = (not tripped[s]) and e[s] >= DEAD_V
                limit = cap[s] * cfg.phase_trip_factor
            if up and load[s] > limit + 1e-6:
                trip_until[s] = tmin + cfg.reset_min
                M.trips[s] += 1
                up = False
            live[s] = up
        extra = {p: (load[p] - fixed_load[p]) / 1000.0 for p in PHASES}
        v_out = {p: e[p] - cfg.droop_v_per_kw * extra[p] for p in PHASES}
        v_out["BAT"] = 230.0
        # serve
        served_src = {s: 0.0 for s in SOURCES}
        for o in outs:
            s = o.current
            ok = s is not None and live[s] and v_out[s] >= DEAD_V
            got = draw[o.id] if ok else 0.0
            v = v_out[s] if ok else 0.0
            served_src[s if s else "R"] += got
            ess_dem = o.essential
            ess_got = sum(c.demand_w for c in o.circuits if c.kind == "essential" and ok and on[o.id].get(c.name, False))
            pump_c = [c for c in o.circuits if c.name == "pump"]
            if pump_c and ok and on[o.id].get("pump", False):
                pump_left = max(0.0, pump_left - pump_c[0].demand_w * dt_h)
            M.add(o, got, ess_dem, ess_got, v, dt_h)
            if ess_dem > 0 and ess_got < ess_dem - 1e-6:
                o.dark_min_acc += cfg.dt_min
            o.curtail_wh_acc += (o.demand - got) * dt_h
        # battery
        bat_out = served_src["BAT"] if live["BAT"] else 0.0
        charge = float(pv[t])
        if all(live[p] and BAND10[0] <= v_out[p] <= BAND10[1] for p in PHASES) and (hours[t] < 5 or hours[t] >= 23):
            charge += cfg.grid_charge_w
        e_wh = soc * cfg.batt_wh + (charge * 0.95 - bat_out / 0.9) * dt_h
        spill = max(0.0, e_wh - cfg.batt_wh)
        M.pv_avail += pv[t] * dt_h
        M.pv_spill += min(spill / 0.95, pv[t] * dt_h)
        M.bat_wh += bat_out * dt_h
        soc = min(1.0, max(0.0, e_wh / cfg.batt_wh))
        M.min_soc = min(M.min_soc, soc)
        M.lvd_steps += soc <= cfg.lvd_soc
        # network friendliness: spread of this cluster's phase loads
        pl = [load[p] if live[p] else 0.0 for p in PHASES]
        M.spread.append(max(pl) - min(pl))
        vl = [v_out[p] for p in PHASES if live[p] and e[p] >= DEAD_V]
        if len(vl) == 3:
            M.vspread.append(max(vl) - min(vl))
        prev_extra = extra
        prev_load = {s: (load[s] if live[s] else 0.0) for s in SOURCES}
        if record:
            rec.append(dict(t=idx[t], **{f"src_{o.id}": o.current for o in outs},
                            **{f"v_{o.id}": (v_out[o.current] if o.current and live[o.current] else 0.0) for o in outs},
                            **{f"srv_{o.id}": draw[o.id] if (o.current and live[o.current]) else 0.0 for o in outs},
                            **{f"dem_{o.id}": o.demand for o in outs},
                            soc=soc, **{f"V{p}": e[p] for p in PHASES}))
    out = M.summary()
    out["policy"] = policy.name
    if record:
        out["trace"] = pd.DataFrame(rec).set_index("t")
    return out


class _Metrics:
    def __init__(self, cfg: TwinConfig):
        self.cfg = cfg
        self.skip = 0
        self.steps = 0
        self.dem = {o: 0.0 for o in OUTPUTS}
        self.srv = {o: 0.0 for o in OUTPUTS}
        self.ess_dem = {o: 0.0 for o in OUTPUTS}
        self.ess_srv = {o: 0.0 for o in OUTPUTS}
        self.dark_h = {o: 0.0 for o in OUTPUTS}
        self.in6 = 0.0
        self.in10 = 0.0
        self.e_srv = 0.0
        self.ov253_h = {o: 0.0 for o in OUTPUTS}
        self.ov270 = 0
        self.uv207_h = {o: 0.0 for o in OUTPUTS}
        self.trips = {s: 0 for s in SOURCES}
        self.transfers = 0
        self.pump_days = 0
        self.pump_met = 0
        self.pv_avail = 0.0
        self.pv_spill = 0.0
        self.bat_wh = 0.0
        self.min_soc = 1.0
        self.lvd_steps = 0
        self.spread: List[float] = []
        self.vspread: List[float] = []

    def add(self, o: Output, got, ess_dem, ess_got, v, dt_h):
        k = o.id
        self.dem[k] += o.demand * dt_h
        self.srv[k] += got * dt_h
        self.ess_dem[k] += ess_dem * dt_h
        self.ess_srv[k] += ess_got * dt_h
        if ess_dem > 0 and ess_got < ess_dem - 1e-6:
            self.dark_h[k] += dt_h
        if got > 0:
            self.e_srv += got * dt_h
            self.in6 += got * dt_h * (BAND6[0] <= v <= BAND6[1])
            self.in10 += got * dt_h * (BAND10[0] <= v <= BAND10[1])
            if v > BAND10[1]:
                self.ov253_h[k] += dt_h
            if v < BAND10[0]:
                self.uv207_h[k] += dt_h
            if v > OV_TRIP_V:
                self.ov270 += 1
        if k == "O1":
            self.steps += 1

    def summary(self) -> dict:
        days = max(1.0, self.steps * self.cfg.dt_min / 1440.0)
        res = {k: self.srv[k] / max(self.dem[k], 1e-9) for k in OUTPUTS}
        x = np.array([res["O2"], res["O3"]])
        return dict(
            days=round(days, 1),
            energy_served_pct=round(100 * sum(self.srv.values()) / max(sum(self.dem.values()), 1e-9), 2),
            served_pct_by_output={k: round(100 * v, 2) for k, v in res.items()},
            essential_served_pct=round(100 * sum(self.ess_srv.values()) / max(sum(self.ess_dem.values()), 1e-9), 3),
            dark_hours_by_output={k: round(v, 1) for k, v in self.dark_h.items()},
            dark_hours_total=round(sum(self.dark_h.values()), 1),
            critical_dark_hours=round(self.dark_h["O1"], 1),
            energy_in_band6_pct=round(100 * self.in6 / max(self.e_srv, 1e-9), 2),
            energy_in_band10_pct=round(100 * self.in10 / max(self.e_srv, 1e-9), 2),
            overvolt253_hours=round(sum(self.ov253_h.values()), 1),
            undervolt207_hours=round(sum(self.uv207_h.values()), 1),
            exposures_over_270V=int(self.ov270),
            protection_trips=dict(self.trips),
            protection_trips_total=int(sum(self.trips.values())),
            source_transfers=int(self.transfers),
            transfers_per_day=round(self.transfers / days, 2),
            pump_quota_met_pct=round(100 * self.pump_met / max(self.pump_days, 1), 1),
            residential_jain=round(float(x.sum() ** 2 / (len(x) * (x ** 2).sum())), 4),
            battery_cycles=round(self.bat_wh / self.cfg.batt_wh, 1),
            min_soc=round(self.min_soc, 3),
            lvd_hours=round(self.lvd_steps * self.cfg.dt_min / 60.0, 1),
            pv_used_pct=round(100 * (1 - self.pv_spill / max(self.pv_avail, 1e-9)), 1),
            phase_spread_kw_mean=round(float(np.mean(self.spread)) / 1000.0, 3),
            phase_spread_kw_p95=round(float(np.percentile(self.spread, 95)) / 1000.0, 3),
            phase_voltage_spread_v_mean=round(float(np.mean(self.vspread)), 2),
            skipped_steps_no_data=int(self.skip),
        )
