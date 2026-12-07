"""Saanjh v3.2: one dispatcher for source distribution AND load distribution.

The panel is a crossbar: every output (a contactor group) can be fed from any source that has a
contactor in that group (grid phases R/Y/B, the battery/solar inverter). The existing project only
decides WHICH SOURCE feeds each output (an automatic transfer switch). Saanjh v3.1 only decides
HOW MUCH each home may draw (water-filling with personal floors). v3.2 decides both, in one step:

  1. Source health   each source is GOOD / DEGRADED / POOR / DEAD / OVERVOLT, with confirm and
                     restore timers (hysteresis), so one bad reading never moves a load.
  2. Source layer    choose the output -> source map that minimises one cost: bad voltage seen by
                     loads + capacity shortfall + switching + battery use + phase unbalance. Four
                     outputs x four sources is only 256 maps, so every map is checked.
  3. Load layer      on each source, if the demand placed on it exceeds its capacity, cap the
                     outputs by water-filling with floors, x_j = min(d_j, max(c, f_j)), then switch
                     sub-circuits (comfort, heavy, deferrable) to fit each cap. Essential circuits
                     are the floor and are the last thing ever switched off.
  4. Order of work   shed first, then transfer: the receiving source never sees the full load of
                     the output it is picking up (the existing logic transfers first and can trip
                     the receiving inverter).

Pure functions and small classes, no hardware: the same code runs in the digital twin
(`twin.py`) and on the Pi (`panel.py`). Units: watts, volts, minutes.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

V_NOM = 230.0
BAND6 = (V_NOM * 0.94, V_NOM * 1.06)     # 216.2 .. 243.8 V  (Indian Electricity Rules 1956, r.54: +/-6 % at LT)
BAND10 = (V_NOM * 0.90, V_NOM * 1.10)    # 207 .. 253 V
DEAD_V = 100.0                           # the existing project's failure threshold
OV_TRIP_V = 270.0                        # instant disconnect (neutral-shift territory)

SHED_ORDER = ("deferrable", "heavy", "comfort")   # first switched off -> last; "essential" is the floor
CLASS_WEIGHT = {"critical": 3.0, "residential": 1.0, "community": 0.8}


# --------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------
@dataclass
class Circuit:
    name: str
    kind: str              # essential | comfort | heavy | deferrable
    demand_w: float        # what it would draw now if switched on (0 if the appliance is off)


@dataclass
class Output:
    id: str
    cls: str                               # critical | residential | community
    allowed: Sequence[str]                 # sources with a contactor in this group
    circuits: List[Circuit]
    current: Optional[str] = None          # source feeding it now (None = open)
    minutes_since_switch: float = 1e9
    dark_min_acc: float = 0.0              # cumulative minutes with the floor unmet (for rotation)
    curtail_wh_acc: float = 0.0            # cumulative curtailment (for fair tie-breaks)

    @property
    def demand(self) -> float:
        return sum(c.demand_w for c in self.circuits)

    @property
    def floor(self) -> float:
        """Watts this output is never cut below: its essential circuits, or all of it if critical."""
        if self.cls == "critical":
            return self.demand
        return sum(c.demand_w for c in self.circuits if c.kind == "essential")

    @property
    def essential(self) -> float:
        return sum(c.demand_w for c in self.circuits if c.kind == "essential")


@dataclass
class Source:
    id: str
    kind: str                  # phase | inverter
    v: float                   # measured (or replayed) voltage
    cap_w: float               # usable capacity now (rating x derate x any DISCOM load limit)
    soc: Optional[float] = None
    pv_w: float = 0.0          # inverter only: solar power available now
    tripped: bool = False      # protection open (MCB, inverter overload, low-voltage disconnect)


@dataclass
class Plan:
    assign: Dict[str, Optional[str]]                 # output -> source (None = open)
    on: Dict[str, Dict[str, bool]]                   # output -> circuit -> closed?
    caps: Dict[str, float]                           # output -> watt cap from water-filling
    served_w: Dict[str, float]
    cost: float = 0.0
    notes: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------------
# 1. source health with hysteresis
# --------------------------------------------------------------------------------------------
class SourceHealth:
    """Per-source state machine.

    DEAD (< 100 V) and OVERVOLT (> 270 V) are acted on at once. POOR (outside +/-10 %) must persist
    `confirm_min` before the source is treated as poor. After any bad state the source must read
    healthy for `restore_min` before loads are moved back (the existing logic moves back at once,
    which makes contactors chatter on a flickering supply).
    """

    def __init__(self, confirm_min: float = 2.0, restore_min: float = 10.0):
        self.confirm = confirm_min
        self.restore = restore_min
        self.state = "good"
        self.bad_for = 0.0
        self.good_for = 1e9

    @staticmethod
    def raw(v: float) -> str:
        if v is None or not np.isfinite(v) or v < DEAD_V:
            return "dead"
        if v > OV_TRIP_V:
            return "overvolt"
        if v < BAND10[0] or v > BAND10[1]:
            return "poor"
        if v < BAND6[0] or v > BAND6[1]:
            return "degraded"
        return "good"

    def update(self, v: float, dt_min: float) -> str:
        r = self.raw(v)
        if r in ("dead", "overvolt"):
            self.state, self.bad_for, self.good_for = r, self.bad_for + dt_min, 0.0
            return self.state
        if r == "poor":
            self.bad_for += dt_min
            self.good_for = 0.0
            if self.bad_for >= self.confirm or self.state in ("dead", "overvolt", "poor"):
                self.state = "poor"
            return self.state
        # good or degraded reading
        self.bad_for = 0.0
        self.good_for += dt_min
        if self.state in ("dead", "overvolt", "poor") and self.good_for < self.restore:
            return self.state                       # still on probation
        self.state = r
        return self.state


def usable(state: str) -> bool:
    return state in ("good", "degraded", "poor")


def quality_penalty(state: str, v: float) -> float:
    """0 inside +/-6 %, rising to 1 at +/-10 %, 3+ outside; inf if the source cannot be used."""
    if not usable(state):
        return float("inf")
    dev = abs(v - V_NOM) / V_NOM
    if dev <= 0.06:
        return 0.0
    if dev <= 0.10:
        return (dev - 0.06) / 0.04
    return 3.0 + 10.0 * (dev - 0.10)


# --------------------------------------------------------------------------------------------
# 3. load layer: water-filling with floors, then circuits
# --------------------------------------------------------------------------------------------
def water_fill(d: np.ndarray, f: np.ndarray, cap: float) -> np.ndarray:
    """x_j = min(d_j, max(c, f_j)) with sum x_j = cap (if the floors fit). Returns x."""
    d = np.asarray(d, float)
    f = np.minimum(np.asarray(f, float), d)
    if d.sum() <= cap:
        return d.copy()
    if f.sum() >= cap:
        return f * (cap / f.sum()) if f.sum() > 0 else np.zeros_like(d)
    lo, hi = 0.0, float(d.max())
    for _ in range(50):
        c = 0.5 * (lo + hi)
        if np.minimum(d, np.maximum(c, f)).sum() > cap:
            hi = c
        else:
            lo = c
    return np.minimum(d, np.maximum(lo, f))


def _fit_circuits(out: Output, cap_w: float) -> Tuple[Dict[str, bool], float]:
    """Close essential, then comfort, heavy, deferrable while they fit under cap_w."""
    on = {c.name: False for c in out.circuits}
    used = 0.0
    for c in out.circuits:
        if c.kind == "essential":
            on[c.name] = True
            used += c.demand_w
    for kind in reversed(SHED_ORDER):            # comfort first, deferrable last
        for c in out.circuits:
            if c.kind == kind and c.demand_w > 0 and used + c.demand_w <= cap_w + 1e-6:
                on[c.name] = True
                used += c.demand_w
    for c in out.circuits:                       # appliances that are off cost nothing; leave closed
        if c.demand_w <= 0:
            on[c.name] = True
    return on, used


def allocate_on_source(outs: List[Output], cap_w: float) -> Tuple[Dict[str, Dict[str, bool]], Dict[str, float], Dict[str, float], List[str]]:
    """Load layer for the outputs sharing one source."""
    notes: List[str] = []
    on: Dict[str, Dict[str, bool]] = {}
    caps: Dict[str, float] = {}
    served: Dict[str, float] = {}
    if not outs:
        return on, caps, served, notes
    floors = np.array([o.floor for o in outs])
    ess = np.array([o.essential for o in outs])
    if ess.sum() > cap_w + 1e-6:
        # not even every essential circuit fits: critical first, then rotate by darkness so far
        notes.append("essentials exceed capacity: rotating")
        order = sorted(outs, key=lambda o: (o.cls != "critical", o.dark_min_acc))
        left = cap_w
        for o in order:
            caps[o.id] = o.essential if o.essential <= left + 1e-6 else 0.0
            left -= caps[o.id]
        for o in outs:
            if caps[o.id] <= 0 and o.essential > 0:
                on[o.id] = {c.name: False for c in o.circuits}
                served[o.id] = 0.0
            else:
                on[o.id], served[o.id] = _fit_circuits(o, caps[o.id])
        return on, caps, served, notes
    if floors.sum() > cap_w + 1e-6:
        # every essential fits but a critical output's full demand does not: essentials for all,
        # then the critical outputs' other circuits, then water-filling for the rest
        notes.append("critical demand exceeds spare capacity")
        left = cap_w - ess.sum()
        crit = [o for o in outs if o.cls == "critical"]
        floors = ess.copy()
        for i, o in enumerate(outs):
            if o.cls == "critical":
                extra = min(o.demand - o.essential, max(0.0, left))
                floors[i] = o.essential + extra
                left -= extra
    d = np.array([o.demand for o in outs])
    x = water_fill(d, floors, cap_w)
    for o, xi in zip(outs, x):
        caps[o.id] = float(xi)
        on[o.id], served[o.id] = _fit_circuits(o, float(xi))
    # second pass: circuits are on/off, so caps leave slack; hand it out, least-served first
    left = cap_w - sum(served.values())
    for o in sorted(outs, key=lambda o: (served[o.id] / max(o.demand, 1e-9), -o.curtail_wh_acc)):
        for kind in reversed(SHED_ORDER):
            for c in o.circuits:
                if c.kind == kind and not on[o.id][c.name] and 0 < c.demand_w <= left + 1e-6:
                    on[o.id][c.name] = True
                    served[o.id] += c.demand_w
                    left -= c.demand_w
    return on, caps, served, notes


# --------------------------------------------------------------------------------------------
# 2. source layer: score every output -> source map
# --------------------------------------------------------------------------------------------
@dataclass
class Weights:
    quality: float = 2.0         # per kW of demand x quality penalty (x class weight)
    deficit: float = 40.0        # per kW that would have to be curtailed
    floor_deficit: float = 200.0 # per kW of floors that cannot be met
    floor_breach: float = 100.0  # once per source whose floors do not fit (someone's essentials go dark)
    switch: float = 3.0          # per contactor transfer (each is a ~0.3 s break for that output)
    unbalance: float = 0.5       # per kW of spread between grid-phase loads
    battery: float = 0.6         # per kW drawn from the battery at full charge (rises as it empties)
    solar_bonus: float = 0.8     # per kW of the inverter's load covered by solar that would be spilled
    solar_soc: float = 0.9       # the battery counts as full (solar would be spilled) above this
    noncritical_below_reserve: float = 50.0
    below_reserve: float = 30.0  # per kW from the battery below the reserve (any output)
    exposure_kw: float = 0.5     # bad voltage costs something even at light load (appliances see it)


class Dispatcher:
    """Saanjh v3.2: call `plan()` every control period with fresh sources and outputs.

    Options used by the bench controller (all off by default, so the field study is unchanged):
      unit_w               watts that count as one "kW" in the cost weights. The weights were set for
                           field loads in kW; on the bench (tens of watts) use about 100, so a 150 W
                           inverter is weighed like a 1.5 kW one.
      reserve_floors_only  below `reserve_soc` an inverter serves only the floors on it (essentials,
                           and a critical output's demand); comfort, heavy and pump circuits are shed.
      probation_fallback   an output with no usable source may take a live source that is still on
                           its restore probation, for its floor only, instead of staying dark.
    """

    def __init__(self, source_ids: Sequence[str], dwell_min: float = 60.0, reserve_soc: float = 0.4,
                 min_soc: float = 0.15, confirm_min: float = 2.0, restore_min: float = 10.0,
                 weights: Optional[Weights] = None, load_layer: bool = True, unit_w: float = 1000.0,
                 reserve_floors_only: bool = False, probation_fallback: bool = False):
        self.sids = list(source_ids)
        self.load_layer = load_layer
        self.health = {s: SourceHealth(confirm_min, restore_min) for s in self.sids}
        self.dwell = dwell_min
        self.reserve = reserve_soc
        self.min_soc = min_soc
        self.w = weights or Weights()
        self.unit_w = float(unit_w)
        self.reserve_floors_only = reserve_floors_only
        self.probation_fallback = probation_fallback
        self.state: Dict[str, str] = {s: "good" for s in self.sids}
        self.probation: set = set()

    # -- health ----------------------------------------------------------------------------
    def update_health(self, sources: Dict[str, Source], dt_min: float) -> Dict[str, str]:
        for s in self.sids:
            src = sources[s]
            st = self.health[s].update(src.v, dt_min)
            if src.tripped:
                st = "dead"
            if src.kind == "inverter" and src.soc is not None and src.soc <= self.min_soc:
                st = "dead"
            self.state[s] = st
        return dict(self.state)

    # -- plan --------------------------------------------------------------------------------
    def _floors_only(self, src: Source) -> bool:
        if src.id in self.probation:
            return True
        return (self.reserve_floors_only and src.kind == "inverter" and src.soc is not None
                and src.soc < self.reserve)

    def plan(self, sources: Dict[str, Source], outputs: List[Output], dt_min: float,
             update_health: bool = True) -> Plan:
        """dt_min: minutes since the last health update. Pass update_health=False when the caller
        already updates health every poll (the bench controller does, so the console shows it)."""
        st = self.update_health(sources, dt_min) if update_health else dict(self.state)
        S = len(self.sids)
        sidx = {s: i for i, s in enumerate(self.sids)}
        opts: List[List[Optional[str]]] = []
        # sources still on restore probation that read alive now (used only by dark outputs)
        self.probation = set()
        if self.probation_fallback:
            for s in self.sids:
                src = sources[s]
                low_batt = src.kind == "inverter" and src.soc is not None and src.soc <= self.min_soc
                if (st[s] == "dead" and not src.tripped and not low_batt
                        and SourceHealth.raw(src.v) in ("good", "degraded")):
                    self.probation.add(s)
        # a source that cannot carry what is on it now, or is outside +/-10 %, releases its outputs
        on_now: Dict[str, float] = {s: 0.0 for s in self.sids}
        for o in outputs:
            if o.current in on_now:
                on_now[o.current] += o.demand
        stressed = {s for s in self.sids if on_now[s] > sources[s].cap_w + 1e-6 or st[s] == "poor"}
        for o in outputs:
            cand = [s for s in o.allowed if s in sources and usable(st[s])]
            cur_ok = o.current is not None and o.current in cand
            if cur_ok and o.minutes_since_switch < self.dwell and o.current not in stressed:
                cand = [o.current]                 # dwell: no voluntary move yet
            if not cand:
                cand = [s for s in o.allowed if s in self.probation]   # dark: a probation source, floor only
            if not cand:
                cand = [None]                      # nothing usable: open the group
            opts.append(cand)
        combos = list(itertools.product(*opts))     # <= 4^4 = 256 on this panel
        best, best_cost = self._score(combos, sources, outputs, st)
        assign = {o.id: s for o, s in zip(outputs, best)}
        # load layer per source
        on: Dict[str, Dict[str, bool]] = {}
        caps: Dict[str, float] = {}
        served: Dict[str, float] = {}
        notes: List[str] = []
        for s in self.sids:
            group = [o for o in outputs if assign[o.id] == s]
            if not self.load_layer:                # ablation: source layer only, nothing shed
                for o in group:
                    on[o.id] = {c.name: True for c in o.circuits}
                    caps[o.id] = o.demand
                    served[o.id] = o.demand
                continue
            cap = sources[s].cap_w
            if group and self._floors_only(sources[s]):
                cap = min(cap, sum(o.floor for o in group))
                notes.append(f"{s}: floors only ({'probation' if s in self.probation else 'battery below reserve'})")
            a, c, v, n = allocate_on_source(group, cap)
            on.update(a); caps.update(c); served.update(v); notes += [f"{s}: {x}" for x in n]
        for o in outputs:
            if assign[o.id] is None:
                on[o.id] = {c.name: False for c in o.circuits}
                caps[o.id] = 0.0
                served[o.id] = 0.0
        return Plan(assign=assign, on=on, caps=caps, served_w=served, cost=best_cost, notes=notes)

    def _score(self, combos, sources: Dict[str, Source], outputs: List[Output], st: Dict[str, str]):
        """Vectorised cost of every candidate map; returns (best map, its cost)."""
        S, J, K = len(self.sids), len(outputs), len(combos)
        sidx = {s: i for i, s in enumerate(self.sids)}
        idx = np.array([[S if s is None else sidx[s] for s in c] for c in combos], dtype=int)  # K x J
        u = self.unit_w
        d_kw = np.array([o.demand for o in outputs]) / u
        f_kw = np.array([o.floor for o in outputs]) / u
        cw = np.array([CLASS_WEIGHT.get(o.cls, 1.0) for o in outputs])
        crit = np.array([o.cls == "critical" for o in outputs])
        cur = np.array([S if o.current is None else sidx.get(o.current, S) for o in outputs])
        cap_kw = np.array([sources[s].cap_w for s in self.sids]) / u

        def qp(s):
            if s in self.probation:                # live but on probation: its raw quality plus a surcharge
                return quality_penalty(SourceHealth.raw(sources[s].v), sources[s].v) + 1.0
            return min(quality_penalty(st[s], sources[s].v), 1e6)
        q = np.array([qp(s) for s in self.sids] + [0.0])
        inv = np.array([sources[s].kind == "inverter" for s in self.sids] + [False])
        soc = np.array([(sources[s].soc if sources[s].soc is not None else 1.0) for s in self.sids] + [1.0])
        rows = np.arange(K)
        load = np.zeros((K, S + 1))
        floor = np.zeros((K, S + 1))
        cost = np.zeros(K)
        for j in range(J):
            k = idx[:, j]
            load[rows, k] += d_kw[j]
            floor[rows, k] += f_kw[j]
            opened = k == S
            cost += np.where(opened, self.w.floor_deficit * f_kw[j] + self.w.deficit * d_kw[j],
                             self.w.quality * cw[j] * q[k] * (d_kw[j] + self.w.exposure_kw))
            cost += np.where((cur[j] != S) & (k != cur[j]) & ~opened, self.w.switch, 0.0)
            if not crit[j]:
                cost += np.where(inv[k] & (soc[k] < self.reserve), self.w.noncritical_below_reserve, 0.0)
        L, F = load[:, :S], floor[:, :S]
        cap_eff = np.broadcast_to(cap_kw, (K, S)).copy()
        for s in self.sids:                        # a floors-only source will shed everything above its floors
            if self._floors_only(sources[s]):
                cap_eff[:, sidx[s]] = np.minimum(cap_kw[sidx[s]], F[:, sidx[s]])
        cost += self.w.deficit * np.maximum(0.0, L - cap_eff).sum(axis=1)
        cost += self.w.floor_deficit * np.maximum(0.0, F - cap_kw).sum(axis=1)
        cost += self.w.floor_breach * (F > cap_kw + 1e-9).sum(axis=1)
        for s in self.sids:
            src = sources[s]
            if src.kind != "inverter":
                continue
            i = sidx[s]
            so = src.soc if src.soc is not None else 1.0
            cost += self.w.battery * (1.0 + 3.0 * max(0.0, 1.0 - so)) * L[:, i]
            if so < self.reserve:                  # keep the reserve for outages
                cost += self.w.below_reserve * L[:, i]
            if so >= self.w.solar_soc:             # battery full: this solar would be spilled
                cost -= self.w.solar_bonus * np.minimum(L[:, i], src.pv_w / u)
        ph = [sidx[s] for s in self.sids if sources[s].kind == "phase" and usable(st[s])]
        if len(ph) >= 2:
            cost += self.w.unbalance * (L[:, ph].max(axis=1) - L[:, ph].min(axis=1))
        b = int(np.argmin(cost))
        return combos[b], float(cost[b])


def transfer_sequence(old: Dict[str, Optional[str]], plan: Plan,
                      current_on: Dict[str, Dict[str, bool]]) -> List[Tuple[str, ...]]:
    """Order of hardware actions for one plan: shed first, then transfer, then restore.

    1. open every circuit the plan switches off (so the receiving source is never overloaded);
    2. for each output changing source: open the old contactor, wait the dead time, close the new
       one (done by SourceSelector, break-before-make);
    3. close circuits the plan switches on, one at a time (staggered, to limit inrush).
    """
    steps: List[Tuple[str, ...]] = []
    for oid, circ in plan.on.items():
        for name, want in circ.items():
            if not want and current_on.get(oid, {}).get(name, False):
                steps.append(("circuit_off", oid, name))
    for oid, src in plan.assign.items():
        if old.get(oid) != src:
            steps.append(("transfer", oid, str(src)))
    for oid, circ in plan.on.items():
        for name, want in circ.items():
            if want and not current_on.get(oid, {}).get(name, False):
                steps.append(("circuit_on", oid, name))
    return steps
