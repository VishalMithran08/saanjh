"""Run a dispatch policy on the crossbar panel (real RS-485 bus) or on a simulated one.

  python -m saanjh_rig.dispatch.panel --mock --policy saanjh            # laptop, simulated panel
  python -m saanjh_rig.dispatch.panel --mock --policy ats --stress AC2:18:50-19:40
  python -m saanjh_rig.dispatch.panel --hw                              # Pi: meters read, relays NOT driven
  python -m saanjh_rig.dispatch.panel --hw --armed --policy saanjh      # Pi: switches contactors

Layers, top to bottom:
  controller   saanjh (core.Dispatcher) | ats (the existing project's rules) | fixed
  emulator     the "grid" the bench pretends to be: replayed phase voltages (hardware in the loop),
               injected source outages, and a load-limit trip on each source (a source drawing more
               than 1.25 x its emulated capacity is opened for `reset_min`, the same for every policy)
  hardware     MeterBus + RelayBank(modbus_relay) + one SourceSelector per output (break-before-make)

Safety (unchanged from v3.1, see CLAUDE.md): every relay starts OFF and goes OFF on exit; each output's
source contactors are an exclusive group; a source change always goes through SourceSelector; a
dead (< 100 V) or over-voltage (> 270 V) source is opened at once, before any planning.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from ..clock import SimClock
from ..config import hm, hm_str
from ..hw.fakebus import FakePanelSerial
from ..hw.modbus import MeterBus, ModbusRTU
from ..hw.relays import RelayBank
from ..hw.selector import SourceSelector
from .core import BAND6, DEAD_V, OV_TRIP_V, Circuit, Dispatcher, Output, Source, transfer_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


# --------------------------------------------------------------------------------------------
def _spec(cfg: dict, oid: str, v) -> tuple:
    """Relay spec -> (module slave, relay number). An int is a relay on this output's own module
    (relay_modules[oid]); "26/3" names module 26, relay 3 (for panels whose groups are per source)."""
    if isinstance(v, str) and "/" in v:
        a, b = v.split("/")
        return int(a), int(b)
    return int(cfg["relay_modules"][oid]["slave"]), int(v)


def _module(cfg: dict, slave: int) -> dict:
    for m in cfg["relay_modules"].values():
        if int(m["slave"]) == int(slave):
            return m
    raise ValueError(f"no relay module with slave {slave} in relay_modules")


def load_cfg(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    used = {}
    for oid, o in cfg["outputs"].items():
        if o["default"] not in o["contactors"]:
            raise ValueError(f"{oid}: default source {o['default']} has no contactor")
        o["_contactors"] = {s: _spec(cfg, oid, k) for s, k in o["contactors"].items()}
        for name, c in o["circuits"].items():
            c["_when"] = [(hm(a), hm(b)) for a, b in c.get("when", [])]
            if "window" in c:
                c["_window"] = (hm(c["window"][0]), hm(c["window"][1]))
            if c.get("relay") is not None:
                c["_relay"] = _spec(cfg, oid, c["relay"])
        for name, sp in list(o["_contactors"].items()) + [(n, c["_relay"]) for n, c in o["circuits"].items() if "_relay" in c]:
            if sp in used:
                raise ValueError(f"{oid}.{name}: relay {sp[0]}/{sp[1]} already used by {used[sp]}")
            used[sp] = f"{oid}.{name}"
    return cfg


def pv_now(src_cfg: dict, t: float) -> float:
    """Solar power of an inverter source at grid minute t: `pv_w` is the peak, on the same clear-day
    shape as the field twin (sunrise about 06:12, sunset about 18:36). 0 when pv_w is 0 or unset."""
    peak = float(src_cfg.get("pv_w", 0) or 0)
    if peak <= 0:
        return 0.0
    h = (t % 1440) / 60.0
    return peak * max(0.0, float(np.sin(np.pi * (h - 6.2) / 12.4))) ** 1.2


def _in(t: float, windows) -> bool:
    t = t % 1440
    for a, b in windows:
        if (a <= t < b) if a < b else (t >= a or t < b):
            return True
    return False


def relay_banks(cfg: dict) -> dict:
    """One RelayBank bank per relay module, channels named '<output>.<source or circuit>'."""
    banks = {}
    for m in cfg["relay_modules"].values():
        banks[f"mod_{m['slave']}"] = dict(driver="modbus_relay", pins={}, **m)
    for oid, o in cfg["outputs"].items():
        for s, (sl, k) in o["_contactors"].items():
            banks[f"mod_{sl}"]["pins"][f"{oid}.{s}"] = k
        for name, c in o["circuits"].items():
            if "_relay" in c:
                sl, k = c["_relay"]
                banks[f"mod_{sl}"]["pins"][f"{oid}.{name}"] = k
    return {"banks": banks}


# --------------------------------------------------------------------------------------------
class GridEmulator:
    """What the bench pretends the grid is doing. Same for every policy."""

    def __init__(self, cfg: dict, replay: Optional[pd.DataFrame], start: pd.Timestamp, stress: List[tuple],
                 trip_factor: float = 1.0, inv_trip_factor: float = 1.10, reset_min: float = 30.0,
                 limits: Optional[List[tuple]] = None):
        self.cfg = cfg
        self.replay = replay
        self.start = start
        self.stress = stress              # (source, t0_min, t1_min)
        self.trip_factor = trip_factor
        self.inv_trip_factor = inv_trip_factor
        self.reset_min = reset_min
        self.limits = limits or []        # (t0_min, t1_min, factor) on every phase source
        self.trip_until: Dict[str, float] = {s: -1.0 for s in cfg["sources"]}
        self.trips = {s: 0 for s in cfg["sources"]}

    def voltage(self, sid: str, t: float, measured: Optional[float]) -> float:
        if t < self.trip_until[sid]:
            return 0.0
        for s, a, b in self.stress:
            if s == sid and a <= t < b:
                return 0.0
        src = self.cfg["sources"][sid]
        if self.replay is not None and src.get("replay"):
            # whole seconds: live runs have fractional grid minutes, and pandas refuses to look a
            # nanosecond timestamp up in the recording's microsecond index
            ts = (self.start + pd.Timedelta(minutes=float(t))).floor("s")
            try:
                v = float(self.replay[src["replay"]].asof(ts))
            except Exception:
                v = float("nan")
            if np.isfinite(v):
                return v
        return measured if measured is not None else 230.0

    def cap(self, sid: str, t: float) -> float:
        src = self.cfg["sources"][sid]
        c = float(src["cap_w"])
        if src["kind"] != "inverter":
            for a, b, f in self.limits:
                if a <= t % 1440 < b:
                    c *= f
        return c

    def check_trip(self, sid: str, t: float, p_w: float) -> bool:
        """Phase sources: a load-limit meter trips if the 10-min step's load exceeds the limit
        (IS 15959 load control trips after a sustained excess). Inverters: overload above 1.1 x."""
        src = self.cfg["sources"][sid]
        f = self.inv_trip_factor if src["kind"] == "inverter" else self.trip_factor
        if t >= self.trip_until[sid] and p_w > f * self.cap(sid, t) + 1e-6:
            self.trip_until[sid] = t + self.reset_min
            self.trips[sid] += 1
            return True
        return False


class BenchPlant:
    """Mock mode only: turns relay states on the fake bus into meter readings."""

    def __init__(self, cfg: dict, fake: FakePanelSerial):
        self.cfg = cfg
        self.fake = fake
        self.soc = {s: float((x.get("battery") or {}).get("soc0", 0.9)) for s, x in cfg["sources"].items()
                    if x["kind"] == "inverter"}
        self.parallel_events = 0
        self.t = 0.0                      # grid minute, set by the runner (for the solar profile)

    def _closed(self, spec: tuple) -> bool:
        m = _module(self.cfg, spec[0])
        return self.fake.relay(int(spec[0]), int(spec[1]), int(m.get("register_base", 3)), int(m.get("on_value", 1)))

    def update(self, v_src: Dict[str, float], dt_h: float) -> Dict[str, float]:
        cfg, dev = self.cfg, self.fake.dev
        addr = {n: d["address"] for n, d in cfg["devices"].items()}
        load = {s: 0.0 for s in cfg["sources"]}
        for oid, o in cfg["outputs"].items():
            fed = [s for s, sp in o["_contactors"].items() if self._closed(sp)]
            if len(fed) > 1:
                self.parallel_events += 1
            src = fed[0] if fed else None
            p = 0.0
            if src is not None and v_src.get(src, 0) >= DEAD_V:
                for name, c in o["circuits"].items():
                    if c.get("relay") is None:
                        p += c["w"] if (not c.get("_when") or o.get("_t_in", {}).get(name, True)) else 0.0
                    elif self._closed(c["_relay"]):
                        p += c["w"]
                load[src] += p
            if o.get("meter") in addr:                       # output meters are optional
                dev[addr[o["meter"]]].update(v=v_src.get(src, 0.0) if src else 0.0, p=p, i=p / 230.0)
        for sid, s in cfg["sources"].items():
            if s.get("meter") and s["meter"] in addr:
                dev[addr[s["meter"]]].update(v=v_src.get(sid, 0.0), p=load[sid], i=load[sid] / 230.0)
            if s["kind"] == "inverter":
                b = s["battery"]
                self.soc[sid] = max(0.0, min(1.0, self.soc[sid] + (pv_now(s, self.t) * 0.95 - load[sid] / 0.85) * dt_h / b["wh"]))
                vb = b["v_empty"] + (b["v_full"] - b["v_empty"]) * self.soc[sid]
                if s.get("dc_meter") in addr:
                    dev[addr[s["dc_meter"]]].update(v=vb, i=load[sid] / 0.85 / vb, p=load[sid] / 0.85)
        return load


def fake_devices(cfg: dict) -> Dict[int, dict]:
    devs = {}
    for name, d in cfg["devices"].items():
        devs[int(d["address"])] = {"type": d["type"], "v": 230.0, "i": 0.0, "p": 0.0}
        if d["type"] in ("mfm14dc", "mfm_dc"):
            devs[int(d["address"])].update(v=12.4, order=d.get("float_order", "CDAB"))
    for oid, m in cfg["relay_modules"].items():
        devs[int(m["slave"])] = {"type": "relay7", "regs": [0] * 16}
    return devs


# --------------------------------------------------------------------------------------------
# controllers
# --------------------------------------------------------------------------------------------
class FixedController:
    name = "fixed"

    def __init__(self, cfg):
        self.cfg = cfg

    def decide(self, t, sources: Dict[str, Source], outs: List[Output], dt):
        return ({o.id: self.cfg["outputs"][o.id]["default"] for o in outs},
                {o.id: {c.name: True for c in o.circuits} for o in outs})


class AtsController(FixedController):
    """The existing project's rules (section 7.3 of its document): a source under 100 V has failed;
    its outputs go to the available source with the lowest current; back as soon as it returns."""
    name = "ats"

    def decide(self, t, sources, outs, dt):
        live = [s for s, x in sources.items() if x.v >= DEAD_V]
        if not live:
            return FixedController.decide(self, t, sources, outs, dt)
        load = {s: 0.0 for s in sources}
        for o in outs:
            if o.current in load:
                load[o.current] += o.demand
        assign = {}
        for o in outs:
            home = self.cfg["outputs"][o.id]["default"]
            if sources[home].v >= DEAD_V:
                assign[o.id] = home
            elif o.current in live:
                assign[o.id] = o.current
            else:
                assign[o.id] = min([s for s in live if s in o.allowed], key=lambda s: load[s])
                load[assign[o.id]] += o.demand
        return assign, {o.id: {c.name: True for c in o.circuits} for o in outs}


class SaanjhController:
    name = "saanjh"

    def __init__(self, cfg):
        d = cfg.get("dispatcher", {})
        self.d = Dispatcher(list(cfg["sources"]), dwell_min=d.get("dwell_min", 60), confirm_min=d.get("confirm_min", 10),
                            restore_min=d.get("restore_min", 20), reserve_soc=d.get("reserve_soc", 0.4),
                            min_soc=d.get("min_soc", 0.15), unit_w=d.get("unit_w", 1000.0),
                            reserve_floors_only=bool(d.get("reserve_floors_only", False)),
                            probation_fallback=bool(d.get("probation_fallback", False)))

    def decide(self, t, sources, outs, dt):
        p = self.d.plan(sources, outs, dt)
        return p.assign, p.on


CONTROLLERS = {"fixed": FixedController, "ats": AtsController, "saanjh": SaanjhController}


# --------------------------------------------------------------------------------------------
class PanelRunner:
    def __init__(self, cfg: dict, policy: str = "saanjh", mock: bool = True, armed: bool = False,
                 replay: Optional[pd.DataFrame] = None, start: str = "2025-08-08 00:00", stress=None,
                 log_dir: str = "runs/panel", live: bool = False, serial_obj=None, limits=None, clock=None):
        self.cfg = cfg
        self.mock = mock
        self.armed = armed or mock          # in mock mode the fake relays are always driven
        self.live = live
        self.clock = clock or SimClock(0.0)
        self.fake = None
        if mock:
            self.fake = FakePanelSerial(fake_devices(cfg))
            serial_obj = self.fake
        bus = ModbusRTU(cfg["bus"]["port"], int(cfg["bus"].get("baud", 9600)), serial_obj=serial_obj)
        if mock:
            bus.gap = 0.0                   # the fake bus needs no inter-frame silence (keeps mock runs fast)
        self.meters = MeterBus({"bus": cfg["bus"], "devices": cfg["devices"]}, serial_factory=lambda key: bus.ser)
        if mock:
            for p in self.meters.ports.values():
                p.gap = 0.0
        self.relays = RelayBank(relay_banks(cfg), mock=not self.armed, clock=self.clock, modbus=bus)
        if not mock and not armed:
            print("listen-only: meters are read, relays are NOT driven", file=sys.stderr)
        ic = cfg.get("interlock", {})
        self.sel = {oid: SourceSelector(oid, {s: f"{oid}.{s}" for s in o["contactors"]}, self.relays, self.clock,
                                        dead_time_s=ic.get("dead_time_s", 0.5), min_dwell_s=ic.get("min_dwell_s", 5.0))
                    for oid, o in cfg["outputs"].items()}
        self.ctrl = CONTROLLERS[policy](cfg)
        self.policy = policy
        self.emu = GridEmulator(cfg, replay, pd.Timestamp(start), stress or [], limits=limits)
        self.plant = BenchPlant(cfg, self.fake) if mock else None
        self.outs = []
        for oid, o in cfg["outputs"].items():
            circ = [Circuit(n, "essential" if n == "essential" else n, 0.0) for n in o["circuits"]]
            self.outs.append(Output(id=oid, cls=o["cls"], allowed=list(o["contactors"]), circuits=circ, current=None))
        self.pump_left = {oid: {n: c.get("kwh_day", 0) * 1000 for n, c in o["circuits"].items()}
                          for oid, o in cfg["outputs"].items()}
        self.on_now = {o.id: {c.name: False for c in o.circuits} for o in self.outs}
        self._inv_off: Dict[str, bool] = {}
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, f"panel_{policy}_{'mock' if mock else 'hw'}.csv")
        self.m = dict(req_wh=0.0, srv_wh=0.0, ess_unmet_min=0.0, crit_unmet_min=0.0, transfers=0,
                      in_band_wh=0.0, over270_min=0.0, curtailed_wh=0.0)

    # -- per-step helpers -------------------------------------------------------------------
    def _demand(self, t: float, dt_min: float):
        for o in self.outs:
            oc = self.cfg["outputs"][o.id]["circuits"]
            for c in o.circuits:
                cc = oc[c.name]
                if "kwh_day" in cc:
                    if t % 1440 < dt_min:
                        self.pump_left[o.id][c.name] = cc["kwh_day"] * 1000
                    inwin = _in(t, [cc["_window"]])
                    c.demand_w = cc["w"] if (inwin and self.pump_left[o.id][c.name] > 0.5) else 0.0
                elif cc.get("_when"):
                    c.demand_w = cc["w"] if _in(t, cc["_when"]) else 0.0
                else:
                    c.demand_w = cc["w"]
            self.cfg["outputs"][o.id]["_t_in"] = {c.name: c.demand_w > 0 for c in o.circuits}

    def _sources(self, t: float, readings: dict) -> Dict[str, Source]:
        out = {}
        for sid, s in self.cfg["sources"].items():
            r = readings.get(s.get("meter")) if s.get("meter") else None
            v = self.emu.voltage(sid, t, r["v"] if r else None)
            soc = None
            if s["kind"] == "inverter":
                dc = readings.get(s.get("dc_meter")) if s.get("dc_meter") else None
                b = s["battery"]
                if dc and dc.get("v") and not dc.get("stale"):
                    soc = float(np.clip((dc["v"] - b["v_empty"]) / (b["v_full"] - b["v_empty"]), 0, 1))
                elif s.get("dc_meter"):
                    # its DC meter is silent (panel unpowered, RS-485 not connected): we cannot see the
                    # battery, so the inverter is treated as unavailable rather than assumed healthy
                    soc, v = None, 0.0
                else:
                    soc = 0.5
                # the inverter's own low-battery cut-off, with its reconnect hysteresis
                if soc is None:
                    pass
                elif dc is not None and soc <= 0.0:
                    self._inv_off[sid] = True
                elif soc >= float(b.get("reconnect_soc", 0.1)):
                    self._inv_off[sid] = False
                if v >= DEAD_V and self._inv_off.get(sid):
                    v = 0.0
            out[sid] = Source(id=sid, kind=s["kind"], v=v, cap_w=self.emu.cap(sid, t), soc=soc, pv_w=pv_now(s, t))
        return out

    def _apply(self, assign, on):
        # on the bench a closed circuit relay IS the appliance running: close only what is asked for
        for o in self.outs:
            for c in o.circuits:
                if c.demand_w <= 0:
                    on[o.id][c.name] = False
        # an essential circuit has no relay of its own: shedding it means opening the whole group
        for o in self.outs:
            if o.essential > 0 and not on[o.id].get("essential", True):
                assign[o.id] = None
        steps = transfer_sequence({o.id: o.current for o in self.outs},
                                  type("P", (), {"assign": assign, "on": on})(), self.on_now)
        for st in steps:
            kind, oid = st[0], st[1]
            if kind == "circuit_off":
                ch = f"{oid}.{st[2]}"
                if ch in self.relays.state:
                    self.relays.off(ch)
                self.on_now[oid][st[2]] = False
            elif kind == "transfer":
                src = assign[oid]
                self.sel[oid].request(src)
                self.m["transfers"] += 1
            elif kind == "circuit_on":
                ch = f"{oid}.{st[2]}"
                if ch in self.relays.state:
                    self.relays.on(ch)
                    self.clock.sleep_wall(0.2)          # stagger closes (inrush)
                self.on_now[oid][st[2]] = True
        for sel in self.sel.values():           # a transfer held by the contactor dwell: finish it now
            if sel.pending:
                self.clock.sleep_wall(sel.dwell)
                sel.apply()
        for o in self.outs:
            o.current = self.sel[o.id].current

    def _read_all(self) -> dict:
        return {n: self.meters.read(n) for n in self.cfg["devices"]}

    # -- main loop --------------------------------------------------------------------------
    def run(self, minutes: float = 1440.0) -> dict:
        dt = float(self.cfg.get("plan_every_min", 10))
        rows = []
        t = 0.0
        try:
            v_src = {s: 230.0 for s in self.cfg["sources"]}
            while t < minutes:
                self._demand(t, dt)
                if self.plant is not None:
                    self.plant.t = t
                    self.plant.update(v_src, 0.0)
                rd = self._read_all()
                src = self._sources(t, rd)
                # fast path: open anything fed from a dead or over-voltage source
                ov_protect = self.policy == "saanjh"          # the existing logic has no over-voltage rule
                for o in self.outs:
                    if o.current and (src[o.current].v < DEAD_V or (ov_protect and src[o.current].v > OV_TRIP_V)):
                        self.sel[o.id].request(None)
                        o.current = None
                        o.minutes_since_switch = 1e9
                prev = {o.id: o.current for o in self.outs}
                assign, on = self.ctrl.decide(t, src, self.outs, dt)
                assign = {k: (v if (v is None or src[v].v >= DEAD_V) else None) for k, v in assign.items()}
                self._apply(assign, on)
                for o in self.outs:
                    o.minutes_since_switch = 0.0 if o.current != prev[o.id] else o.minutes_since_switch + dt
                v_src = {s: x.v for s, x in src.items()}
                if self.plant is not None:
                    self.plant.update(v_src, dt / 60.0)
                rd = self._read_all()
                # emulated load-limit trips (same for every policy)
                for sid, s in self.cfg["sources"].items():
                    p = sum((rd[self.cfg["outputs"][o.id]["meter"]] or {}).get("p", 0.0)
                            for o in self.outs if o.current == sid)
                    if self.emu.check_trip(sid, t, p):
                        for o in self.outs:
                            if o.current == sid:
                                self.sel[o.id].request(None)
                                o.current = None
                        if self.plant is not None:
                            self.plant.update({**v_src, sid: 0.0}, 0.0)
                        rd = self._read_all()
                self._account(t, dt, rd, src, rows)
                if self.live:
                    time.sleep(dt * 60.0 / float(self.cfg.get("speed", 60)))
                self.clock.advance(dt)
                t += dt
        finally:
            self.relays.all_off()
        with open(self.log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        s = self.summary()
        json.dump(s, open(self.log_path.replace(".csv", ".json"), "w"), indent=1)
        return s

    def _account(self, t, dt, rd, src, rows):
        dt_h = dt / 60.0
        row = {"t": hm_str(t)}
        for sid, s in src.items():
            row[f"V_{sid}"] = round(s.v, 1)
        for o in self.outs:
            r = rd.get(self.cfg["outputs"][o.id]["meter"]) or {}
            p = float(r.get("p", 0.0))
            req = o.demand
            fed = o.current is not None
            v = src[o.current].v if fed else 0.0
            ess = sum(c.demand_w for c in o.circuits if c.kind == "essential")
            self.m["req_wh"] += req * dt_h
            self.m["srv_wh"] += p * dt_h
            self.m["curtailed_wh"] += max(0.0, req - p) * dt_h
            if fed and BAND6[0] <= v <= BAND6[1]:
                self.m["in_band_wh"] += p * dt_h
            if fed and v > OV_TRIP_V:
                self.m["over270_min"] += dt
            if ess > 0 and (not fed or p + 1e-6 < ess):
                self.m["ess_unmet_min"] += dt
                if o.cls == "critical":
                    self.m["crit_unmet_min"] += dt
            # deferrable quota
            for c in o.circuits:
                if c.kind == "deferrable" and self.on_now[o.id].get(c.name) and fed:
                    self.pump_left[o.id][c.name] = max(0.0, self.pump_left[o.id][c.name] - c.demand_w * dt_h)
            row[f"src_{o.id}"] = o.current or "-"
            row[f"P_{o.id}"] = round(p, 1)
            row[f"req_{o.id}"] = round(req, 1)
        rows.append(row)

    def summary(self) -> dict:
        m = self.m
        return dict(policy=self.policy,
                    energy_served_pct=round(100 * m["srv_wh"] / max(m["req_wh"], 1e-9), 2),
                    energy_in_band6_pct=round(100 * m["in_band_wh"] / max(m["srv_wh"], 1e-9), 2),
                    essential_unmet_min=m["ess_unmet_min"], critical_unmet_min=m["crit_unmet_min"],
                    over270_min=m["over270_min"], transfers=m["transfers"], trips=dict(self.emu.trips),
                    trips_total=sum(self.emu.trips.values()),
                    parallel_events=(self.plant.parallel_events if self.plant else None),
                    relay_ops=len(self.relays.history))


def parse_stress(items: List[str]) -> List[tuple]:
    out = []
    for it in items or []:
        sid, rng = it.split(":", 1)
        a, b = rng.split("-")
        out.append((sid, hm(a), hm(b)))
    return out


def parse_limits(items: List[str]) -> List[tuple]:
    out = []
    for it in items or []:
        rng, f = it.rsplit(":", 1)
        a, b = rng.split("-")
        out.append((hm(a), hm(b), float(f)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "panel_crossbar.yaml"))
    ap.add_argument("--policy", choices=list(CONTROLLERS), default="saanjh")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--mock", action="store_true", help="simulated panel (default)")
    g.add_argument("--hw", action="store_true", help="real RS-485 bus on the Pi")
    ap.add_argument("--armed", action="store_true", help="with --hw: actually switch relays (supervisor present)")
    ap.add_argument("--no-replay", action="store_true", help="use measured voltages, not the recording")
    ap.add_argument("--start", default=None, help="replay start, e.g. '2025-08-08 00:00'")
    ap.add_argument("--minutes", type=float, default=1440)
    ap.add_argument("--stress", nargs="*", help="injected outages, e.g. AC2:18:50-19:40")
    ap.add_argument("--limit", nargs="*", help="emulated DISCOM load limit on the phase sources, e.g. 18:30-21:30:0.6")
    ap.add_argument("--live", action="store_true", help="run in compressed real time (speed from config)")
    ap.add_argument("--out", default="runs/panel")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    replay = None
    rp = cfg.get("replay") or {}
    if not a.no_replay and rp.get("file"):
        f = rp["file"] if os.path.isabs(rp["file"]) else os.path.join(ROOT, rp["file"])
        replay = pd.read_csv(f, index_col=0, parse_dates=True).ffill()
    start = a.start or rp.get("start", "2025-08-08 00:00")
    if a.hw and a.armed:
        print("ARMED: contactors will switch. Supervisor present, e-stop tested, wiring traced?", file=sys.stderr)
        if input("Type ARMED to continue: ").strip() != "ARMED":
            sys.exit("stopped")
    r = PanelRunner(cfg, a.policy, mock=not a.hw, armed=a.armed, replay=replay, start=start,
                    stress=parse_stress(a.stress), log_dir=a.out, live=a.live,
                    limits=parse_limits(a.limit)).run(a.minutes)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
