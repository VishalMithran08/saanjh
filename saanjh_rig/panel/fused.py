"""Saanjh v3.2, fused: one controller for the existing crossbar panel.

  python -m saanjh_rig.panel.fused --mock --live --web 8080       # simulated panel in real time + console
  python -m saanjh_rig.panel.fused --mock --live --web 8080 --mqtt --mysql --datajson
                                                                  # ...and feed the panel's original dashboards too
  python -m saanjh_rig.panel.fused --hw --web 8080                 # real meters, relays NOT driven
  python -m saanjh_rig.panel.fused --hw --armed --web 8080         # real switching (supervisor present)
  python -m saanjh_rig.panel.fused --ab                            # A/B day: transfer-only vs Saanjh, same events

Two policies run on the same hardware layer and can be switched live from the console:
  transfer    the panel's original transfer switch, as it now runs on the Pi (pzem_read_safe.py): per-source fail/restore
          thresholds with debounce; a faulted output stays on a good backup, a new backup is the healthy
          source with the lowest loading that stays within its rating, else the output is left open; it
          returns home when its own source is back. No load control. `--transfer-variant original` gives
          pzem_read_fixed.py as found (lowest current, recomputed every poll; it ping-pongs).
  saanjh  Saanjh v3.2 (dispatch/core.py): source health with hysteresis, the output->source map scored
          on voltage, capacity, battery and switching, water-filling caps with essential floors,
          shed-then-transfer, over-voltage protection, battery reserve kept for essentials.

Hardware layer (both policies): MeterBus + RelayBank (modbus_relay, every write read back) + one
SourceSelector per output (break-before-make, dead time, dwell). A source that reads dead is opened at
once on every poll. All relays go OFF on exit.

Publishing keeps the panel's original dashboards alive: MQTT `power/data` in the panel's original format, the panel's original MySQL tables
(pzem3_data, pzem4_data, dc_meter_data, relay_events) and data.json, plus Saanjh's own MQTT topic and
tables (saanjh_sources, saanjh_outputs, saanjh_events; create them with sql/saanjh_tables.sql).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..clock import SimClock, WallClock
from ..config import hm, hm_str
from ..dispatch.core import BAND6, DEAD_V, OV_TRIP_V, SourceHealth, transfer_sequence
from ..dispatch.panel import ROOT, GridEmulator, PanelRunner, SaanjhController, load_cfg

HERE = os.path.dirname(os.path.abspath(__file__))
INV_EFF = 0.85


# --------------------------------------------------------------------------------------------
# the panel's original transfer rules (the baseline)
# --------------------------------------------------------------------------------------------
class TransferController:
    """The panel's original automatic transfer switch, re-implemented on the shared hardware layer for A/B tests.

    It sees what the panel's original code sees: inverter sources by their battery voltage, DC current and DC watts
    (MFM meters 1 and 2), AC sources by their PZEM voltage, current and watts (meters 3 and 4)."""
    name = "transfer"
    DEBOUNCE_FAIL, DEBOUNCE_RESTORE = 2, 3
    MAX_LOADING = 1.0

    def __init__(self, cfg, variant: str = "safe"):
        if variant not in ("safe", "original"):
            raise ValueError("transfer variant must be 'safe' or 'original'")
        self.cfg = cfg
        self.variant = variant
        self.sids = list(cfg["sources"])
        self.healthy = {s: False for s in self.sids}
        self.was_online = {s: False for s in self.sids}
        self.faulted = {s: False for s in self.sids}
        self.fail_n = {s: 0 for s in self.sids}
        self.rest_n = {s: 0 for s in self.sids}
        self.last_good_p = {s: 0.0 for s in self.sids}
        self.last_fed: Dict[str, Optional[str]] = {}
        self.vip: Dict[str, tuple] = {}
        self.rd: dict = {}
        # back-off after an overload (pzem_read_safe.py: 60 s, here in grid minutes at the panel's speed)
        self.retry_min = float(cfg.get("transfer_retry_s", 60.0)) * float(cfg.get("speed", 60)) / 60.0
        self.avoid_until: Dict[tuple, float] = {}
        self.open_until: Dict[str, float] = {}
        self.moved_base: Dict[str, tuple] = {}
        self.pending_base: Dict[str, tuple] = {}
        self.learned: Dict[str, float] = {}

    def rating(self, sid) -> float:
        s = self.cfg["sources"][sid]
        return float(s.get("transfer_rating_w", 170.0 if s["kind"] == "inverter" else 1200.0))

    def _view(self, sid, sources):
        s = self.cfg["sources"][sid]
        if s["kind"] == "inverter":
            r = self.rd.get(s.get("dc_meter")) or {}
            alive = sources[sid].v >= DEAD_V
            v = float(r.get("v", 0.0)) if alive else 0.0
            return v, abs(float(r.get("i", 0.0))), abs(float(r.get("p", 0.0)))
        r = self.rd.get(s.get("meter")) or {}
        return sources[sid].v, float(r.get("i", 0.0)), float(r.get("p", 0.0))

    def update(self, sources):
        """The panel's original hysteresis and debounce; called every poll (also while Saanjh is in control, so the
        console can show what the original panel software would see)."""
        self.vip = {s: self._view(s, sources) for s in self.sids}
        for s in self.sids:
            c = self.cfg["sources"][s]
            v = self.vip[s][0]
            restore = c.get("transfer_restore_v", 210.0)
            if v >= restore:
                self.rest_n[s] += 1
                self.fail_n[s] = 0
                if self.rest_n[s] >= self.DEBOUNCE_RESTORE:
                    self.healthy[s], self.was_online[s], self.faulted[s] = True, True, False
            elif v < c.get("transfer_fail_v", 180.0):
                self.fail_n[s] += 1
                self.rest_n[s] = 0
                if self.fail_n[s] >= self.DEBOUNCE_FAIL:
                    self.healthy[s] = False
                    if self.was_online[s]:
                        self.faulted[s] = True
            else:
                self.fail_n[s] = self.rest_n[s] = 0
            if self.healthy[s] and v >= restore:
                self.last_good_p[s] = self.vip[s][2]      # only from good readings, never mid-failure

    def state(self, sid) -> str:
        return "healthy" if self.healthy[sid] else ("faulted" if self.faulted[sid] else "standby")

    def _convert(self, p, frm, to):
        f_dc = self.cfg["sources"][frm]["kind"] == "inverter"
        t_dc = self.cfg["sources"][to]["kind"] == "inverter"
        if f_dc and not t_dc:
            return p * INV_EFF
        if t_dc and not f_dc:
            return p / INV_EFF
        return p

    def _loading(self, sid, extra=0.0):
        return (self.vip[sid][2] + extra) / self.rating(sid)

    def _forget(self, oid):
        self.open_until.pop(oid, None)
        self.moved_base.pop(oid, None)
        self.learned.pop(oid, None)
        for k in [k for k in self.avoid_until if k[0] == oid]:
            del self.avoid_until[k]

    def decide(self, t, sources, outs, dt):
        assign: Dict[str, Optional[str]] = {}
        extra = {s: 0.0 for s in self.sids}
        for o in outs:                                     # a move chosen last poll that did happen
            pb = self.pending_base.get(o.id)
            if pb and o.current == pb[0] and self.moved_base.get(o.id, (None,))[0] != pb[0]:
                self.moved_base[o.id] = pb
        pending = {}
        for o in outs:
            home = self.cfg["outputs"][o.id]["default"]
            if self.healthy[home]:
                assign[o.id] = home
                self._forget(o.id)
            elif self.faulted[home]:
                ok = [s for s in self.sids if self.healthy[s] and s in o.allowed and s != home]
                if self.variant == "original":
                    if not ok:
                        assign[o.id] = home
                    elif all(self.vip[s][1] < 0.1 for s in ok):
                        assign[o.id] = max(ok, key=lambda s: self.vip[s][0])
                    else:
                        assign[o.id] = min(ok, key=lambda s: self.vip[s][1])
                    continue
                cur = o.current
                on_backup = cur is not None and cur != home and self.healthy.get(cur, False)
                if on_backup and self.moved_base.get(o.id, (None,))[0] == cur:
                    seen = max(0.0, self.vip[cur][2] - self.moved_base[o.id][1])
                    self.learned[o.id] = self._convert(seen, cur, home)
                n = max(1, sum(1 for x in outs if self.last_fed.get(x.id) == home))
                est_own = max(self.last_good_p[home] / n, self.learned.get(o.id, 0.0))
                if on_backup and self._loading(cur, extra[cur]) <= self.MAX_LOADING:
                    assign[o.id] = cur                     # already on a good backup: stay (no ping-pong)
                    continue
                if not on_backup and t < self.open_until.get(o.id, -1e9):
                    assign[o.id] = None                    # left open: wait before trying again
                    continue
                if on_backup:                              # it overloads this backup: move it off, stay away
                    self.avoid_until[(o.id, cur)] = t + self.retry_min
                    extra[cur] -= self._convert(est_own, home, cur)
                cands = {}
                for b in ok:
                    if t < self.avoid_until.get((o.id, b), -1e9):
                        continue
                    add = self._convert(est_own, home, b)
                    ld = self._loading(b, extra[b] + add)
                    if ld <= self.MAX_LOADING:
                        cands[b] = (ld, add)
                if cands:
                    best = min(cands, key=lambda b: cands[b][0])
                    pending[o.id] = (best, self.vip[best][2] + extra[best])
                    extra[best] += cands[best][1]
                    assign[o.id] = best
                else:
                    assign[o.id] = None                    # nothing can carry it: leave the output open
                    self.open_until[o.id] = t + self.retry_min
            else:
                assign[o.id] = home                        # standby: keep the native mapping
        self.pending_base = pending
        for o in outs:
            if o.current is not None:
                self.last_fed[o.id] = o.current
        return assign, {o.id: {c.name: True for c in o.circuits} for o in outs}


# --------------------------------------------------------------------------------------------
class LiveEmulator(GridEmulator):
    """GridEmulator plus operator actions: force a source dead, apply a DISCOM-style load limit."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.forced_dead = set()
        self.limit_factor = 1.0

    def voltage(self, sid, t, measured):
        if sid in self.forced_dead:
            return 0.0
        return super().voltage(sid, t, measured)

    def cap(self, sid, t):
        c = super().cap(sid, t)
        if self.cfg["sources"][sid]["kind"] != "inverter":
            c *= self.limit_factor
        return c


class Publisher:
    """MQTT / MySQL / data.json. Every part is optional and never stops the control loop."""

    def __init__(self, cfg, mqtt_on=False, mysql_on=False, datajson=None):
        pc = cfg.get("publish", {})
        self.mq = None
        self.db = None
        self.datajson = datajson
        self.mcfg = pc.get("mqtt", {})
        self.sqlcfg = pc.get("mysql", {})
        self.sql_errors = 0
        self.sql_every_s = float(self.sqlcfg.get("saanjh_every_s", 5.0))   # Saanjh rows; the panel's original tables stay at 1 s
        self._last_sql = 0.0
        if mqtt_on:
            try:
                import paho.mqtt.client as mqtt
                try:
                    self.mq = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
                except AttributeError:
                    self.mq = mqtt.Client()
                self.mq.connect(self.mcfg.get("broker", "broker.emqx.io"), int(self.mcfg.get("port", 1883)), 60)
                self.mq.loop_start()
                print("MQTT connected")
            except Exception as e:
                print("MQTT off:", e)
                self.mq = None
        if mysql_on:
            self._db_connect()

    def _db_connect(self):
        try:
            import mysql.connector
            pw = os.environ.get(self.sqlcfg.get("password_env", "SAANJH_DB_PASSWORD"), self.sqlcfg.get("password", ""))
            self.db = mysql.connector.connect(host=self.sqlcfg.get("host", "localhost"), user=self.sqlcfg.get("user"),
                                              password=str(pw), database=self.sqlcfg.get("database"))
            print("MySQL connected")
        except Exception as e:
            print("MySQL off:", e)
            self.db = None

    def _sql(self, q, args=()):
        if self.db is None:
            return
        try:
            if not self.db.is_connected():
                self._db_connect()
            cur = self.db.cursor()
            cur.execute(q, args)
            self.db.commit()
        except Exception as e:
            self.sql_errors += 1
            if self.sql_errors in (1, 10, 100):
                print(f"MySQL write failed ({self.sql_errors}x so far): {e}"
                      " -- did you run sql/saanjh_tables.sql?", file=sys.stderr)

    def publish(self, snap: dict, legacy_payload: dict, legacy_tables: dict):
        if self.mq is not None:
            try:
                self.mq.publish(self.mcfg.get("legacy_topic", "power/data"), json.dumps(legacy_payload))
                slim = {k: snap[k] for k in ("mode", "policy", "grid_time", "limit_factor", "sources", "outputs")}
                self.mq.publish(self.mcfg.get("saanjh_topic", "saanjh/state"), json.dumps(slim))
            except Exception:
                pass
        if self.db is not None:
            for table, row in legacy_tables.items():
                self._sql(f"INSERT INTO {table} (timestamp, voltage, current, power, relay_state) "
                          f"VALUES (NOW(), %s, %s, %s, %s)", row)
        if self.db is not None and time.monotonic() - self._last_sql >= self.sql_every_s:
            self._last_sql = time.monotonic()
            for s in snap["sources"]:
                self._sql("INSERT INTO saanjh_sources (ts, policy, source, voltage, power_w, cap_w, health, soc) "
                          "VALUES (NOW(), %s, %s, %s, %s, %s, %s, %s)",
                          (snap["policy"], s["id"], s["v"], s["p"], s["cap"], s["health"], s["soc"]))
            for o in snap["outputs"]:
                self._sql("INSERT INTO saanjh_outputs (ts, policy, output, source, demand_w, served_w, cap_w, voltage, "
                          "essential_ok, circuits_on) VALUES (NOW(), %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                          (snap["policy"], o["id"], o["source"] or "-", o["demand"], o["served"], o["cap"], o["v"],
                           int(o["essential_ok"]), ",".join(c["name"] for c in o["circuits"] if c["on"])))
        if self.datajson:
            try:
                d = {
                    "dc1": {"voltage": legacy_payload["dc1_voltage"], "current": legacy_payload["dc1_current"], "power": legacy_payload["dc1_power"]},
                    "dc2": {"voltage": legacy_payload["dc2_voltage"], "current": legacy_payload["dc2_current"], "power": legacy_payload["dc2_power"]},
                    "pzem3": {"voltage": legacy_payload["ac1_voltage"], "current": legacy_payload["ac1_current"], "power": legacy_payload["ac1_power"]},
                    "pzem4": {"voltage": legacy_payload["ac2_voltage"], "current": legacy_payload["ac2_current"], "power": legacy_payload["ac2_power"]},
                    "saanjh": snap,
                }
                tmp = self.datajson + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(d, f)
                os.replace(tmp, self.datajson)
            except Exception:
                pass

    def event(self, policy, kind, detail):
        self._sql("INSERT INTO saanjh_events (ts, policy, kind, detail) VALUES (NOW(), %s, %s, %s)",
                  (policy, kind, detail[:250]))

    def relay_event(self, slave, relay, reason):
        """The panel's original relay_events table, so its Grafana relay panel keeps working."""
        self._sql("INSERT INTO relay_events (timestamp, module_slave, relay_number, reason) VALUES (NOW(), %s, %s, %s)",
                  (int(slave), int(relay), reason[:250]))


# --------------------------------------------------------------------------------------------
def scenario_actions(cfg, relative_to: Optional[float] = None) -> Dict[float, list]:
    """The config's `scenario:` as {grid minute: [action, ...]}. With relative_to, the first event
    fires one minute after that time and the spacing is kept (for the console's button)."""
    items = []
    for e in cfg.get("scenario") or []:
        at = float(hm(e["at"]))
        if e["do"] == "limit":
            a = ("limit", float(e["value"]))
        else:
            a = (e["do"], str(e["source"]))
        items.append((at, a))
    if not items:
        return {}
    out: Dict[float, list] = {}
    if relative_to is None:
        for at, a in items:
            out.setdefault(at, []).append(a)
        return out
    t0 = items[0][0]
    for at, a in items:
        out.setdefault(float(np.floor(relative_to)) + 1.0 + (at - t0) % 1440, []).append(a)
    return out


class FusedRunner(PanelRunner):
    def __init__(self, cfg, policy="saanjh", mock=True, armed=False, replay=None, start="2025-08-08 00:00",
                 live=False, publisher: Optional[Publisher] = None, emulate_limits=None, poll_s=1.0,
                 transfer_variant="safe", log_dir="runs/fused"):
        start_ts = pd.Timestamp(start)
        self.t0 = float(start_ts.hour * 60 + start_ts.minute)
        midnight = start_ts.normalize()
        clock = WallClock(self.t0, float(cfg.get("speed", 60))) if live else SimClock(self.t0)
        super().__init__(cfg, "saanjh", mock=mock, armed=armed, replay=replay, start=str(midnight),
                         log_dir=log_dir, live=live, clock=clock)
        self.emu = LiveEmulator(cfg, replay, midnight, [], limits=[])
        self.emulate_limits = mock if emulate_limits is None else emulate_limits
        self.ctrls = {"transfer": TransferController(cfg, transfer_variant), "saanjh": SaanjhController(cfg)}
        if policy not in self.ctrls:
            raise ValueError(f"policy must be one of {list(self.ctrls)}")
        self.policy = policy
        self.pub = publisher
        self.poll_s = float(poll_s)
        self.speed = float(cfg.get("speed", 60))
        self.start_ts = midnight
        self.actions: "queue.Queue[tuple]" = queue.Queue()
        self.scheduled: Dict[float, list] = {}
        self.events = deque(maxlen=80)
        self.snap: dict = {}
        self.caps: Dict[str, float] = {o.id: 0.0 for o in self.outs}
        self.notes: List[str] = []
        self.mx = {p: self._new_metrics() for p in self.ctrls}
        self.fault_until: Dict[str, float] = {}
        self.last_fed: Dict[str, Optional[str]] = {o.id: None for o in self.outs}
        self.stop = False
        self.mode = "SIMULATED" if mock else ("ARMED" if armed else "LISTEN-ONLY")
        self.rd: dict = {}
        self._last_plan_t = -1e9
        self._last_sig = None
        self.ab: dict = {"status": "idle"}

    @staticmethod
    def _new_metrics():
        return dict(minutes=0.0, req_wh=0.0, srv_wh=0.0, in_band_wh=0.0, ess_unmet_min=0.0, crit_unmet_min=0.0,
                    over270_min=0.0, transfers=0, trips=0, sheds=0, curtailed_wh=0.0)

    def log(self, kind, text):
        t = hm_str(self.clock.now() % 1440)
        self.events.appendleft({"t": t, "policy": self.policy, "kind": kind, "text": text})
        if self.pub:
            self.pub.event(self.policy, kind, text)

    def _read_all(self) -> dict:
        """The panel's original rule: a meter that does not answer reads 0. (MeterBus would otherwise repeat the last
        value, and a PZEM on a dead AC source stops answering, so a dead source would look alive.)"""
        out = {}
        for n in self.cfg["devices"]:
            r = self.meters.read(n)
            if r is None or r.get("stale"):
                r = dict(v=0.0, i=0.0, p=0.0, f=0.0, pf=0.0, stale=True)
            out[n] = r
        return out

    # ---- power per output: own meter, else split its source's meter by what is switched on there
    def _src_power(self, sid):
        s = self.cfg["sources"][sid]
        if s["kind"] == "inverter":
            r = self.rd.get(s.get("dc_meter")) or {}
            return abs(float(r.get("p", 0.0))) * INV_EFF
        r = self.rd.get(s.get("meter")) or {}
        return float(r.get("p", 0.0))

    def output_power(self) -> Dict[str, float]:
        out = {}
        for o in self.outs:
            m = self.cfg["outputs"][o.id].get("meter")
            if m and self.rd.get(m) is not None:
                out[o.id] = float(self.rd[m].get("p", 0.0))
        by_src: Dict[str, list] = {}
        for o in self.outs:
            if o.id not in out:
                by_src.setdefault(o.current, []).append(o)
        for sid, group in by_src.items():
            if sid is None:
                for o in group:
                    out[o.id] = 0.0
                continue
            ptot = self._src_power(sid)
            w = [sum(c.demand_w for c in o.circuits if self.on_now[o.id].get(c.name) or c.name == "essential") for o in group]
            tot = sum(w)
            for o, wi in zip(group, w):
                out[o.id] = ptot * (wi / tot if tot > 0 else 1.0 / len(group))
        return out

    # ---- actions from the console (or a scenario)
    def _do(self, a):
        if a[0] == "policy" and a[1] in self.ctrls and a[1] != self.policy:
            self.policy = a[1]
            self._last_sig = None
            self.log("policy", f"policy -> {a[1]}")
        elif a[0] == "fail" and a[1] in self.cfg["sources"]:
            self.emu.forced_dead.add(a[1])
            self.log("test", f"{a[1]} failed (emulated)")
        elif a[0] == "restore" and a[1] in self.cfg["sources"]:
            self.emu.forced_dead.discard(a[1])
            self.log("test", f"{a[1]} restored (emulated)")
        elif a[0] == "limit":
            f = float(min(max(float(a[1]), 0.1), 1.0))
            self.emu.limit_factor = f
            self.log("test", f"grid load limit {100 * f:.0f} %")
        elif a[0] == "reset":
            self.mx = {p: self._new_metrics() for p in self.ctrls}
            self.log("test", "metrics reset")
        elif a[0] == "scenario":
            self.scheduled = scenario_actions(self.cfg, relative_to=self.clock.now())
            if self.scheduled:
                first, last = min(self.scheduled), max(self.scheduled)
                self.log("test", f"evening test scheduled {hm_str(first % 1440)}-{hm_str(last % 1440)}")
        elif a[0] == "cancel":
            self.scheduled = {}
            self.emu.forced_dead.clear()
            self.emu.limit_factor = 1.0
            self.log("test", "tests cancelled: every source restored, limit 100 %")

    def _handle_actions(self, t):
        for at in sorted(k for k in self.scheduled if k <= t):
            for a in self.scheduled.pop(at):
                self._do(a)
        while not self.actions.empty():
            self._do(self.actions.get_nowait())

    # ---- apply a decision without blocking the loop
    def _apply_live(self, assign, on, t):
        for o in self.outs:
            for c in o.circuits:
                if c.demand_w <= 0:
                    on[o.id][c.name] = False
            if o.essential > 0 and not on[o.id].get("essential", True):
                assign[o.id] = None
            if self.fault_until.get(o.id, -1) > t:
                assign[o.id] = None                       # locked out after a hardware fault
        steps = transfer_sequence({o.id: o.current for o in self.outs},
                                  type("P", (), {"assign": assign, "on": on})(), self.on_now)
        m = self.mx[self.policy]
        dem = {o.id: {c.name: c.demand_w for c in o.circuits} for o in self.outs}
        for st in steps:
            kind, oid = st[0], st[1]
            try:
                if kind == "circuit_off":
                    ch = f"{oid}.{st[2]}"
                    if ch in self.relays.state:
                        self.relays.off(ch)
                    if self.on_now[oid].get(st[2]) and dem[oid].get(st[2], 0) > 0:
                        m["sheds"] += 1                   # an appliance that wants power was switched off
                    self.on_now[oid][st[2]] = False
                elif kind == "transfer":
                    src = assign[oid]
                    prev = self.sel[oid].current
                    self.sel[oid].request(src)
                    if self.sel[oid].current != prev:
                        self.log("transfer", f"{oid}: {prev or 'open'} -> {self.sel[oid].current or 'open'}")
                        self._relay_event(oid, f"{self.policy}: {prev or 'open'} -> {self.sel[oid].current or 'open'}")
                elif kind == "circuit_on":
                    ch = f"{oid}.{st[2]}"
                    if ch in self.relays.state:
                        self.relays.on(ch)
                    self.on_now[oid][st[2]] = True
            except Exception as e:                        # unconfirmed write, interlock refusal...
                self.log("FAULT", f"{oid} {kind}: {e}; output opened, locked 30 min")
                self.fault_until[oid] = t + 30.0
                try:
                    self.sel[oid].request(None)
                except Exception:
                    pass
        for o in self.outs:
            o.current = self.sel[o.id].current

    def _relay_event(self, oid, reason):
        if self.pub:
            slave = self.cfg["relay_modules"][oid]["slave"]
            cur = self.sel[oid].current
            relay = self.cfg["outputs"][oid]["contactors"].get(cur, 0) if cur else 0
            self.pub.relay_event(slave, relay, reason)

    def _signature(self, src):
        """Anything that should make Saanjh replan at once instead of waiting for the 10-minute plan."""
        d = self.ctrls["saanjh"].d
        dem = tuple(round(c.demand_w, 1) for o in self.outs for c in o.circuits)
        srcs = tuple((s, round(x.cap_w, 1), d.state.get(s), SourceHealth.raw(x.v),
                      x.soc is not None and x.soc < d.reserve, x.soc is not None and x.soc <= d.min_soc)
                     for s, x in src.items())
        return dem, srcs, tuple(sorted(self.emu.forced_dead))

    # ---- one poll
    def step(self, t, dt):
        self._handle_actions(t)
        self._demand(t, dt)
        if self.plant is not None:
            self.plant.t = t
            self.plant.update({s: self.emu.voltage(s, t, 230.0) for s in self.cfg["sources"]}, 0.0)
        self.rd = self._read_all()
        src = self._sources(t, self.rd)
        sd = self.ctrls["saanjh"].d
        sd.update_health(src, dt)                         # both views are kept up to date every poll,
        transfer = self.ctrls["transfer"]                         # whichever policy is in control
        transfer.rd = self.rd
        transfer.update(src)
        # fast path, every poll: nothing stays on a dead source (Saanjh also drops > 270 V)
        for o in self.outs:
            if o.current and (src[o.current].v < DEAD_V or (self.policy == "saanjh" and src[o.current].v > OV_TRIP_V)):
                self.log("protect", f"{o.id}: {o.current} at {src[o.current].v:.0f} V, opened")
                try:
                    self.sel[o.id].request(None)
                except Exception as e:
                    self.log("FAULT", f"{o.id} open: {e}")
                o.current = None
                o.minutes_since_switch = 1e9
        prev = {o.id: o.current for o in self.outs}
        sig = self._signature(src)
        replan = (self.policy == "transfer" or sig != self._last_sig
                  or t - self._last_plan_t >= float(self.cfg.get("plan_every_min", 10))
                  or any(o.current is None for o in self.outs))
        if replan:
            if self.policy == "saanjh":
                plan = sd.plan(src, self.outs, dt, update_health=False)
                assign, on, self.caps, self.notes = plan.assign, plan.on, dict(plan.caps), list(plan.notes)
            else:
                assign, on = transfer.decide(t, src, self.outs, dt)
                self.caps, self.notes = {}, []
            assign = {k: (v if (v is None or src[v].v >= DEAD_V) else None) for k, v in assign.items()}
            self._apply_live(assign, on, t)
            self._last_plan_t, self._last_sig = t, sig
        else:
            for s in self.sel.values():
                if s.pending:
                    s.apply()
            for o in self.outs:
                o.current = self.sel[o.id].current
        for o in self.outs:
            o.minutes_since_switch = 0.0 if o.current != prev[o.id] else o.minutes_since_switch + dt
        if self.plant is not None:
            self.plant.update({s: x.v for s, x in src.items()}, dt / 60.0)
        self.rd = self._read_all()
        # emulated load-limit / overload trips (same rule for both policies)
        if self.emulate_limits:
            for sid in self.cfg["sources"]:
                if any(o.current == sid for o in self.outs) and self.emu.check_trip(sid, t, self._src_power(sid)):
                    self.mx[self.policy]["trips"] += 1
                    self.log("TRIP", f"{sid} tripped at {self._src_power(sid):.0f} W (limit {self.emu.cap(sid, t):.0f} W)")
                    for o in self.outs:
                        if o.current == sid:
                            self.sel[o.id].request(None)
                            o.current = None
                    if self.plant is not None:
                        self.plant.update({**{s: x.v for s, x in src.items()}, sid: 0.0}, 0.0)
                    self.rd = self._read_all()
        for o in self.outs:                               # a transfer = an output fed from a new source
            if o.current is not None:
                if self.last_fed[o.id] is not None and o.current != self.last_fed[o.id]:
                    self.mx[self.policy]["transfers"] += 1
                self.last_fed[o.id] = o.current
        self._account_live(t, dt, src)
        self.snap = self._snapshot(t, src)

    def _account_live(self, t, dt, src):
        m = self.mx[self.policy]
        dt_h = dt / 60.0
        m["minutes"] += dt
        pw = self.output_power()
        for o in self.outs:
            p = pw.get(o.id, 0.0)
            fed = o.current is not None
            v = src[o.current].v if fed else 0.0
            m["req_wh"] += o.demand * dt_h
            m["srv_wh"] += p * dt_h
            if fed and BAND6[0] <= v <= BAND6[1]:
                m["in_band_wh"] += p * dt_h
            if fed and v > OV_TRIP_V:
                m["over270_min"] += dt
            if fed:                                            # wanted, but switched off by the plan
                m["curtailed_wh"] += dt_h * sum(c.demand_w for c in o.circuits if c.kind != "essential"
                                                and c.demand_w > 0 and not self.on_now[o.id].get(c.name))
            if o.essential > 0 and (not fed or v < DEAD_V):     # essentials are wired straight on the output
                m["ess_unmet_min"] += dt
                if o.cls == "critical":
                    m["crit_unmet_min"] += dt
            for c in o.circuits:
                if c.kind == "deferrable" and self.on_now[o.id].get(c.name) and fed:
                    self.pump_left[o.id][c.name] = max(0.0, self.pump_left[o.id][c.name] - c.demand_w * dt_h)

    def metrics(self) -> dict:
        out = {}
        for p, m in self.mx.items():
            out[p] = dict(minutes=round(m["minutes"], 1),
                          energy_served_pct=round(100 * m["srv_wh"] / m["req_wh"], 1) if m["req_wh"] else None,
                          in_band6_pct=round(100 * m["in_band_wh"] / m["srv_wh"], 1) if m["srv_wh"] else None,
                          essential_unmet_min=round(m["ess_unmet_min"], 1), critical_unmet_min=round(m["crit_unmet_min"], 1),
                          over270_min=round(m["over270_min"], 1), trips=m["trips"], transfers=m["transfers"], sheds=m["sheds"],
                          curtailed_wh=round(m["curtailed_wh"], 1), served_wh=round(m["srv_wh"], 1),
                          requested_wh=round(m["req_wh"], 1))
        return out

    def _snapshot(self, t, src):
        pw = self.output_power()
        sd = self.ctrls["saanjh"].d
        transfer = self.ctrls["transfer"]
        sources = []
        for sid, s in src.items():
            c = self.cfg["sources"][sid]
            r = self.rd.get(c.get("meter") if c["kind"] != "inverter" else c.get("dc_meter")) or {}
            p = self._src_power(sid)
            sources.append(dict(id=sid, kind=c["kind"], v=round(s.v, 1), p=round(p, 1), cap=round(s.cap_w, 1),
                                loading=round(p / s.cap_w, 3) if s.cap_w else 0.0, health=sd.state.get(sid, "?"),
                                transfer=transfer.state(sid), soc=(round(s.soc, 3) if s.soc is not None else None),
                                pv=round(s.pv_w, 1), meter_v=round(float(r.get("v", 0.0)), 2),
                                meter_i=round(float(r.get("i", 0.0)), 3), forced_dead=sid in self.emu.forced_dead,
                                tripped_until=(hm_str(self.emu.trip_until[sid] % 1440) if self.emu.trip_until[sid] > t else None)))
        outputs = []
        for o in self.outs:
            fed = o.current is not None
            circ = [dict(name=c.name, kind=c.kind, w=self.cfg["outputs"][o.id]["circuits"][c.name]["w"],
                         demand=c.demand_w, on=bool(fed and (self.on_now[o.id].get(c.name) or (c.name == "essential" and c.demand_w > 0))))
                    for c in o.circuits]
            ess_ok = (o.essential <= 0) or (fed and all(x["on"] for x in circ if x["kind"] == "essential" and x["demand"] > 0))
            outputs.append(dict(id=o.id, label=self.cfg["outputs"][o.id].get("label", o.id), cls=o.cls,
                                default=self.cfg["outputs"][o.id]["default"], source=o.current,
                                demand=round(o.demand, 1), served=round(pw.get(o.id, 0.0), 1),
                                cap=(round(self.caps[o.id], 1) if o.id in self.caps else None),
                                v=round(src[o.current].v, 1) if fed else 0.0,
                                essential_ok=bool(ess_ok), circuits=circ, locked=self.fault_until.get(o.id, -1) > t))
        ts = self.start_ts + pd.Timedelta(minutes=float(t))
        nxt = min(self.scheduled) if self.scheduled else None
        return dict(mode=self.mode, policy=self.policy, transfer_variant=self.ctrls["transfer"].variant,
                    grid_time=hm_str(t % 1440), replay_time=str(ts)[:16], speed=self.speed,
                    replay=self.emu.replay is not None, limit_factor=self.emu.limit_factor,
                    sources=sources, outputs=outputs, metrics=self.metrics(), notes=self.notes,
                    events=list(self.events)[:50], source_ids=list(self.cfg["sources"]),
                    scheduled=(len(sum(self.scheduled.values(), [])) if self.scheduled else 0),
                    next_test=(hm_str(nxt % 1440) if nxt is not None else None),
                    upcoming=[dict(t=hm_str(at % 1440), min=round(at % 1440, 1), do=a[0], arg=a[1])
                              for at in sorted(self.scheduled) for a in self.scheduled[at]],
                    grid_min=round(t % 1440, 2),
                    parallel_events=(self.plant.parallel_events if self.plant else None), ab=self.ab.get("status"))

    def legacy_payload(self):
        """The panel's original MQTT `power/data` message, so the existing dashboards keep working."""
        def rv(name, key, nd=3):
            return round(float((self.rd.get(name) or {}).get(key, 0.0)), nd)
        reg = {}
        for o in self.outs:
            slave = self.cfg["relay_modules"][o.id]["slave"]
            reg[slave] = self.cfg["outputs"][o.id]["contactors"].get(o.current, 0) if o.current else 0
        s = {x["id"]: x for x in self.snap.get("sources", [])}
        d = {"source": "4_phase_power_sources", "timestamp": time.time(), "policy": self.policy,
             "dc1_voltage": rv("dc1", "v", 2), "dc1_current": rv("dc1", "i"), "dc1_power": rv("dc1", "p", 2),
             "dc2_voltage": rv("dc2", "v", 2), "dc2_current": rv("dc2", "i"), "dc2_power": rv("dc2", "p", 2),
             "ac1_voltage": s.get("AC1", {}).get("v", 0.0), "ac1_current": rv("ac1", "i"), "ac1_power": rv("ac1", "p", 2),
             "ac1_frequency": rv("ac1", "f", 1), "ac1_power_factor": rv("ac1", "pf", 2),
             "ac2_voltage": s.get("AC2", {}).get("v", 0.0), "ac2_current": rv("ac2", "i"), "ac2_power": rv("ac2", "p", 2),
             "ac2_frequency": rv("ac2", "f", 1), "ac2_power_factor": rv("ac2", "pf", 2)}
        for slave, r in reg.items():
            d[f"relay_module_{slave}"] = r
        if self.mock:
            d["simulated"] = True                       # so nobody mistakes the simulation for the panel
        tables = {"pzem3_data": (d["ac1_voltage"], d["ac1_current"], d["ac1_power"], reg.get(27, 0)),
                  "pzem4_data": (d["ac2_voltage"], d["ac2_current"], d["ac2_power"], reg.get(28, 0)),
                  "dc_meter_data": (d["dc2_voltage"], d["dc2_current"], d["dc2_power"], reg.get(26, 0))}
        return d, tables

    # ---- main loop
    def run_loop(self, minutes: Optional[float] = None, pub_every_s: float = 1.0):
        dt_nom = self.poll_s * self.speed / 60.0 if self.live else 1.0
        last_pub = 0.0
        t = self.clock.now()                              # carries on where the last call stopped
        t_end = None if minutes is None else t + minutes
        t_prev = None
        try:
            while not self.stop and (t_end is None or t < t_end - 1e-9):
                if self.live:
                    t = self.clock.now()
                    dt = dt_nom if t_prev is None else float(min(max(t - t_prev, 0.0), 5 * dt_nom))
                    t_prev = t
                else:
                    dt = dt_nom
                self.step(t, dt)
                if self.pub and time.monotonic() - last_pub >= pub_every_s:
                    payload, tables = self.legacy_payload()
                    self.pub.publish(self.snap, payload, tables)
                    last_pub = time.monotonic()
                if self.live:
                    time.sleep(self.poll_s)
                else:
                    self.clock.advance(dt)
                    t += dt
        finally:
            self.all_off()
            if self.live:
                print("all relays OFF")
        return self.snap

    def all_off(self):
        """Every relay off, and the controller's own picture made to match (so a later run starts clean)."""
        self.relays.all_off()
        for sel in self.sel.values():
            sel.current = sel.desired = None
        for o in self.outs:
            o.current = None
            o.minutes_since_switch = 1e9
            for c in o.circuits:
                self.on_now[o.id][c.name] = False



# --------------------------------------------------------------------------------------------
# A/B day: both policies on the simulated panel, same replayed voltages, same scripted events
# --------------------------------------------------------------------------------------------
def ab_day(cfg_path: str, replay, start_day: str = "2025-08-08", transfer_variant: str = "safe",
           minutes: float = 1440.0) -> dict:
    out = {"start": start_day, "transfer_variant": transfer_variant, "scenario": [], "policies": {}}
    for e in (load_cfg(cfg_path).get("scenario") or []):
        out["scenario"].append(f"{e['at']} {e['do']} {e.get('source', '')}{'' if 'value' not in e else str(int(100 * float(e['value']))) + ' %'}".strip())
    for pol in ("transfer", "saanjh"):
        cfg = load_cfg(cfg_path)
        r = FusedRunner(cfg, pol, mock=True, replay=replay, start=f"{start_day} 00:00", transfer_variant=transfer_variant,
                        log_dir=os.path.join(ROOT, "runs", "fused"))
        r.scheduled = scenario_actions(cfg)
        series = []
        acc = dict(dark=0.0, served=0.0, demand=0.0, n=0)
        orig = r.step

        def step(t, dt, r=r, orig=orig, series=series, acc=acc):
            # one entry per 10-minute block: output-minutes with essentials dark, mean watts served/wanted
            orig(t, dt)
            acc["dark"] += dt * sum(1 for o in r.snap["outputs"] if not o["essential_ok"])
            acc["served"] += sum(o["served"] for o in r.snap["outputs"])
            acc["demand"] += sum(o["demand"] for o in r.snap["outputs"])
            acc["n"] += 1
            if int(round(t + dt)) % 10 == 0:
                n = max(acc["n"], 1)
                series.append(dict(t=hm_str((t + dt - 10) % 1440), dark_min=round(acc["dark"], 1),
                                   served=round(acc["served"] / n, 1), demand=round(acc["demand"] / n, 1)))
                acc.update(dark=0.0, served=0.0, demand=0.0, n=0)
        r.step = step
        snap = r.run_loop(minutes=minutes)
        trips = [e["t"] + " " + e["text"] for e in r.events if e["kind"] in ("TRIP", "FAULT")]
        out["policies"][pol] = dict(metrics=snap["metrics"][pol], series=series, parallel_events=snap["parallel_events"],
                                    trips=trips[:10])
    return out


# --------------------------------------------------------------------------------------------
def serve(runner: FusedRunner, port: int, host: str = "127.0.0.1", ab_fn=None):
    index = os.path.join(HERE, "web", "index.html")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(index, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if self.path.startswith("/fonts/"):
                name = os.path.basename(self.path)               # no directory walking
                f = os.path.join(HERE, "web", "fonts", name)
                if name.endswith(".woff2") and os.path.isfile(f):
                    with open(f, "rb") as fh:
                        return self._send(200, fh.read(), "font/woff2")
            if self.path == "/api/state":
                return self._send(200, runner.snap)
            if self.path == "/api/ab":
                return self._send(200, runner.ab)
            self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                b = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            src_ok = str(b.get("source")) in runner.cfg["sources"]
            if self.path == "/api/policy" and b.get("name") in runner.ctrls:
                runner.actions.put(("policy", str(b.get("name"))))
            elif self.path == "/api/fail" and src_ok:
                runner.actions.put(("fail", str(b.get("source"))))
            elif self.path == "/api/restore" and src_ok:
                runner.actions.put(("restore", str(b.get("source"))))
            elif self.path == "/api/limit":
                try:
                    runner.actions.put(("limit", float(b.get("factor", 1.0))))
                except (TypeError, ValueError):
                    return self._send(400, {"error": "factor must be a number"})
            elif self.path == "/api/reset":
                runner.actions.put(("reset",))
            elif self.path == "/api/scenario":
                runner.actions.put(("scenario",))
            elif self.path == "/api/cancel":
                runner.actions.put(("cancel",))
            elif self.path == "/api/ab" and ab_fn is not None:
                if runner.ab.get("status") != "running":
                    runner.ab = {"status": "running"}

                    def work():
                        try:
                            runner.ab = {"status": "done", **ab_fn()}
                        except Exception as e:          # shown in the console, never stops the loop
                            runner.ab = {"status": "error", "error": str(e)}
                    threading.Thread(target=work, daemon=True).start()
            else:
                return self._send(400, {"error": "unknown request"})
            self._send(200, {"ok": True})

    srv = ThreadingHTTPServer((host, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def load_replay(cfg) -> Optional[pd.DataFrame]:
    rp = cfg.get("replay") or {}
    if not rp.get("file"):
        return None
    f = rp["file"] if os.path.isabs(rp["file"]) else os.path.join(ROOT, rp["file"])
    return pd.read_csv(f, index_col=0, parse_dates=True).ffill()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "panel.yaml"))
    ap.add_argument("--policy", choices=["saanjh", "transfer"], default="saanjh")
    ap.add_argument("--transfer-variant", choices=["safe", "original"], default="safe",
                    help="safe = pzem_read_safe.py rules (default); original = pzem_read_fixed.py as found")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--mock", action="store_true", help="simulated panel (default)")
    g.add_argument("--hw", action="store_true", help="real RS-485 bus")
    ap.add_argument("--armed", action="store_true", help="with --hw: actually switch the contactors")
    ap.add_argument("--live", action="store_true", help="real time (1 wall s = `speed` grid s); always on with --hw")
    ap.add_argument("--minutes", type=float, default=None, help="stop after this many grid minutes")
    ap.add_argument("--start", default=None, help='replay day and start time, e.g. "2025-08-08 17:30"')
    ap.add_argument("--web", type=int, default=0, help="serve the console on this port (e.g. 8080)")
    ap.add_argument("--lan", action="store_true", help="let other computers on the network open the console")
    ap.add_argument("--mqtt", action="store_true")
    ap.add_argument("--mysql", action="store_true")
    ap.add_argument("--datajson", action="store_true", help="write the panel's original data.json (+ a 'saanjh' block)")
    ap.add_argument("--no-replay", action="store_true", help="AC voltages from the meters, not the recording")
    ap.add_argument("--emulate-limits", action="store_true",
                    help="on --hw: also trip sources above their cap (always on in --mock)")
    ap.add_argument("--ab", action="store_true", help="run the A/B day (both policies, simulated) and exit")
    a = ap.parse_args(argv)
    if a.armed and not a.hw:
        ap.error("--armed only makes sense with --hw")
    cfg = load_cfg(a.config)
    rp = cfg.get("replay") or {}
    start = a.start or rp.get("start", "2025-08-08 00:00")
    replay = None if (a.no_replay or a.hw) else load_replay(cfg)
    ab_fn = (lambda: ab_day(a.config, load_replay(cfg), str(pd.Timestamp(start).date()), a.transfer_variant))
    if a.ab:
        res = ab_day(a.config, load_replay(cfg), str(pd.Timestamp(start).date()), a.transfer_variant)
        print("scenario:", "; ".join(res["scenario"]))
        for pol, r in res["policies"].items():
            print(f"{pol:7s}", json.dumps(r["metrics"]), "parallel:", r["parallel_events"])
            for x in r["trips"]:
                print("         ", x)
        return res
    if a.hw and a.armed:
        print("ARMED: contactors will switch. Wiring traced, supervisor present, e-stop tested?", file=sys.stderr)
        if input("Type ARMED to continue: ").strip() != "ARMED":
            sys.exit("stopped")
    pub = None
    if a.mqtt or a.mysql or a.datajson:
        pc = cfg.get("publish", {})
        pub = Publisher(cfg, mqtt_on=a.mqtt, mysql_on=a.mysql, datajson=pc.get("data_json") if a.datajson else None)
    r = FusedRunner(cfg, a.policy, mock=not a.hw, armed=a.armed, replay=replay, start=start,
                    live=a.live or a.hw, publisher=pub, emulate_limits=(True if not a.hw else a.emulate_limits),
                    transfer_variant=a.transfer_variant, log_dir=os.path.join(ROOT, "runs", "fused"))
    if a.web:
        host = "0.0.0.0" if a.lan else "127.0.0.1"
        serve(r, a.web, host, ab_fn)
        print(f"console: http://localhost:{a.web}" + (f"   (other computers: http://<pi-address>:{a.web})" if a.lan else ""))
    print(f"{r.mode}, policy {r.policy}, starting {hm_str(r.t0)}; Ctrl+C stops and switches every relay OFF")

    def _terminate(signum, frame):                      # kill / systemctl stop: same clean exit as Ctrl+C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _terminate)
    try:
        snap = r.run_loop(minutes=a.minutes)
    except KeyboardInterrupt:
        snap = r.snap
    print(json.dumps(snap.get("metrics", {}), indent=1))


if __name__ == "__main__":
    main()
