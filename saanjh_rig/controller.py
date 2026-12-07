"""One control loop for the bench: read meters, run meters/households/head-end/Node/cloud, switch.

Each tick (one grid minute):
 1. read every meter (PZEMs on the panel, or the mock plant);
 2. each emulated smart meter runs its limiter on the home's grid power: warn, or trip and lock out;
 3. households react (switch appliances on the homes board);
 4. the head-end delivers whatever commands are due (late, some never);
 5. the Node does fast balancing from its DT measurement;
 6. the cloud plans, sends, retries, corrects, lifts and audits;
 7. scenario / operator actions due now are applied;
 8. the supply arbiter drives the interlocked contactors;
 9. the topology learner and the metrics take their samples.
"""
from __future__ import annotations

import csv
import json
import os
import threading
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from .clock import SimClock, WallClock
from .cloud import Cloud
from .config import Config, hm, hm_str
from .forecast import Forecast
from .headend import HeadEnd
from .households import Household
from .is15959 import SmartMeter
from .metrics import Metrics
from .node import Node
from .rig import HardwareRig, MockRig
from .topology import TopologyLearner


class Controller:
    def __init__(self, cfg: Config, mock: bool = True, realtime: bool = False, speed: float = 60.0,
                 seed: Optional[int] = None, serial_factory=None, saanjh_enabled: bool = True, armed: bool = False):
        self.cfg = cfg
        self.seed = cfg.seed if seed is None else int(seed)
        ss = np.random.SeedSequence(self.seed)
        r_plant, r_house, r_meter, r_he = [np.random.default_rng(s) for s in ss.spawn(4)]
        self.clock = WallClock(cfg.t_start, speed) if realtime else SimClock(cfg.t_start)
        self.rig = MockRig(cfg, self.clock, r_plant) if mock else HardwareRig(cfg, self.clock, serial_factory, armed)
        self.households = {h: Household(home, np.random.default_rng([self.seed, 31, i]), cfg.saanjh)
                           for i, (h, home) in enumerate(cfg.homes.items())}
        self.meter_id = {h: (home.meter or f"m_{h}") for h, home in cfg.homes.items()}
        self.meters = {self.meter_id[h]: SmartMeter(self.meter_id[h], h, cfg.saanjh, np.random.default_rng([self.seed, 47, i]),
                                                    cfg.block_min) for i, h in enumerate(cfg.homes)}
        self.meter_of = {h: self.meters[self.meter_id[h]] for h in cfg.homes}
        self.headend = HeadEnd(cfg.headend, self.meters, r_he)
        self.forecast = Forecast(cfg, seed=self.seed + 1000)
        self.cloud = Cloud(cfg, self.forecast, self.headend, self.meter_id)
        self.node = Node(cfg, self.rig, self.cloud)
        self.topology = TopologyLearner(cfg)
        self.metrics = Metrics(cfg)
        self.saanjh_enabled = saanjh_enabled
        self.actions: List[tuple] = []
        self.lock = threading.RLock()
        self.t = cfg.t_start
        self.started = False
        self.finished = False
        self.oplog: List[tuple] = []

    # operator / scenario API ---------------------------------------------------------------
    def at(self, when, fn: Callable, label: str = "") -> None:
        self.actions.append((hm(when), fn, label))
        self.actions.sort(key=lambda a: a[0])

    def declare(self, cut: float, start, end, by: str = "operator-1") -> None:
        with self.lock:
            self.cloud.declare(self.t, cut, hm(start), hm(end), by)

    def approve(self, by: str = "operator-2") -> bool:
        with self.lock:
            return self.cloud.approve(self.t, by)

    def kill(self, by: str = "operator") -> None:
        with self.lock:
            self.cloud.kill(self.t, by)

    def lineman_move(self, h: str, phase: str) -> None:
        """A lineman physically moves home h to another phase (break-before-make via the contactors)."""
        with self.lock:
            self.rig.arb[h]["phase"] = phase
            self.oplog.append((self.t, f"lineman moves {h} to phase {phase}"))
            self.cloud.lineman_moved(self.t, h, phase)

    def apply_advice(self) -> Optional[dict]:
        if not self.cloud.advice:
            return None
        a = self.cloud.advice[0]
        self.lineman_move(a["home"], a["to"])
        return a

    def accept_learner_flags(self) -> List[str]:
        """Operator confirms the topology learner's flags (after a lineman check): the map follows them."""
        done = []
        with self.lock:
            for h, ph in list(self.topology.flags.items()):
                self.cloud.lineman_moved(self.t, h, ph)
                done.append(h)
        return done

    def meter_offline(self, h: str, t0, t1) -> None:
        self.headend.go_offline(self.meter_id[h], hm(t0), hm(t1))
        self.oplog.append((self.t, f"test: {h}'s meter loses its link {t0}-{t1}; commands sent then are lost"))

    def drop_next(self, h: str, kind: str, n: int = 1) -> None:
        self.headend.drop_next(self.meter_id[h], kind, n)
        self.oplog.append((self.t, f"test: the next {n} '{kind}' command(s) to {h} will be lost"))

    # the loop --------------------------------------------------------------------------------
    def start(self) -> None:
        self.rig.start()
        self.started = True
        if self.saanjh_enabled:
            self.cloud.maybe_protect(self.t)
            if len(self.cfg.phases()) > 1:
                self.cloud.compute_advice(self.t)

    def tick(self) -> None:
        cfg, t, dt = self.cfg, self.t, self.cfg.tick_min
        with self.lock:
            self.rig.step(dt)
            m = self.rig.read()
            phases = set(cfg.phases())
            for h in cfg.homes:
                meter = self.meter_of[h]
                x = m["homes"][h]
                p_grid = x["p"] if x.get("source") in phases else 0.0
                ev = meter.step(t, p_grid, x["v"], dt)
                if ev == "trip":
                    self.rig.arb[h]["meter_on"] = False
                elif ev == "reconnect":
                    self.rig.arb[h]["meter_on"] = True
                self.rig.set_indicator(h, meter.indicator)
            for h, hh in self.households.items():
                want = hh.step(t, self.meter_of[h], m["homes"][h]["p"], h in self.node.rung_held)
                for name, on in want.items():
                    self.rig.set_circuit(h, name, on)
            self.headend.step(t)
            for h in cfg.homes:
                if self.meter_of[h].control_state == "connected":
                    self.rig.arb[h]["meter_on"] = True
            if self.saanjh_enabled:
                self.node.step(t, m, self.metrics.dark_min)
                self.cloud.step(t, self.node.block_avgs, self.metrics.dark_min)
            while self.actions and self.actions[0][0] <= t + 1e-9:
                _, fn, label = self.actions.pop(0)
                if label:
                    self.oplog.append((t, label))
                fn()
            self.rig.resolve()
            self.topology.observe(t, m, self.cloud.map)
            self.metrics.record(t, m, self.households, self.meter_of, self.cloud, self.node, self.rig)
            self.last_m = m

    def run(self, until: Optional[float] = None, on_tick: Optional[Callable] = None) -> None:
        end = self.cfg.t_end if until is None else until
        if not self.started:
            self.start()
        try:
            while self.t <= end + 1e-9:
                self.tick()
                if on_tick:
                    on_tick(self)
                self.t += self.cfg.tick_min
                if isinstance(self.clock, SimClock):
                    self.clock.advance(self.cfg.tick_min)
                else:
                    self.clock.sleep_until(self.t)
        finally:
            self.finished = True
            self.rig.relays.all_off()

    # reporting -------------------------------------------------------------------------------
    def events(self) -> List[tuple]:
        ev = [(t, "cloud", m) for t, m in self.cloud.log] + [(t, "node", m) for t, m in self.node.log]
        ev += [(t, "topology", m) for t, m in self.topology.log] + [(t, "operator", m) for t, m in self.oplog]
        for h, meter in self.meter_of.items():
            for e in meter.events:
                if e[1] in ("warning", "trip", "reconnect"):
                    ev.append((e[0], "meter", f"{h} {e[1]}" + (f" at {e[2]} W (limit {e[3]} W)" if e[1] != "reconnect" else "")))
        return sorted(ev, key=lambda x: x[0])

    def summary(self) -> dict:
        truth = {h: self.rig.arb[h]["phase"] for h in self.cfg.homes}
        s = self.metrics.summary(self.cloud, self.headend, self.node, self.topology, self.meter_of, truth)
        s["seed"] = self.seed
        return s

    def snapshot(self) -> dict:
        """State for the dashboard."""
        with self.lock:
            cfg, m = self.cfg, getattr(self, "last_m", None)
            ev = self.cloud.event
            homes = {}
            for h, home in cfg.homes.items():
                meter = self.meter_of[h]
                x = m["homes"][h] if m else dict(p=0, v=0, source=None)
                it = self.cloud.intent[h]
                homes[h] = dict(label=home.label, p=x["p"], v=x["v"], source=x.get("source"),
                                phase=self.rig.arb[h]["phase"], recorded=self.cloud.map[h],
                                floor=home.floor_w, limit=meter.threshold, mode=meter.mode,
                                state=self.metrics.rows[-1].get(f"state_{h}") if self.metrics.rows else "OK",
                                pending=bool(it and not it["confirmed"]), intent=(it["kind"] if it else None),
                                want=self.households[h].demand_w(self.t), dark=self.metrics.dark_min[h],
                                learned=(self.topology.result.get(h) or {}).get("phase"))
            rows = self.metrics.rows[-240:]
            return dict(t=self.t, clock=hm_str(self.t), name=cfg.name, phases=cfg.phases(),
                        sources={s: dict(label=so.label, kind=so.kind, rating=so.rating_w,
                                         p=(m["sources"][s]["p"] if m else 0), v=(m["sources"][s]["v"] if m else 0),
                                         dc=(m["dc"].get(s) if m else None)) for s, so in cfg.sources.items()},
                        homes=homes, series=rows,
                        event=(dict(kind=ev["kind"], cut=ev.get("cut"), t0=hm_str(ev["t0"]), t1=hm_str(ev["t1"]),
                                    mode=ev["mode"], c={k: (None if not np.isfinite(v) else round(v, 1)) for k, v in ev["c"].items()},
                                    progress=self.metrics.progress(ev, self.t))
                               if ev else None),
                        pending=self.cloud.pending, advice=self.cloud.advice,
                        log=[(hm_str(t), who, msg) for t, who, msg in self.events()[-40:]],
                        finished=self.finished)

    def save(self, out_dir: str) -> str:
        os.makedirs(out_dir, exist_ok=True)
        if self.metrics.rows:
            keys = list(self.metrics.rows[0].keys())
            with open(os.path.join(out_dir, "timeseries.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(self.metrics.rows)
        with open(os.path.join(out_dir, "events.txt"), "w") as f:
            for t, who, msg in self.events():
                f.write(f"{hm_str(t)}  {who:9s} {msg}\n")
        with open(os.path.join(out_dir, "commands.json"), "w") as f:
            json.dump(self.headend.log, f, indent=1, default=float)
        s = self.summary()
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(s, f, indent=1, default=float)
        return out_dir
