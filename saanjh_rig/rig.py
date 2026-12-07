"""The rig: relays, interlocked source selectors, meters, and the supply arbiter.

Three actors want a say over a home's supply contactors, and the arbiter settles it in this order:

1. Node rotation (residual rotation, darkness-ceiling aware)       -> home off
2. Node backup transfer (inverter shift, DT battery)               -> home on its inverter / battery
3. Meter load switch (IS 15959 class 70: trip and lockout)         -> home off
4. Assigned phase (moved only by the lineman, after advice)        -> home on its phase

`MockRig` computes the electricity from the plant model; `HardwareRig` reads PZEM meters over
Modbus. Both drive the same RelayBank and SourceSelectors.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .config import Config
from .hw.modbus import MeterBus
from .hw.relays import RelayBank
from .hw.selector import SourceSelector
from .plant import Plant


class Rig:
    def __init__(self, cfg: Config, clock, mock: bool = True, mock_relays: Optional[bool] = None):
        self.cfg = cfg
        self.clock = clock
        self.mock = mock
        self.relays = RelayBank(cfg.relays, mock=mock if mock_relays is None else mock_relays, clock=clock)
        il = cfg.interlock
        self.sel = {h: SourceSelector(h, home.supply, self.relays, clock, il["dead_time_s"], il["min_dwell_s"])
                    for h, home in cfg.homes.items()}
        for home in cfg.homes.values():
            for c in home.circuits.values():
                if c.relay:
                    self.relays.ensure(c.relay)
            if home.indicator:
                self.relays.ensure(home.indicator)
        self.arb = {h: dict(phase=home.phase, backup=None, meter_on=True, rotation=False)
                    for h, home in cfg.homes.items()}
        self.indicator: Dict[str, bool] = {h: False for h in cfg.homes}

    # lifecycle ---------------------------------------------------------------------------
    def start(self) -> None:
        self.relays.all_off()
        self.relays.enable_coils()
        self.resolve()

    def close(self) -> None:
        self.relays.close()

    # actuation ---------------------------------------------------------------------------
    def set_circuit(self, h: str, name: str, on: bool) -> None:
        c = self.cfg.homes[h].circuits[name]
        if c.kind == "essential":
            return
        if c.relay:
            if self.relays.is_on(c.relay) != on:
                self.relays.set(c.relay, on)
        else:
            self._manual_circuit(h, name, on)

    def _manual_circuit(self, h: str, name: str, on: bool) -> None:
        pass  # a hand-operated switch on the real panel: nothing to drive

    def circuit_is_on(self, h: str, name: str) -> bool:
        c = self.cfg.homes[h].circuits[name]
        if c.kind == "essential":
            return True
        return self.relays.is_on(c.relay) if c.relay else False

    def set_indicator(self, h: str, on: bool) -> None:
        self.indicator[h] = on
        ch = self.cfg.homes[h].indicator
        if ch and self.relays.is_on(ch) != on:
            self.relays.set(ch, on)

    def effective(self, h: str) -> Optional[str]:
        a = self.arb[h]
        if a["rotation"]:
            return None
        if a["backup"]:
            return a["backup"]
        if not a["meter_on"]:
            return None
        return a["phase"]

    def resolve(self) -> None:
        for h, s in self.sel.items():
            s.request(self.effective(h))

    def source_of(self, h: str) -> Optional[str]:
        return self.sel[h].current

    # measurement -------------------------------------------------------------------------
    def read(self) -> dict:
        raise NotImplementedError


class MockRig(Rig):
    def __init__(self, cfg: Config, clock, rng: np.random.Generator):
        super().__init__(cfg, clock, mock=True)
        self.plant = Plant(cfg, self.relays, rng)

    def _manual_circuit(self, h: str, name: str, on: bool) -> None:
        self.plant.manual[h][name] = on

    def circuit_is_on(self, h: str, name: str) -> bool:
        return self.plant.circuit_on(h, name)

    def step(self, dt_min: float) -> None:
        self.plant.step(dt_min)

    def read(self) -> dict:
        st = self.plant.solve()
        n = self.plant.noisy
        src = {s: n(st["v_src"][s], st["i_src"][s], st["p_src"][s]) for s in self.cfg.sources}
        homes = {}
        for h, x in st["homes"].items():
            r = n(x["v"], x["i"], x["p"]) if x["live"] else dict(v=0.0, i=0.0, p=0.0, stale=False)
            r["source"] = x["source"] if x["live"] else None
            homes[h] = r
        dc = {s: dict(v=round(st["batt_v"][s], 2), soc=st["soc"][s], tripped=st["inv_tripped"][s])
              for s in st["soc"]}
        return dict(sources=src, homes=homes, dc=dc, events=list(self.plant.events))


class HardwareRig(Rig):
    """The crossbar panel: PZEM meters over Modbus, relays on GPIO / MCP23017.

    armed=False is listen-only: the meters are read but no relay output is touched."""

    def __init__(self, cfg: Config, clock, serial_factory=None, armed: bool = False):
        super().__init__(cfg, clock, mock=False, mock_relays=not armed)
        self.armed = armed
        self.bus = MeterBus(cfg.meters, serial_factory=serial_factory)

    def step(self, dt_min: float) -> None:
        pass

    def read(self) -> dict:
        cfg = self.cfg
        homes = {}
        for h, home in cfg.homes.items():
            r = self.bus.read(home.meter) if home.meter else None
            r = dict(r) if r else dict(v=0.0, i=0.0, p=0.0, stale=True)
            r["source"] = self.source_of(h)
            homes[h] = r
        src = {}
        for s, so in cfg.sources.items():
            r = self.bus.read(so.meter) if so.meter else None
            if r is None:  # no meter on this source: sum the homes it feeds
                p = sum(x["p"] for x in homes.values() if x["source"] == s)
                v = np.mean([x["v"] for x in homes.values() if x["source"] == s] or [0.0])
                r = dict(v=float(v), i=p / max(v, 50.0), p=p, stale=True, estimated=True)
            src[s] = r
        dc = {}
        for s, so in cfg.sources.items():
            if so.dc_meter:
                r = self.bus.read(so.dc_meter)
                if r:
                    dc[s] = dict(v=r["v"], soc=None, tripped=r["v"] < 10.5)
        return dict(sources=src, homes=homes, dc=dc, events=[])
