"""Load and check a rig configuration (YAML).

Everything that differs between the simulated plant and the real crossbar panel lives in the
config: which source feeds which home through which relay channel, the meter addresses,
the loads in each home, and the Saanjh settings. Times are grid clock times ("19:00") and are
stored as minutes since midnight.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import yaml

SOURCE_KINDS = ("phase", "dt_battery", "home_inverter")
CIRCUIT_KINDS = ("essential", "comfort", "heavy", "ev")


def hm(v) -> float:
    """'19:30' -> 1170.0 minutes since midnight; numbers pass through."""
    if isinstance(v, (int, float)):
        return float(v)
    h, m = str(v).split(":")
    return int(h) * 60 + int(m)


def hm_str(t: float) -> str:
    t = int(round(t)) % (24 * 60)
    return f"{t // 60:02d}:{t % 60:02d}"


def _pair(v, conv=float) -> Tuple[float, float]:
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return (conv(v[0]), conv(v[1]))
    return (conv(v), conv(v))


@dataclass
class Source:
    id: str
    kind: str
    label: str
    rating_w: float
    v_nom: float = 230.0
    meter: Optional[str] = None
    dc_meter: Optional[str] = None
    battery_wh: float = 0.0
    droop_v_per_a: float = 2.0      # mock plant: source voltage drop per ampere drawn
    wander_v: float = 2.0           # mock plant: slow random wander of the open-circuit voltage


@dataclass
class Circuit:
    name: str
    w: float
    kind: str = "comfort"                          # essential | comfort | heavy | ev
    relay: Optional[str] = None
    on: Optional[Tuple[float, float]] = None       # comfort: switch-on time range (YAML key on_at)
    off: Optional[Tuple[float, float]] = None      # comfort: switch-off time range (YAML key off_at)
    start: Optional[Tuple[float, float]] = None    # heavy / ev: start time range
    dur_min: Optional[Tuple[float, float]] = None  # heavy / ev: duration range (minutes)
    opted_in: bool = False                         # ev: relay rung opted in to Saanjh


@dataclass
class Home:
    id: str
    label: str
    meter: Optional[str]
    phase: str
    floor_w: float
    supply: Dict[str, str]
    circuits: Dict[str, Circuit]
    inverter: Optional[str] = None
    indicator: Optional[str] = None
    r_line: float = 1.5             # mock plant: ohms of LT line + service cable to this home


@dataclass
class Config:
    name: str
    mode: str
    t_start: float
    t_end: float
    tick_min: float
    block_min: float
    sources: Dict[str, Source]
    homes: Dict[str, Home]
    critical: Optional[dict]
    relays: dict
    meters: dict
    saanjh: dict
    headend: dict
    node: dict
    interlock: dict
    seed: int = 1
    raw: dict = field(default_factory=dict)

    # convenience -------------------------------------------------------------------------
    def phases(self) -> List[str]:
        return [s for s, v in self.sources.items() if v.kind == "phase"]

    def blocks(self, t0: float, t1: float) -> List[float]:
        """Block start times covering [t0, t1)."""
        b = self.block_start(t0)
        out = []
        while b < t1 - 1e-9:
            out.append(b)
            b += self.block_min
        return out

    def block_start(self, t: float) -> float:
        k = int((t - self.t_start + 1e-9) // self.block_min)
        return self.t_start + k * self.block_min


DEFAULT_SAANJH = dict(
    warning_depth=0.10, stage_b_approved=False, darkness_ceiling_min=30, plan_quantile=0.7,
    send_ahead_min=60, retry_min=15, correction_min=45, correction_gain=1.0, lift_early_min=30,
    limit_tolerance=0.02, over_threshold_min=5, lockout_min=[3, 6], compliance=0.5,
    learned_compliance=0.8, reaction_min=[1, 3], budget_tolerance=0.02, resend_change=0.03,
    phase_aware=True, forecast_draws=200, forecast_error=0.0, relax_deadband=0.08, relax_gain=0.5, relax_max=0.15, plan_combine="mean")
DEFAULT_HEADEND = dict(latency_min=[10, 45], delivery=0.92, confirm_min=[0, 2])
DEFAULT_NODE = dict(escalate_over=0.03, escalate_after_min=3, release_under=0.80, release_after_min=10,
                    shift_min=30, battery_min_soc=0.30, inverter_min_v=11.9, start_margin_v=0.25, slot_min=15,
                    return_stagger_min=2, protect_phases=True)
DEFAULT_INTERLOCK = dict(dead_time_s=0.3, min_dwell_s=1.0)


def _circuit(name: str, c: dict) -> Circuit:
    # YAML 1.1 reads bare `on:` / `off:` keys as booleans, so the config uses on_at / off_at
    on = c.get("on_at", c.get("on", c.get(True)))
    off = c.get("off_at", c.get("off", c.get(False)))
    kind = c.get("kind") or next((k for k in CIRCUIT_KINDS if name.startswith(k)), None)
    if kind not in CIRCUIT_KINDS:
        raise ValueError(f"circuit {name}: set kind to one of {CIRCUIT_KINDS} (or start its name with one)")
    return Circuit(name=name, w=float(c["w"]), kind=kind, relay=c.get("relay"),
                   on=_pair(on, hm), off=_pair(off, hm),
                   start=_pair(c.get("start"), hm), dur_min=_pair(c.get("dur_min")),
                   opted_in=bool(c.get("opted_in", False)))


def load(path: str) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return from_dict(raw)


def from_dict(raw: dict) -> Config:
    t = raw.get("time", {})
    sources = {}
    for sid, s in raw["sources"].items():
        kind = s.get("kind", "phase")
        if kind not in SOURCE_KINDS:
            raise ValueError(f"source {sid}: kind must be one of {SOURCE_KINDS}")
        sources[sid] = Source(id=sid, kind=kind, label=s.get("label", sid), rating_w=float(s["rating_w"]),
                              v_nom=float(s.get("v_nom", 230)), meter=s.get("meter"), dc_meter=s.get("dc_meter"),
                              battery_wh=float(s.get("battery_wh", 0)),
                              droop_v_per_a=float(s.get("droop_v_per_a", 2.0 if kind == "phase" else 6.0)),
                              wander_v=float(s.get("wander_v", 2.0 if kind == "phase" else 0.6)))
    homes = {}
    for hid, h in raw["homes"].items():
        circuits = {n: _circuit(n, c) for n, c in (h.get("circuits") or {}).items() if c}
        if "essential" not in circuits or circuits["essential"].kind != "essential":
            raise ValueError(f"home {hid}: needs a circuit named 'essential' (its floor)")
        if sum(c.kind == "essential" for c in circuits.values()) != 1:
            raise ValueError(f"home {hid}: exactly one essential circuit")
        supply = dict(h["supply"])
        for sid in supply:
            if sid not in sources:
                raise ValueError(f"home {hid}: supply source {sid} not defined")
        phase = h.get("phase") or next(s for s in supply if sources[s].kind == "phase")
        if sources[phase].kind != "phase":
            raise ValueError(f"home {hid}: phase {phase} is not a phase source")
        inv = h.get("inverter")
        if inv and (inv not in supply or sources[inv].kind != "home_inverter"):
            raise ValueError(f"home {hid}: inverter {inv} must be a home_inverter source in its supply map")
        floor = float(h.get("floor_w", circuits["essential"].w * 1.15))
        if floor < circuits["essential"].w:
            raise ValueError(f"home {hid}: floor {floor} W is below its essential load")
        homes[hid] = Home(id=hid, label=h.get("label", hid), meter=h.get("meter"), phase=phase, floor_w=floor,
                          supply=supply, circuits=circuits, inverter=inv, indicator=h.get("indicator"),
                          r_line=float(h.get("r_line", 1.5)))
    cfg = Config(name=raw.get("name", "rig"), mode=raw.get("mode", "backup"),
                 t_start=hm(t.get("start", "17:00")), t_end=hm(t.get("end", "23:30")),
                 tick_min=float(t.get("tick_min", 1)), block_min=float(t.get("block_min", 15)),
                 sources=sources, homes=homes, critical=raw.get("critical"),
                 relays=raw.get("relays", {}), meters=raw.get("meters", {}),
                 saanjh={**DEFAULT_SAANJH, **(raw.get("saanjh") or {})},
                 headend={**DEFAULT_HEADEND, **(raw.get("headend") or {})},
                 node={**DEFAULT_NODE, **(raw.get("node") or {})},
                 interlock={**DEFAULT_INTERLOCK, **(raw.get("interlock") or {})},
                 seed=int(raw.get("seed", 1)), raw=raw)
    _check_channels(cfg)
    return cfg


def _check_channels(cfg: Config) -> None:
    """Every relay channel used must be unique, and every home's supply channels distinct."""
    used = {}
    for h in cfg.homes.values():
        for sid, ch in h.supply.items():
            if ch in used:
                raise ValueError(f"relay channel {ch} used twice ({used[ch]} and {h.id}/{sid})")
            used[ch] = f"{h.id}/{sid}"
        for c in h.circuits.values():
            if c.relay:
                if c.relay in used:
                    raise ValueError(f"relay channel {c.relay} used twice ({used[c.relay]} and {h.id}/{c.name})")
                used[c.relay] = f"{h.id}/{c.name}"
        if h.indicator:
            if h.indicator in used:
                raise ValueError(f"relay channel {h.indicator} used twice")
            used[h.indicator] = f"{h.id}/indicator"
    known = set()
    for bank in (cfg.relays.get("banks") or {}).values():
        known.update((bank.get("pins") or {}).keys())
    missing = [ch for ch in used if known and ch not in known]
    if missing:
        raise ValueError(f"relay channels with no pin in relays.banks: {missing}")
