"""Demo scenarios: the evenings the prototype has to show, scripted so they run the same way on the
mock plant and on the panel.

S1   normal evening, no shortage
S2   planned 20% cut 19:00-22:00 with an hour's notice; Stage B approved, so meters may trip
S2W  the same cut with warning-only meters (Stage B not approved)
S3   planned 8% cut (warning-only); Home 2's meter is offline 21:25-22:50, so every lift is lost and
     it stays limited - fail to floor
S4   20% cut declared at 19:00 with no notice; the Node bridges the first hour
S5   phase mode: DT protection (phase-aware caps) and the lineman applies the console's move at 20:00
S5A  phase mode: phase-aware caps, no move (comparison)
S5B  phase mode: phase-blind caps, no move (comparison)
S6   baseline without Saanjh: the whole DT is rotated off for 20% of the window (3 x 12 minutes)
S7   phase mode: H3 is moved R -> B at 18:20 without telling anyone; the topology learner flags it from
     voltages and the operator confirms the flag at 19:10, after which caps follow the true phases
"""
from __future__ import annotations

import copy
import os
from typing import Optional

import yaml

from .config import from_dict, hm
from .controller import Controller

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(os.path.dirname(HERE), "config")


def _planned(cut, declare="17:50", approve="17:52", start="19:00", end="22:00"):
    def setup(c: Controller):
        c.at(declare, lambda: c.declare(cut, start, end, by="operator-1"), f"operator-1 declares a {cut:.0%} cut {start}-{end}")
        c.at(approve, lambda: c.approve(by="operator-2"), "operator-2 approves")
    return setup


def _lost_lift(c: Controller):
    _planned(0.08)(c)
    c.at("17:55", lambda: c.meter_offline("H2", "21:25", "22:50"), "")


def _no_notice(c: Controller):
    _planned(0.20, declare="19:00", approve="19:00")(c)


def _move(c: Controller):
    c.at("20:00", c.apply_advice, "lineman applies the console's rebalancing advice")


def _unrecorded_move(c: Controller):
    def move():
        c.rig.arb["H3"]["phase"] = "B"          # physically moved; nobody updates the DISCOM's map
        c.oplog.append((c.t, "someone moves H3 from R to B and does not report it (map still says R)"))
    c.at("18:20", move, "")
    c.at("19:10", c.accept_learner_flags, "operator confirms the topology learner's flags after a lineman check")


def _feeder_rotation(cut=0.20, start="19:00", end="22:00", slot=12):
    def setup(c: Controller):
        t0, t1 = hm(start), hm(end)
        ev = dict(kind="cut", cut=cut, t0=t0, t1=t1, approved_at=t0 - 70, mode="feeder rotation (no Saanjh)",
                  budgets={}, delta={}, c={}, still_limited=None)
        for b in c.cfg.blocks(t0, t1):
            ev["budgets"][b] = c.cloud._budgets(ev, b)
        c.cloud.history.append(ev)
        total = cut * (t1 - t0)
        n = max(1, int(round(total / slot)))
        gap = (t1 - t0) / n
        for k in range(n):
            a = t0 + gap * k + (gap - slot) / 2
            def off(): [c.rig.arb[h].update(rotation=True) for h in c.cfg.homes]
            def on(): [c.rig.arb[h].update(rotation=False) for h in c.cfg.homes]
            c.at(a, off, f"DISCOM rotation: whole DT off for {slot} min")
            c.at(a + slot, on, "DISCOM rotation: DT back on")
    return setup


SCENARIOS = {
    "S1": dict(title="Normal evening, no shortage", config="rig_backup_mode.yaml", setup=None),
    "S2": dict(title="Planned 20% cut, 1 h notice, Stage B approved (meters may trip)", config="rig_backup_mode.yaml",
               overrides={"saanjh": {"stage_b_approved": True}}, setup=_planned(0.20)),
    "S2W": dict(title="Planned 20% cut, 1 h notice, warning-only meters", config="rig_backup_mode.yaml",
                overrides={"saanjh": {"stage_b_approved": False}}, setup=_planned(0.20)),
    "S3": dict(title="Planned 8% cut, Home 2's meter offline when the lift goes out", config="rig_backup_mode.yaml",
               setup=_lost_lift),
    "S4": dict(title="20% cut declared at 19:00 with no notice", config="rig_backup_mode.yaml",
               overrides={"saanjh": {"stage_b_approved": True}}, setup=_no_notice),
    "S5": dict(title="Phase mode: DT protection, then the lineman applies the advice at 20:00", config="rig_phase_mode.yaml",
               setup=_move),
    "S5A": dict(title="Phase mode: phase-aware caps, no move", config="rig_phase_mode.yaml", setup=None),
    "S5B": dict(title="Phase mode: phase-blind caps, no move", config="rig_phase_mode.yaml",
                overrides={"saanjh": {"phase_aware": False}}, setup=None),
    "S7": dict(title="Phase mode: an unrecorded move that only the topology learner can find", config="rig_phase_mode.yaml",
               setup=_unrecorded_move),
    "S6": dict(title="Baseline without Saanjh: whole DT rotated off for 20% of the window", config="rig_backup_mode.yaml",
               setup=_feeder_rotation(0.20), saanjh=False),
}


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def build(name: str, config_path: Optional[str] = None, seed: Optional[int] = None, mock: bool = True,
          realtime: bool = False, speed: float = 60.0, serial_factory=None, extra: Optional[dict] = None,
          armed: bool = False) -> Controller:
    sc = SCENARIOS[name.upper()]
    path = config_path or os.path.join(CONFIG_DIR, sc["config"])
    with open(path) as f:
        raw = yaml.safe_load(f)
    raw = _merge(_merge(raw, sc.get("overrides") or {}), extra or {})
    cfg = from_dict(raw)
    c = Controller(cfg, mock=mock, realtime=realtime, speed=speed, seed=seed, serial_factory=serial_factory,
                   saanjh_enabled=sc.get("saanjh", True), armed=armed)
    c.scenario = name.upper()
    c.title = sc["title"]
    if sc.get("setup"):
        sc["setup"](c)
    return c
