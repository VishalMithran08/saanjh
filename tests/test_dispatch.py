"""v3.2: dispatcher, Modbus relay driver, MFM 14DC decoding, twin and simulated panel."""
import os

import numpy as np
import pandas as pd
import pytest

from saanjh_rig.dispatch.core import (Circuit, Dispatcher, Output, Source, SourceHealth, allocate_on_source,
                                      transfer_sequence, water_fill)
from saanjh_rig.hw.fakebus import FakePanelSerial
from saanjh_rig.hw.modbus import ModbusRTU, f32, f32_regs, parse_mfm14dc
from saanjh_rig.hw.relays import InterlockError, RelayBank

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def out(oid, cls="residential", ess=100, comfort=200, heavy=500, cur=None, allowed=("R", "Y", "B", "BAT")):
    return Output(id=oid, cls=cls, allowed=list(allowed), current=cur,
                  circuits=[Circuit("essential", "essential", ess), Circuit("comfort", "comfort", comfort),
                            Circuit("heavy", "heavy", heavy)])


def srcs(vr=230, vy=230, vb=230, cap=3000, soc=0.8):
    return {"R": Source("R", "phase", vr, cap), "Y": Source("Y", "phase", vy, cap),
            "B": Source("B", "phase", vb, cap), "BAT": Source("BAT", "inverter", 230, 1500, soc=soc)}


# ---------------------------------------------------------------- load layer
def test_water_fill_matches_formula():
    d = np.array([800, 300, 1200.0]); f = np.array([100, 100, 100.0])
    x = water_fill(d, f, 1500)
    assert x.sum() == pytest.approx(1500, abs=1)
    assert x[1] == pytest.approx(300)                      # small demand untouched
    assert x[0] == pytest.approx(x[2], abs=1)              # same cap above the floors


def test_floors_never_broken_when_they_fit():
    os_ = [out("a", ess=150), out("b", ess=150), out("c", ess=150)]
    on, caps, served, _ = allocate_on_source(os_, 600)
    for o in os_:
        assert on[o.id]["essential"]
    assert sum(served.values()) <= 600 + 1e-6


def test_critical_keeps_everything_while_others_are_capped():
    crit = out("h", cls="critical", ess=200, comfort=300, heavy=600)
    res = out("r", ess=100, comfort=200, heavy=500)
    on, caps, served, _ = allocate_on_source([crit, res], 1400)
    assert served["h"] == pytest.approx(1100)
    assert on["r"]["essential"] and not on["r"]["heavy"]


def test_essentials_rotate_when_even_they_do_not_fit():
    os_ = [out(x, ess=300, comfort=0, heavy=0) for x in "abc"]
    os_[0].dark_min_acc = 50                                # a was dark before: others go first
    on, caps, served, notes = allocate_on_source(os_, 650)
    assert not on["a"]["essential"] and on["b"]["essential"] and on["c"]["essential"]


# ---------------------------------------------------------------- source layer
def test_health_needs_confirm_and_restore():
    h = SourceHealth(confirm_min=10, restore_min=20)
    assert h.update(200, 5) == "good" or h.state == "good"   # one short dip is not acted on
    assert h.update(200, 10) == "poor"
    assert h.update(230, 10) == "poor"                       # probation
    assert h.update(230, 10) == "good"
    assert h.update(50, 1) == "dead"
    assert h.update(280, 1) == "overvolt"


def test_moves_load_off_a_sagging_phase():
    d = Dispatcher(["R", "Y", "B", "BAT"], confirm_min=0)
    outs = [out("o1", cur="R"), out("o2", cur="Y")]
    p = d.plan(srcs(vr=200), outs, 10)
    assert p.assign["o1"] != "R"


def test_shed_then_transfer_on_phase_loss():
    d = Dispatcher(["R", "Y", "B", "BAT"])
    outs = [out("o1", cur="R", ess=100, comfort=300, heavy=1200), out("o2", cur="Y", heavy=1500),
            out("o3", cur="B", heavy=1500)]
    s = srcs(vr=0, cap=2000)
    p = d.plan(s, outs, 10)
    assert p.assign["o1"] in ("Y", "B", "BAT")
    load = {k: 0.0 for k in s}
    for o in outs:
        load[p.assign[o.id]] += p.served_w[o.id]
    for k, v in load.items():
        assert v <= s[k].cap_w + 1e-6                       # nothing overloaded
    steps = transfer_sequence({o.id: o.current for o in outs}, p,
                              {o.id: {c.name: True for c in o.circuits} for o in outs})
    kinds = [x[0] for x in steps]
    if "transfer" in kinds and "circuit_off" in kinds:
        assert max(i for i, k in enumerate(kinds) if k == "circuit_off") < kinds.index("transfer")


def test_battery_reserve_is_kept_for_non_critical():
    d = Dispatcher(["R", "Y", "B", "BAT"], confirm_min=0)
    outs = [out("o1", cur="R")]
    p = d.plan(srcs(vr=212, soc=0.3), outs, 10)             # degraded grid, battery below reserve
    assert p.assign["o1"] != "BAT"


# ---------------------------------------------------------------- hardware drivers
def test_mfm14dc_float_orders():
    for order in ("ABCD", "CDAB", "BADC", "DCBA"):
        r = f32_regs(12.34, order)
        assert f32(r[0], r[1], order) == pytest.approx(12.34, rel=1e-6)
    regs = f32_regs(12.5) + f32_regs(-3.0) + f32_regs(-37.5)
    assert parse_mfm14dc(regs) == {"v": 12.5, "i": -3.0, "p": -37.5}


def test_modbus_relay_module_and_interlock():
    fake = FakePanelSerial({26: {"type": "relay7", "regs": [0] * 16}})
    bus = ModbusRTU("fake", serial_obj=fake)
    bank = RelayBank({"banks": {"m": {"driver": "modbus_relay", "slave": 26, "verify": True,
                                      "pins": {"O1.AC1": 1, "O1.AC2": 2, "O1.comfort": 5}}}}, mock=False, modbus=bus)
    bank.add_exclusive_group("supply:O1", ["O1.AC1", "O1.AC2"])
    bank.on("O1.AC1")
    assert fake.relay(26, 1) and not fake.relay(26, 2)
    assert fake.dev[26]["regs"][3] == 1                       # relay 1 -> register 3 (datasheet: 3-9)
    with pytest.raises(InterlockError):
        bank.on("O1.AC2")
    bank.all_off()
    assert not any(fake.dev[26]["regs"])


# ---------------------------------------------------------------- twin and panel
@pytest.fixture(scope="module")
def two_weeks():
    v = pd.read_csv(os.path.join(ROOT, "data", "phase_voltage_ist.csv"), index_col=0, parse_dates=True)
    return v.loc["2025-05-01":"2025-05-14"]


def test_twin_runs_and_saanjh_beats_ats_on_voltage(two_weeks):
    from saanjh_rig.dispatch import twin
    cfg = twin.TwinConfig()
    a = twin.run(two_weeks, twin.ExistingATS(cfg), cfg)
    s = twin.run(two_weeks, twin.Saanjh(cfg), cfg)
    assert s["energy_in_band6_pct"] > a["energy_in_band6_pct"]
    assert s["protection_trips_total"] == 0
    assert s["exposures_over_270V"] == 0


def test_mock_panel_never_parallels_and_keeps_essentials():
    from saanjh_rig.dispatch.panel import PanelRunner, load_cfg, parse_limits, parse_stress
    cfg = load_cfg(os.path.join(ROOT, "config", "panel_crossbar.yaml"))
    v = pd.read_csv(os.path.join(ROOT, "data", "phase_voltage_ist.csv"), index_col=0, parse_dates=True).ffill()
    r = PanelRunner(cfg, "saanjh", mock=True, replay=v, start="2025-08-08 00:00",
                    stress=parse_stress(["AC2:18:50-19:40"]), limits=parse_limits(["18:30-21:30:0.6"]),
                    log_dir="runs/test_panel").run(1440)
    assert r["parallel_events"] == 0
    assert r["essential_unmet_min"] == 0
    assert r["trips_total"] == 0
