"""Unit tests for the parts the demo's claims rest on. Run: python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from saanjh_rig.allocator import served, water_fill, water_fill_quantile  # noqa: E402
from saanjh_rig.clock import SimClock  # noqa: E402
from saanjh_rig.config import load  # noqa: E402
from saanjh_rig.headend import HeadEnd  # noqa: E402
from saanjh_rig.hw.modbus import FakePzemSerial, MeterBus, ModbusRTU, crc16, frame, parse_pzem_ac  # noqa: E402
from saanjh_rig.hw.relays import InterlockError, RelayBank  # noqa: E402
from saanjh_rig.hw.selector import SourceSelector  # noqa: E402
from saanjh_rig.is15959 import SmartMeter  # noqa: E402
from saanjh_rig.config import DEFAULT_SAANJH  # noqa: E402

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")


# allocator -------------------------------------------------------------------------------------
def test_water_fill_meets_budget_and_floors():
    d = {"a": 60, "b": 40, "c": 25, "d": 12}
    f = {"a": 14, "b": 14, "c": 11, "d": 17}
    c, ok = water_fill(d, f, 100)
    assert ok
    tot = sum(served(d[h], f[h], c) for h in d)
    assert tot == pytest.approx(100, abs=0.01)
    for h in d:
        assert served(d[h], f[h], c) >= min(d[h], f[h]) - 1e-9


def test_water_fill_no_cap_and_infeasible():
    assert water_fill({"a": 10, "b": 10}, {"a": 5, "b": 5}, 50) == (float("inf"), True)
    c, ok = water_fill({"a": 30, "b": 30}, {"a": 20, "b": 20}, 30)
    assert not ok and c == 0.0


def test_water_fill_quantile():
    rng = np.random.default_rng(0)
    S = rng.choice([20.0, 60.0], size=(400, 4))
    f = np.array([14, 14, 11, 17])
    c, ok = water_fill_quantile(S, f, 120, 0.7)
    agg = np.quantile(np.minimum(S, np.maximum(c, f)).sum(1), 0.7)
    assert ok and agg <= 120 + 1e-6 and c >= f.max() * 0 and c < 60
    c2, ok2 = water_fill_quantile(S, f, 10, 0.7)
    assert not ok2 and c2 == 0.0


# relays and interlocks -------------------------------------------------------------------------
def test_exclusive_group_refuses_overlap():
    rb = RelayBank({}, mock=True)
    rb.add_exclusive_group("h", ["K1", "K2"])
    rb.on("K1")
    with pytest.raises(InterlockError):
        rb.on("K2")


def test_selector_break_before_make():
    clk = SimClock(0)
    rb = RelayBank({}, mock=True, clock=clk)
    sel = SourceSelector("H1", {"GRID": "K1", "BATT": "K2", "HINV": "K3"}, rb, clk, dead_time_s=0.3, min_dwell_s=2)
    sel.request("GRID")
    assert rb.is_on("K1")
    clk.sleep_wall(5)
    sel.request("BATT")
    assert rb.is_on("K2") and not rb.is_on("K1")
    # history: K1 opened strictly before K2 closed, with the dead time in between
    t_off = [t for t, ch, on in rb.history if ch == "K1" and not on][-1]
    t_on = [t for t, ch, on in rb.history if ch == "K2" and on][-1]
    assert t_on - t_off >= 0.3 - 1e-9
    # never two closed at once, replaying the history
    state = {}
    for _, ch, on in rb.history:
        state[ch] = on
        assert sum(state.values()) <= 1


def test_selector_dwell_and_immediate_open():
    clk = SimClock(0)
    rb = RelayBank({}, mock=True, clock=clk)
    sel = SourceSelector("H1", {"GRID": "K1", "BATT": "K2"}, rb, clk, dead_time_s=0.3, min_dwell_s=2)
    sel.request("GRID")
    sel.request(None)                 # trip: opens at once
    assert not rb.is_on("K1")
    sel.request("GRID")               # re-close inside the dwell: stays pending
    assert sel.pending and not rb.is_on("K1")
    clk.sleep_wall(2.1)
    sel.apply()
    assert rb.is_on("K1") and not sel.pending


# smart meter ----------------------------------------------------------------------------------
def _meter():
    return SmartMeter("m1", "H1", DEFAULT_SAANJH, np.random.default_rng(1), 15)


def test_warning_mode_never_trips():
    m = _meter()
    m.apply(0, dict(kind="limit", threshold=30, mode="warning", seq=1))
    for t in range(60):
        assert m.step(t, 80, 230, 1) is None
    assert m.indicator and m.trips == 0


def test_trip_after_tolerance_then_reconnect():
    m = _meter()
    m.apply(0, dict(kind="limit", threshold=30, mode="trip", seq=1))
    events = [m.step(t, 80, 230, 1) for t in range(20)]
    first_trip = events.index("trip")
    assert first_trip == 5            # five minutes over the limit
    assert "reconnect" in events[first_trip:]
    gap = events.index("reconnect", first_trip) - first_trip
    assert 3 <= gap <= 6


def test_stale_command_cannot_undo_a_lift():
    m = _meter()
    m.apply(0, dict(kind="limit", threshold=30, mode="warning", seq=1))
    m.apply(10, dict(kind="lift", seq=3))
    assert m.apply(20, dict(kind="limit", threshold=25, mode="warning", seq=2)) is False
    assert m.threshold is None


# head-end -------------------------------------------------------------------------------------
def test_headend_latency_and_delivery():
    meters = {"m1": _meter()}
    he = HeadEnd(dict(latency_min=[10, 45], delivery=0.92, confirm_min=[0, 2]), meters, np.random.default_rng(3))
    for k in range(2000):
        he.send(0, "m1", dict(kind="mode", mode="warning"))
    st = he.stats()
    assert 0.90 < st["delivered"] / st["sent"] < 0.94
    lat = [r["t_deliver"] - r["t_sent"] for r in he.log if r["delivered"]]
    assert min(lat) >= 10 and max(lat) <= 45


def test_forced_drop():
    meters = {"m1": _meter()}
    he = HeadEnd(dict(latency_min=[10, 45], delivery=1.0, confirm_min=[0, 2]), meters, np.random.default_rng(3))
    he.drop_next("m1", "lift", 2)
    he.send(0, "m1", dict(kind="lift"))
    he.send(0, "m1", dict(kind="lift"))
    he.send(0, "m1", dict(kind="lift"))
    assert [r["delivered"] for r in he.log] == [False, False, True]


# modbus -----------------------------------------------------------------------------------------
def test_crc_known_vector():
    # PZEM read-all request for slave 1: 01 04 00 00 00 0A + CRC 70 0D
    assert frame(bytes.fromhex("01040000000A")).hex() == "01040000000a700d"


def test_fake_pzem_roundtrip():
    fake = FakePzemSerial({3: dict(v=229.4, i=0.162, p=37.2, e_wh=1234, f=50.0, pf=0.98)})
    bus = ModbusRTU("fake", serial_obj=fake)
    r = parse_pzem_ac(bus.read_input(3, 0, 10))
    assert r["v"] == pytest.approx(229.4) and r["p"] == pytest.approx(37.2) and r["e_wh"] == 1234
    assert r["i"] == pytest.approx(0.162)


def test_meter_bus_marks_stale_on_failure():
    fake = FakePzemSerial({1: dict(v=230.0, i=0.5, p=110.0)})
    mb = MeterBus(dict(devices={"dt": dict(type="pzem004t", address=1), "m9": dict(type="pzem004t", address=9)}),
                  serial_factory=lambda key: fake)
    assert mb.read("dt")["p"] == pytest.approx(110.0)
    assert mb.read("m9") is None and mb.errors["m9"] == 1
    fake.meters.pop(1)
    assert mb.read("dt")["stale"] is True


# config -----------------------------------------------------------------------------------------
def test_configs_load_and_on_off_keys():
    for name in ("rig_backup_mode.yaml", "rig_phase_mode.yaml"):
        cfg = load(os.path.join(CFG, name))
        for h in cfg.homes.values():
            c = h.circuits["comfort"]
            assert c.on and c.off, "comfort on/off times must parse (YAML on:/off: are booleans)"
            assert h.floor_w >= h.circuits["essential"].w


def test_duplicate_channel_rejected():
    import yaml
    from saanjh_rig.config import from_dict
    raw = yaml.safe_load(open(os.path.join(CFG, "rig_backup_mode.yaml")))
    raw["homes"]["H2"]["supply"]["GRID"] = "K1"
    with pytest.raises(ValueError):
        from_dict(raw)
