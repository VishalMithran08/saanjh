"""Saanjh fused controller: hardware-format compatibility with the panel's original code, both policies on the
simulated panel, console API, publishing formats."""
import json
import os
import struct
import time
import urllib.request

import pytest

from saanjh_rig.panel.fused import (FusedRunner, Publisher, ab_day, load_replay,
                                   scenario_actions, serve)
from saanjh_rig.dispatch.panel import load_cfg
from saanjh_rig.hw.modbus import f32_regs, parse_mfm_dc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "config", "panel.yaml")


@pytest.fixture(scope="module")
def replay():
    return load_replay(load_cfg(CFG))


@pytest.fixture(scope="module")
def ab(replay):
    return ab_day(CFG, replay, "2025-08-08")


def runner(replay, policy="saanjh", start="2025-08-08 17:00", **k):
    return FusedRunner(load_cfg(CFG), policy, mock=True, replay=replay, start=start,
                       log_dir=os.path.join(ROOT, "runs", "test_fused"), **k)


# ------------------------------------------------------------------ the panel's original formats
def test_mfm_dc_decodes_like_transfer_code():
    def to_float_swapped(r1, r2):                       # verbatim from pzem_read_fixed.py
        return struct.unpack('>f', struct.pack('>HH', r2, r1))[0]
    for i, v in [(3.25, 12.41), (0.02, 11.9), (-4.5, 10.2)]:
        regs = [0, 0] + f32_regs(i, "CDAB") + f32_regs(v, "CDAB")
        got = parse_mfm_dc(regs)
        ai, av = to_float_swapped(regs[2], regs[3]), to_float_swapped(regs[4], regs[5])
        ai = 0.0 if abs(ai) < 0.05 else ai
        assert got["i"] == pytest.approx(ai) and got["v"] == pytest.approx(av)
        assert got["p"] == pytest.approx(av * ai)


def test_legacy_payload_has_legacy_mqtt_keys(replay):
    r = runner(replay)
    r.run_loop(minutes=3)
    d, tables = r.legacy_payload()
    keys = {"source", "timestamp", "dc1_voltage", "dc1_current", "dc1_power", "dc2_voltage", "dc2_current",
            "dc2_power", "ac1_voltage", "ac1_current", "ac1_power", "ac1_frequency", "ac1_power_factor",
            "ac2_voltage", "ac2_current", "ac2_power", "ac2_frequency", "ac2_power_factor",
            "relay_module_25", "relay_module_26", "relay_module_27", "relay_module_28"}
    assert keys <= set(d)
    assert set(tables) == {"pzem3_data", "pzem4_data", "dc_meter_data"}
    assert all(len(row) == 4 for row in tables.values())
    assert d["source"] == "4_phase_power_sources"


def test_datajson_keeps_transfer_keys_and_adds_saanjh(replay, tmp_path):
    r = runner(replay)
    r.run_loop(minutes=2)
    f = tmp_path / "data.json"
    pub = Publisher(load_cfg(CFG), datajson=str(f))
    d, tables = r.legacy_payload()
    pub.publish(r.snap, d, tables)
    j = json.loads(f.read_text())
    assert {"dc1", "dc2", "pzem3", "pzem4", "saanjh"} <= set(j)
    assert set(j["pzem3"]) == {"voltage", "current", "power"}
    assert j["saanjh"]["policy"] == "saanjh"


# ------------------------------------------------------------------ the A/B day
def test_ab_day_both_policies_never_parallel(ab):
    for pol in ("transfer", "saanjh"):
        assert ab["policies"][pol]["parallel_events"] == 0


def test_ab_day_saanjh_keeps_essentials_and_never_trips(ab):
    s = ab["policies"]["saanjh"]["metrics"]
    a = ab["policies"]["transfer"]["metrics"]
    assert s["critical_unmet_min"] == 0
    assert s["trips"] == 0
    assert s["essential_unmet_min"] <= 5             # only the one-poll gap of each forced transfer
    assert a["essential_unmet_min"] > 10 * max(1.0, s["essential_unmet_min"])
    assert s["energy_served_pct"] >= a["energy_served_pct"]


def test_transfer_safe_rules_do_not_chatter(replay):
    safe = ab_day(CFG, replay, "2025-08-08", transfer_variant="safe")["policies"]["transfer"]["metrics"]
    orig = ab_day(CFG, replay, "2025-08-08", transfer_variant="original")["policies"]["transfer"]["metrics"]
    assert safe["transfers"] < 30
    assert orig["transfers"] > 3 * safe["transfers"]      # the original ping-pongs between backups


# ------------------------------------------------------------------ operator actions
def test_fail_restore_and_limit_actions(replay):
    r = runner(replay)
    r.run_loop(minutes=5)
    r.actions.put(("fail", "AC2"))
    r.run_loop(minutes=2)
    assert all(o["source"] != "AC2" for o in r.snap["outputs"])
    assert next(s for s in r.snap["sources"] if s["id"] == "AC2")["forced_dead"]
    r.actions.put(("restore", "AC2"))
    r.actions.put(("limit", 0.5))
    r.run_loop(minutes=2)
    caps = {s["id"]: s["cap"] for s in r.snap["sources"]}
    assert caps["AC1"] == pytest.approx(60.0) and caps["DC1"] == pytest.approx(150.0)
    assert not next(s for s in r.snap["sources"] if s["id"] == "AC2")["forced_dead"]
    r.actions.put(("policy", "transfer"))
    r.run_loop(minutes=1)
    assert r.snap["policy"] == "transfer"


def test_scenario_relative_schedule():
    acts = scenario_actions(load_cfg(CFG), relative_to=600.4)
    assert min(acts) == 601.0                            # starts one minute from now
    assert sorted(acts)[1] - sorted(acts)[0] == pytest.approx(30.0)   # spacing kept (18:00 -> 18:30)


def test_every_relay_off_after_the_run(replay):
    r = runner(replay)
    r.run_loop(minutes=4)
    for d in r.fake.dev.values():
        if d["type"] == "relay7":
            assert not any(d["regs"])


def test_live_replay_with_fractional_minutes(replay):
    """Live runs pass fractional grid minutes; the replay must still be read (it once fell back to 230 V)."""
    r = runner(replay)
    v = r.emu.voltage("AC1", 1073.0038, 230.0)
    assert v == pytest.approx(212.6, abs=0.05)


# ------------------------------------------------------------------ console
def test_console_api(replay):
    r = runner(replay)
    srv = serve(r, 0, "127.0.0.1", ab_fn=lambda: {"policies": {}})
    port = srv.server_address[1]
    try:
        r.step(r.t0, 1.0)
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "Saanjh panel console" in html
        state = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert {"sources", "outputs", "metrics", "events", "upcoming"} <= set(state)
        font = urllib.request.urlopen(base + "/fonts/barlow-semi-condensed-latin-400-normal.woff2")
        assert font.headers["Content-Type"] == "font/woff2"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/fonts/..%2Ffused.py")
        req = urllib.request.Request(base + "/api/policy", data=json.dumps({"name": "transfer"}).encode(), method="POST")
        assert json.loads(urllib.request.urlopen(req).read())["ok"]
        bad = urllib.request.Request(base + "/api/fail", data=json.dumps({"source": "XX"}).encode(), method="POST")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(bad)
        r.step(r.t0 + 1, 1.0)
        assert r.snap["policy"] == "transfer"
    finally:
        srv.shutdown()


def test_run_loop_carries_on_and_state_matches_relays(replay):
    """A second run continues the clock, and outputs the controller thinks are fed really draw power."""
    r = runner(replay, start="2025-08-08 19:00")
    r.run_loop(minutes=5)
    assert r.snap["grid_time"] == "19:04"
    r.run_loop(minutes=5)
    assert r.snap["grid_time"] == "19:09"
    fed = [o for o in r.snap["outputs"] if o["source"]]
    assert fed and all(o["served"] > 0 for o in fed if o["demand"] > 0)


def test_load_limit_trips_transfer_but_not_saanjh(replay):
    trips = {}
    for pol in ("saanjh", "transfer"):
        r = runner(replay, policy=pol, start="2025-08-08 19:00")
        r.run_loop(minutes=5)
        r.actions.put(("limit", 0.4))
        r.run_loop(minutes=60)
        trips[pol] = r.snap["metrics"][pol]["trips"]
        assert r.snap["metrics"][pol]["minutes"] == pytest.approx(65)
    assert trips["saanjh"] == 0 and trips["transfer"] > 0


def test_terminate_signal_switches_relays_off():
    """`kill` (SIGTERM) must run the same clean exit as Ctrl+C: every relay off."""
    import signal
    import subprocess
    import sys
    p = subprocess.Popen([sys.executable, "-m", "saanjh_rig.panel.fused", "--mock", "--live", "--start", "2025-08-08 18:00"],
                         cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(4)
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=20)
    assert "all relays OFF" in out


def test_silent_meters_mean_no_supply_not_zero_load(replay):
    """Panel unpowered or RS-485 not connected: every meter is silent. Nothing may look available,
    the inverters included (they were once assumed healthy at 50 %), and no output is closed."""
    r = runner(None, start="2025-08-08 18:00")       # like --hw: voltages come from the meters only
    for d in r.fake.dev.values():                      # no meter answers
        if d["type"] != "relay7":
            d["type_saved"], d["type"] = d["type"], "silent"
    real_write = r.fake.write

    def write(data):
        if data[0] in r.fake.dev and r.fake.dev[data[0]].get("type") == "silent":
            r.fake.n += 1
            r.fake._out = b""
            return
        return real_write(data)
    r.fake.write = write
    r.plant = None
    r.run_loop(minutes=3)
    for s in r.snap["sources"]:
        assert s["v"] == 0 and s["health"] == "dead", s
    assert all(o["source"] is None for o in r.snap["outputs"])


def test_busscan_finds_the_transfer_panel():
    """The read-only scan finds every device on the simulated panel and decodes the DC meter."""
    from saanjh_rig.dispatch.panel import fake_devices
    from saanjh_rig.hw.fakebus import FakePanelSerial
    from saanjh_rig.tools.busscan import main as busscan
    cfg = load_cfg(CFG)
    devs = fake_devices(cfg)
    ser = FakePanelSerial(devs)
    found = busscan(["--from", "1", "--to", "30"], serial_obj=ser)
    assert found == [1, 2, 3, 4, 25, 26, 27, 28]
    assert all(func in (3, 4) for _, func, _ in ser.log)      # read-only: no write function codes
