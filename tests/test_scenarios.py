"""Whole-evening checks on the mock plant: the prototype's acceptance targets."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from saanjh_rig.config import hm  # noqa: E402
from saanjh_rig.scenarios import build  # noqa: E402

SEEDS = range(1, 9)


def run(name, seed, **kw):
    c = build(name, seed=seed, **kw)
    c.run()
    return c, c.summary()


def test_s2_blocks_within_budget_and_floors():
    """Target: at least 95% of blocks within budget at a 20% cut with 10-45 min latency, 92% delivery."""
    res = [run("S2", s)[1] for s in SEEDS]
    assert np.mean([r["blocks_within_budget"] for r in res]) >= 0.95
    assert all(r["floor_breaches"] == 0 for r in res)


def test_warning_only_never_trips():
    for s in SEEDS:
        _, r = run("S2W", s)
        assert r["homes_tripped"] == 0


def test_s3_lost_lift_fails_to_floor():
    """Target: no home below its floor after a lost lift command."""
    for s in SEEDS:
        c, r = run("S3", s)
        h2 = c.meter_of["H2"]
        lifts = [x for x in c.headend.log if x["meter"] == h2.id and x["kind"] == "lift"]
        assert sum(x["forced_drop"] for x in lifts) >= 5
        assert r["still_limited_after_60"] == ["H2"]
        assert r["floor_breaches"] == 0
        # H2 kept power through the window and after it, with a limit never below its floor
        assert c.metrics.dark_after["H2"] == 0
        assert all(e[3] is None or e[3] >= c.cfg.homes["H2"].floor_w for e in h2.events if e[1] == "applied")


def test_no_notice_first_hour_uses_the_node():
    acts = []
    for s in SEEDS:
        c, r = run("S4", s)
        acts.append(r["node_actions"])
        assert r["floor_breaches"] == 0
    assert np.mean(acts) > 0


def test_phase_blind_cuts_the_healthy_phase():
    aware = np.mean([run("S5A", s)[1]["phases"]["Y"]["curtailed_wh"] for s in SEEDS])
    blind = np.mean([run("S5B", s)[1]["phases"]["Y"]["curtailed_wh"] for s in SEEDS])
    assert blind > aware + 5


def test_topology_learner_finds_unrecorded_move():
    for s in SEEDS:
        c, r = run("S7", s)
        flagged = [t for t, msg in c.topology.log if "H3 looks like phase B" in msg]
        assert flagged and hm("18:20") < flagged[0] <= hm("19:10")
        assert c.cloud.map["H3"] == "B"


def test_rotation_baseline_is_dark():
    _, r = run("S6", 1)
    assert r["minutes_dark_mean"] >= 30


def test_mock_run_never_parallels_sources():
    """The plant raises ShortCircuit if two of a home's source contactors were ever closed together."""
    for name in ("S2", "S4", "S5", "S7"):
        c, _ = run(name, 2)
        state = {}
        for _, ch, on in c.rig.relays.history:
            state[ch] = on
            for h, home in c.cfg.homes.items():
                assert sum(state.get(k, False) for k in home.supply.values()) <= 1
