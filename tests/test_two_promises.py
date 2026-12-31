"""The self-correcting margin keeps its guarantee whatever happens, and the planner respects floors and limits."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saanjh_ml"))
pytest.importorskip("lightgbm")
pytest.importorskip("statsmodels")
from two_promises import FREE, SelfCorrectingMargin, Transformer  # noqa: E402


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("n", [20, 90, 400])
def test_guarantee_holds_for_any_sequence(seed, n):
    """Needs that drift, jump and even react to the margin: the average miss rate never passes the bound."""
    rng = np.random.default_rng(seed)
    step, top = 0.10, 0.30                                  # a margin of 0.30 always prevents a miss
    margin = SelfCorrectingMargin(0.05, step, aim=0.04, lo=-0.10, hi=top + step)
    misses = 0
    for t in range(n):
        spiteful = min(float(margin.m) + 0.01, top)          # an adversary that asks for just a little more
        need = spiteful if rng.random() < 0.5 else rng.uniform(-0.1, top) * (t > n // 2)
        miss = need > float(margin.m)
        misses += miss
        margin.update(float(miss))
    assert misses / n <= margin.bound(n, start=0.05) + 1e-9


def test_rule_settles_at_its_aim_when_nothing_changes():
    rng = np.random.default_rng(1)
    margin = SelfCorrectingMargin(0.0, 0.05, aim=0.04)
    miss = []
    for _ in range(20000):
        m = rng.normal() > float(margin.m)
        miss.append(m)
        margin.update(float(m))
    assert np.mean(miss[2000:]) == pytest.approx(0.04, abs=0.003)


def test_one_miss_is_paid_back_by_24_successes():
    margin = SelfCorrectingMargin(0.0, 100.0, aim=0.04)
    margin.update(1.0)
    assert float(margin.m) == pytest.approx(96.0)
    for _ in range(24):
        margin.update(0.0)
    assert float(margin.m) == pytest.approx(0.0)


def test_untested_homes_keep_their_margin():
    margin = SelfCorrectingMargin(np.zeros(3), 100.0, aim=0.04)
    margin.update(np.array([1.0, 0.0, 1.0]), tested=np.array([True, True, False]))
    assert margin.m.tolist() == pytest.approx([96.0, -4.0, 0.0])


def toy(floors):
    """Ten homes that use 200-1100 W every evening, on a transformer with 2 kW of other load."""
    use = np.linspace(200.0, 1100.0, 10)
    hist = np.tile(use, (14, 12, 1))
    total = np.full(12, use.sum() / 1000.0 * 1.04 + 2.0)
    return Transformer(hist, total, total, np.asarray(floors, float), response=1.0), total


def test_level_meets_the_target_and_uses_all_of_it():
    tr, total = toy(np.full(10, 300.0))
    ev = np.arange(12)
    c = tr.level(total.mean() - 1.0, ev)
    assert tr.load(c, ev).mean() == pytest.approx(total.mean() - 1.0, abs=0.01)
    assert 300.0 < c < 1100.0


def test_no_limit_when_there_is_enough_and_floors_when_there_is_not():
    tr, total = toy(np.full(10, 300.0))
    ev = np.arange(12)
    assert tr.level(total.mean() + 0.5, ev) == FREE
    assert tr.level(0.5, ev) == 0.0                          # floors are the last word; the rest is refused
    assert tr.load(0.0, ev).mean() == pytest.approx((np.minimum(np.linspace(200, 1100, 10), 300.0).sum() / 1000.0) * 1.04 + 2.0)


def test_higher_floors_never_lower_the_load():
    ev = np.arange(12)
    loads = [toy(np.full(10, f))[0].load(0.0, ev).mean() for f in (0.0, 200.0, 400.0, 800.0)]
    assert loads == sorted(loads)
