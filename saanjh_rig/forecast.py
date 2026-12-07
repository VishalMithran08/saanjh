"""Day-ahead demand forecast for the bench.

On the bench, households follow random schedules drawn from known ranges, so the honest
"forecast" is the distribution of those schedules: we draw 200 evenings (with seeds different from
the one being run) and take, per home and per 15-minute block, the mean and the planning quantile
(70th percentile, as in v3.1's meter loop). In the field this module is replaced by the v3 LightGBM
quantile forecaster with conformal bands; the interface (mean and quantile per block) is the same.
"""
from __future__ import annotations

import zlib
from typing import Dict, List

import numpy as np

from .config import Config
from .households import Household


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


class Forecast:
    def __init__(self, cfg: Config, seed: int):
        s = cfg.saanjh
        self.cfg = cfg
        self.blocks: List[float] = cfg.blocks(cfg.t_start, cfg.t_end)
        nb, bm = len(self.blocks), cfg.block_min
        draws = int(s["forecast_draws"])
        q = float(s["plan_quantile"])
        self.samples: Dict[str, np.ndarray] = {}
        self.samples_ex: Dict[str, np.ndarray] = {}
        for h, home in cfg.homes.items():
            arr = np.zeros((draws, nb))
            rung = np.zeros((draws, nb))
            for k in range(draws):
                hh = Household(home, np.random.default_rng([seed, 7919, k, zlib.crc32(h.encode())]), s)
                arr[k, :] = home.circuits["essential"].w
                for name, (a0, a1) in hh.sched.items():
                    c = home.circuits[name]
                    for j, b0 in enumerate(self.blocks):
                        ov = _overlap(a0, a1, b0, b0 + bm)
                        if ov > 0:
                            arr[k, j] += c.w * ov / bm
                            if c.kind == "ev" and c.opted_in:
                                rung[k, j] += c.w * ov / bm
            self.samples[h] = arr
            self.samples_ex[h] = arr - rung
        self.mean = {h: a.mean(0) for h, a in self.samples.items()}
        self.plan = {h: np.quantile(a, q, axis=0) for h, a in self.samples.items()}
        self.mean_ex = {h: a.mean(0) for h, a in self.samples_ex.items()}
        self.plan_ex = {h: np.quantile(a, q, axis=0) for h, a in self.samples_ex.items()}
        crit = cfg.critical or {}
        self.crit_w = float(crit.get("w", 0.0))
        self.crit_src = crit.get("source")

    def index(self, t: float) -> int:
        j = int((t - self.cfg.t_start) // self.cfg.block_min)
        return min(max(j, 0), len(self.blocks) - 1)

    def home_mean(self, h: str, t: float) -> float:
        return float(self.mean[h][self.index(t)])

    def home_plan(self, h: str, t: float, rung_held: bool = False) -> float:
        src = self.plan_ex if rung_held else self.plan
        return float(src[h][self.index(t)])

    def group_mean(self, homes, t: float, phase: str = None, rung_held: bool = False) -> float:
        """Expected load of a group of homes plus the critical load if it sits on that phase/DT."""
        j = self.index(t)
        src = self.mean_ex if rung_held else self.mean
        tot = sum(float(src[h][j]) for h in homes)
        if self.crit_w and (phase is None or phase == self.crit_src):
            tot += self.crit_w
        return tot
