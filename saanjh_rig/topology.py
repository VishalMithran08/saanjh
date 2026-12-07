"""Topology learner: which phase is each home really on? (v3.1, section 4.3)

A home's voltage is its phase voltage at the DT minus the drop on its line, so for every candidate
phase p the learner fits

    v_home = a + b * v_p + c * i_p

on recent samples (DT-meter per-phase voltage and current, home meter voltage) and keeps the phase
with the best fit (R^2). When the best phase differs from the DISCOM's recorded map, with a clear
margin over the recorded phase, the home is flagged. In the field the samples are 15- or 30-minute
block profiles over 7-28 days; on the compressed bench they are one-minute readings over the last
30 minutes, which is the same regression on faster data. The learner never looks at contactor
states: it must infer a lineman's move from voltages alone.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

import numpy as np

from .config import Config, hm_str


def r2(y: np.ndarray, X: np.ndarray) -> float:
    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    ss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum(res ** 2)) / ss if ss > 1e-9 else 0.0


class TopologyLearner:
    def __init__(self, cfg: Config, window: int = 30, every: float = 5.0, margin: float = 0.10):
        self.cfg = cfg
        self.phases = cfg.phases()
        self.window = window
        self.every = every
        self.margin = margin
        self.buf = {h: deque(maxlen=window) for h in cfg.homes}
        self.result: Dict[str, dict] = {}
        self.last = -1e9
        self.log: List[tuple] = []
        self.flags: Dict[str, str] = {}

    @property
    def active(self) -> bool:
        return len(self.phases) >= 2

    def observe(self, t: float, m: dict, recorded: Dict[str, str]) -> None:
        if not self.active:
            return
        src = m["sources"]
        for h, x in m["homes"].items():
            if x["v"] > 50 and all(src[p]["v"] > 50 for p in self.phases):
                row = [x["v"]] + [src[p]["v"] for p in self.phases] + [src[p]["i"] for p in self.phases]
                self.buf[h].append(row)
        if t - self.last >= self.every:
            self.last = t
            self._fit(t, recorded)

    def _fit(self, t: float, recorded: Dict[str, str]) -> None:
        P = len(self.phases)
        for h, b in self.buf.items():
            if len(b) < self.window // 2:
                continue
            a = np.array(b)
            y = a[:, 0]
            scores = {}
            for k, p in enumerate(self.phases):
                X = np.column_stack([a[:, 1 + k], a[:, 1 + P + k]])
                scores[p] = r2(y, X)
            best = max(scores, key=scores.get)
            rec = recorded[h]
            confident = scores[best] - max([v for q, v in scores.items() if q != best] or [0]) >= self.margin
            flagged = confident and best != rec and scores[best] - scores[rec] >= self.margin
            self.result[h] = dict(phase=best if confident else None, r2=scores, recorded=rec, flagged=flagged)
            if flagged and self.flags.get(h) != best:
                self.flags[h] = best
                self.log.append((t, f"topology learner: {h} looks like phase {best}, map says {rec} "
                                    f"(R2 {scores[best]:.2f} vs {scores[rec]:.2f})"))
            if not flagged and h in self.flags and best == rec:
                del self.flags[h]
                self.log.append((t, f"topology learner: {h} confirmed on phase {rec}"))

    def accuracy(self, truth: Dict[str, str]) -> Optional[float]:
        got = [h for h in truth if h in self.result and self.result[h]["phase"] is not None]
        if not got:
            return None
        return sum(self.result[h]["phase"] == truth[h] for h in got) / len(got)
