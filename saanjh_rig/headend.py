"""AMISP head-end mock: Indian AMI command delivery, late and lossy.

Each write is delivered with probability `delivery` (0.92 by default) after a latency drawn from
`latency_min` (10-45 grid minutes), the range Saanjh v3.1 was designed against. A delivered
command is applied by the meter and confirmed back after 0-2 minutes; a lost one simply never
confirms, so the scheduler retries. Every transmission gets a fresh per-meter sequence number;
retries of the same intent share an intent id, which is what a confirmation reports.

`drop_next(meter, kind)` makes the next transmission of that kind to that meter vanish, and
`go_offline(meter, t0, t1)` loses everything sent to a meter in a time window; the demo uses the
latter to cut Home 2's meter off just as the lift goes out.
"""
from __future__ import annotations

import heapq
import itertools
from typing import Dict, List, Optional

import numpy as np


class HeadEnd:
    def __init__(self, cfg_headend: dict, meters: Dict[str, object], rng: np.random.Generator):
        self.lat = cfg_headend["latency_min"]
        self.p = float(cfg_headend["delivery"])
        self.conf_lat = cfg_headend["confirm_min"]
        self.meters = meters
        self.rng = rng
        self.seq = {m: 0 for m in meters}
        self.queue: List[tuple] = []
        self._tie = itertools.count()
        self.confirmations: List[dict] = []
        self.drops: Dict[tuple, int] = {}
        self.offline: List[tuple] = []
        self.log: List[dict] = []

    def drop_next(self, meter: str, kind: str, n: int = 1) -> None:
        self.drops[(meter, kind)] = self.drops.get((meter, kind), 0) + n

    def go_offline(self, meter: str, t0: float, t1: float) -> None:
        """The meter's link is down in [t0, t1): every command sent to it then is lost."""
        self.offline.append((meter, t0, t1))

    def send(self, t: float, meter: str, cmd: dict) -> int:
        self.seq[meter] += 1
        c = dict(cmd, seq=self.seq[meter])
        forced = self.drops.get((meter, c["kind"]), 0) > 0
        if forced:
            self.drops[(meter, c["kind"])] -= 1
        if any(m == meter and a <= t < b for m, a, b in self.offline):
            forced = True
        delivered = (not forced) and self.rng.random() < self.p
        lat = float(self.rng.uniform(*self.lat))
        rec = dict(t_sent=t, meter=meter, kind=c["kind"], seq=c["seq"], intent=c.get("intent"),
                   delivered=delivered, forced_drop=forced, t_deliver=(t + lat) if delivered else None)
        self.log.append(rec)
        if delivered:
            heapq.heappush(self.queue, (t + lat, next(self._tie), meter, c, rec))
        return c["seq"]

    def step(self, t: float) -> None:
        while self.queue and self.queue[0][0] <= t + 1e-9:
            _, _, meter, c, rec = heapq.heappop(self.queue)
            applied = self.meters[meter].apply(t, c)
            rec["applied"] = applied
            if applied:
                self.confirmations.append(dict(t=t + float(self.rng.uniform(*self.conf_lat)), meter=meter,
                                               intent=c.get("intent"), kind=c["kind"], seq=c["seq"]))

    def poll(self, t: float) -> List[dict]:
        due = [c for c in self.confirmations if c["t"] <= t + 1e-9]
        self.confirmations = [c for c in self.confirmations if c["t"] > t + 1e-9]
        return due

    def stats(self) -> dict:
        n = len(self.log)
        d = [r for r in self.log if r["delivered"]]
        lat = [r["t_deliver"] - r["t_sent"] for r in d]
        return dict(sent=n, delivered=len(d), lost=n - len(d), forced_drops=sum(r["forced_drop"] for r in self.log),
                    latency_mean=float(np.mean(lat)) if lat else None,
                    latency_max=float(np.max(lat)) if lat else None)
