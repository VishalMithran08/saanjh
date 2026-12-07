"""What a run achieved, measured the same way as the v3.1 simulations.

* blocks within budget: share of 15-minute blocks in the event window whose average DT (or phase)
  load was within the budget plus 2%;
* minutes dark: minutes a home had no supply at all (trip lockout, rotation, flat inverter);
* homes tripped, minutes capped before the window, meters still limited an hour after it;
* floor check: any limit ever applied below a home's floor (must be zero);
* curtailment and fairness: energy each home wanted versus got during the window (Jain's index);
* phase loading: peak block loading of each phase against its rating and minutes over rating.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np

from .config import Config


class Metrics:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        H = list(cfg.homes)
        self.rows: List[dict] = []
        self.dark_min = {h: 0.0 for h in H}
        self.dark_after = {h: 0.0 for h in H}
        self.dark_in_window = {h: 0.0 for h in H}
        self.capped_before = {h: 0.0 for h in H}
        self.want_wh = {h: 0.0 for h in H}
        self.got_wh = {h: 0.0 for h in H}
        self.floor_breaches = 0
        self.over_rating_min = {ph: 0.0 for ph in cfg.phases()}
        self.curt_by_phase = {ph: 0.0 for ph in cfg.phases()}
        self.blocks: Dict[str, Dict[float, list]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))

    def record(self, t: float, m: dict, households, meters_of, cloud, node, rig) -> None:
        cfg, dt = self.cfg, self.cfg.tick_min
        ev = cloud.history[-1] if cloud.history else None
        phases = cfg.phases()
        dt_load = sum(m["sources"][ph]["p"] for ph in phases)
        b = cfg.block_start(t)
        self.blocks["DT"][b][0] += dt_load
        self.blocks["DT"][b][1] += 1
        row = dict(t=t, dt_load=round(dt_load, 1))
        for ph in phases:
            p = m["sources"][ph]["p"]
            self.blocks[ph][b][0] += p
            self.blocks[ph][b][1] += 1
            row[f"p_{ph}"] = round(p, 1)
            row[f"v_{ph}"] = m["sources"][ph]["v"]
            if p > cfg.sources[ph].rating_w:
                self.over_rating_min[ph] += dt
        bud = ev["budgets"].get(b) if ev and ev["t0"] <= t < ev["t1"] else None
        row["budget_dt"] = round(bud["DT"], 1) if bud else ""
        for ph in phases:
            row[f"budget_{ph}"] = round(bud[ph], 1) if bud else ""
        in_win = bool(ev and ev["t0"] <= t < ev["t1"])
        for h, home in cfg.homes.items():
            x = m["homes"][h]
            meter = meters_of[h]
            want = households[h].demand_w(t)
            got = x["p"]
            dark = x.get("source") is None or got <= 0.0
            if dark:
                self.dark_min[h] += dt
                if ev and t >= ev["t1"]:
                    self.dark_after[h] += dt
                if in_win:
                    self.dark_in_window[h] += dt
            if in_win:
                self.want_wh[h] += want * dt / 60
                self.got_wh[h] += got * dt / 60
                self.curt_by_phase[rig.arb[h]["phase"]] += max(0.0, want - got) * dt / 60
            if meter.threshold is not None:
                if ev and t < ev["t0"]:
                    self.capped_before[h] += dt
                if meter.threshold < home.floor_w - 1e-6:
                    self.floor_breaches += 1
            row[f"p_{h}"] = round(got, 1)
            row[f"want_{h}"] = round(want, 1)
            row[f"src_{h}"] = x.get("source") or "-"
            row[f"lim_{h}"] = meter.threshold if meter.threshold is not None else ""
            row[f"state_{h}"] = ("LOCKOUT" if meter.control_state != "connected" else
                                 "ROTATED" if rig.arb[h]["rotation"] else
                                 "OFF" if x.get("source") is None else
                                 "BACKUP" if rig.arb[h]["backup"] else
                                 "WARN" if meter.indicator else "OK")
        self.rows.append(row)

    # ------------------------------------------------------------------------------------------
    def progress(self, ev: dict, t: float):
        """(blocks met, blocks finished) so far in the event window."""
        tol = self.cfg.saanjh["budget_tolerance"]
        scopes = ["DT"] if ev["kind"] == "cut" else self.cfg.phases()
        met = done = 0
        for b in sorted(ev["budgets"]):
            if b + self.cfg.block_min > t + 1e-9:
                break
            for sc in scopes:
                a = self.block_avg(sc, b)
                if a is not None:
                    done += 1
                    met += a <= ev["budgets"][b][sc] * (1 + tol)
        return met, done

    def block_avg(self, scope: str, b: float):
        s, n = self.blocks[scope].get(b, (0.0, 0))
        return s / n if n else None

    def summary(self, cloud, headend, node, topology, meters_of, truth_phase: Dict[str, str]) -> dict:
        cfg = self.cfg
        tol = cfg.saanjh["budget_tolerance"]
        out = dict(config=cfg.name)
        evs = cloud.history
        if evs:
            ev = evs[-1]
            blocks = sorted(ev["budgets"])
            scopes = ["DT"] if ev["kind"] == "cut" else cfg.phases()
            res, first = [], []
            for b in blocks:
                for sc in scopes:
                    a = self.block_avg(sc, b)
                    if a is None:
                        continue
                    ok = a <= ev["budgets"][b][sc] * (1 + tol)
                    res.append(ok)
                    if b < ev["t0"] + 60:
                        first.append(ok)
            out.update(event=ev["kind"], cut=ev.get("cut"), mode=ev["mode"],
                       notice_min=max(0.0, ev["t0"] - ev["approved_at"]),
                       blocks=len(res), blocks_within_budget=float(np.mean(res)) if res else None,
                       first_hour_within_budget=float(np.mean(first)) if first else None,
                       still_limited_after_60=ev.get("still_limited"))
        H = list(cfg.homes)
        got = np.array([self.got_wh[h] for h in H])
        want = np.array([self.want_wh[h] for h in H])
        frac = np.where(want > 0, got / np.maximum(want, 1e-9), 1.0)
        jain = float(frac.sum() ** 2 / (len(frac) * (frac ** 2).sum())) if len(frac) and (frac ** 2).sum() > 0 else None
        trips = {h: meters_of[h].trips for h in H}
        out.update(
            minutes_dark_mean=float(np.mean([self.dark_min[h] for h in H])),
            minutes_dark_by_home={h: round(self.dark_min[h], 1) for h in H},
            minutes_dark_in_window_mean=float(np.mean([self.dark_in_window[h] for h in H])),
            minutes_dark_after_event_mean=float(np.mean([self.dark_after[h] for h in H])),
            homes_tripped=float(np.mean([trips[h] > 0 for h in H])), trips=trips,
            minutes_capped_before_window_mean=float(np.mean([self.capped_before[h] for h in H])),
            floor_breaches=self.floor_breaches,
            curtailed_wh=round(float((want - got).clip(min=0).sum()), 1),
            served_fraction={h: round(float(f), 3) for h, f in zip(H, frac)}, jain_index=jain,
            node_actions=len([1 for _, msg in node.log if msg.startswith(("shift:", "battery:", "rotate:"))]),
            headend=headend.stats(),
        )
        ph_stats = {}
        for ph in cfg.phases():
            avgs = [self.block_avg(ph, b) for b in self.blocks[ph]]
            avgs = [a for a in avgs if a is not None]
            ph_stats[ph] = dict(peak_block_loading=round(max(avgs) / cfg.sources[ph].rating_w, 3) if avgs else None,
                                minutes_over_rating=self.over_rating_min[ph],
                                curtailed_wh=round(self.curt_by_phase[ph], 1))
        out["phases"] = ph_stats
        if topology.active:
            out["topology_accuracy"] = topology.accuracy(truth_phase)
            out["topology_flags"] = dict(topology.flags)
        return out
