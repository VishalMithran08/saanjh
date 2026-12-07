"""Saanjh cloud: policy guard, allocator and the v3.1 meter-loop scheduler.

Timeline of a declared cut X on window [t0, t1) (v3.1, "fit for IS 15959 meters and slow AMI"):

* declaration by one operator, approval by a second (two-person rule);
* trip mode only if X is deeper than the warning-only depth AND Stage B is approved; otherwise
  meters only warn;
* budgets per 15-minute block: B = (1 - X) x forecast, split over phases by forecast share and
  capped at each phase's rating;
* limits max(c, f_i) are planned at the 70th-percentile demand and sent `send_ahead_min` (60)
  before t0, re-sent every `retry_min` (15) until confirmed;
* one correction every `correction_min` (45) from the Node's own block measurement of the DT:
  tighten by the full overshoot, relax only beyond a dead band, by half, and never by more than half
  the cut (a bench has only a few homes, so one appliance is a large share of the budget and a
  symmetric loop would oscillate);
* limits are lifted `lift_early_min` (30) before t1 and the lift is retried until confirmed; a meter
  that never hears the lift keeps a limit that is never below its floor (fail to floor);
* an audit at t1 + 60 lists meters still limited.

DT protection (no cut declared): when a phase is forecast above its rating, homes on that phase
alone are limited (phase-aware) - or, for comparison, every home on the DT (phase-blind) - and the
console suggests which home a lineman should move to rebalance the phases.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .allocator import water_fill, water_fill_quantile
from .config import Config, hm_str


class Cloud:
    def __init__(self, cfg: Config, forecast, headend, meter_of: Dict[str, str]):
        self.cfg = cfg
        self.s = cfg.saanjh
        self.fc = forecast
        self.he = headend
        self.meter_of = meter_of
        self.map = {h: home.phase for h, home in cfg.homes.items()}  # the DISCOM's recorded phase map
        self.floors = {h: home.floor_w for h, home in cfg.homes.items()}
        self.rung_homes = {h for h, home in cfg.homes.items() if any(c.kind == "ev" and c.opted_in for c in home.circuits.values())}
        self.pending: Optional[dict] = None
        self.event: Optional[dict] = None
        self.history: List[dict] = []
        self.intent: Dict[str, Optional[dict]] = {h: None for h in cfg.homes}
        self._iid = 0
        self.log: List[tuple] = []
        self.advice: List[dict] = []
        self.dark_min: Dict[str, float] = {h: 0.0 for h in cfg.homes}
        self.ceiling_flagged: set = set()
        self.limit_active_since: Dict[str, Optional[float]] = {h: None for h in cfg.homes}
        self.infeasible: List[tuple] = []

    # operator actions ---------------------------------------------------------------------
    def say(self, t: float, msg: str) -> None:
        self.log.append((t, msg))

    def declare(self, t: float, cut: float, start: float, end: float, by: str) -> None:
        self.pending = dict(kind="cut", cut=float(cut), t0=float(start), t1=float(end), declared_by=by, declared_at=t)
        self.say(t, f"cut of {cut:.0%} declared for {hm_str(start)}-{hm_str(end)} by {by}; awaiting second approval")

    def approve(self, t: float, by: str) -> bool:
        p = self.pending
        if not p:
            return False
        if by == p["declared_by"]:
            self.say(t, f"approval refused: {by} declared it; a second person must approve")
            return False
        self.pending = None
        self._activate(t, p, approved_by=by)
        return True

    def kill(self, t: float, by: str = "operator") -> None:
        if self.event and not self.event["lift_sent"]:
            self.say(t, f"kill switch by {by}: lifting all limits now")
            self._lift_all(t)
            self.event["t1"] = min(self.event["t1"], t)

    def lineman_moved(self, t: float, h: str, phase: str) -> None:
        old = self.map[h]
        self.map[h] = phase
        self.say(t, f"lineman reports {h} moved {old} -> {phase}; phase map updated")
        self.advice = [a for a in self.advice if a["home"] != h]
        if self.event and not self.event["lift_sent"] and t >= self.event["send_at"]:
            self._plan_and_send(t, reason="phase map changed")

    # event setup ---------------------------------------------------------------------------
    def _activate(self, t: float, p: dict, approved_by: str = "policy") -> None:
        s, cfg = self.s, self.cfg
        if p["kind"] == "cut":
            trip = p["cut"] > s["warning_depth"] + 1e-9 and bool(s["stage_b_approved"])
            mode = "trip" if trip else "warning"
        else:
            mode = "warning"
        ev = dict(p, approved_by=approved_by, approved_at=t, mode=mode,
                  send_at=max(t, p["t0"] - s["send_ahead_min"]), next_corr=max(t, p["t0"]) + cfg.block_min,
                  lift_at=p["t1"] - s["lift_early_min"], lift_sent=False, audit_at=p["t1"] + 60, audited=False,
                  delta={ph: 0.0 for ph in cfg.phases()}, c={}, plan_sent=False, budgets={})
        for b in cfg.blocks(p["t0"], p["t1"]):
            ev["budgets"][b] = self._budgets(ev, b)
        self.event = ev
        self.history.append(ev)
        notice = p["t0"] - t
        who = approved_by if approved_by.startswith("pre-approved") else f"approved by {approved_by}"
        self.say(t, f"{p['kind']} active ({who}): mode {mode}, notice {max(0, notice):.0f} min, "
                    f"limits go out at {hm_str(ev['send_at'])}")

    def _budgets(self, ev: dict, b: float) -> Dict[str, float]:
        cfg = self.cfg
        phases = cfg.phases()
        homes_on = {ph: [h for h in cfg.homes if self.map[h] == ph] for ph in phases}
        if ev["kind"] == "cut":
            f_dt = self.fc.group_mean(list(cfg.homes), b)
            out = {"DT": (1 - ev["cut"]) * f_dt}
            for ph in phases:
                f_p = self.fc.group_mean(homes_on[ph], b, phase=ph)
                bp = out["DT"] * f_p / max(f_dt, 1e-9)
                if cfg.node["protect_phases"]:
                    bp = min(bp, cfg.sources[ph].rating_w)
                out[ph] = bp
        else:
            out = {ph: cfg.sources[ph].rating_w for ph in phases}
            out["DT"] = sum(out.values())
        return out

    def budgets_now(self, t: float) -> Optional[Dict[str, float]]:
        """True budgets for the current block (what the Node holds the DT to)."""
        ev = self.event
        if ev and ev["t0"] <= t < ev["t1"]:
            b = self.cfg.block_start(t)
            return ev["budgets"].get(b) or self._budgets(ev, b)
        if self.cfg.node["protect_phases"]:
            out = {ph: self.cfg.sources[ph].rating_w for ph in self.cfg.phases()}
            out["DT"] = sum(out.values())
            return out
        return None

    # planning --------------------------------------------------------------------------------
    def _plan(self, t: float) -> Dict[str, float]:
        """Cap level c per phase for the blocks these limits can be in force (inf = no cap needed).

        Limits written now arrive within the worst head-end latency and are revised at the next
        correction, so they must hold for blocks from now (or t0) to now + correction + latency.
        """
        ev, cfg, s = self.event, self.cfg, self.s
        start = max(t, ev["t0"])
        horizon = start + s["correction_min"] + max(cfg.headend["latency_min"])
        blocks = [b for b in cfg.blocks(cfg.block_start(start), min(ev["t1"], horizon)) if b + cfg.block_min > start]
        crit = cfg.critical or {}
        c = {}
        self.infeasible = []
        for ph in cfg.phases():
            homes = [h for h in cfg.homes if self.map[h] == ph]
            if not homes:
                c[ph] = float("inf")
                continue
            floors = np.array([self.floors[h] for h in homes])
            cs = []
            for b in blocks:
                bud = ev["budgets"].get(b) or self._budgets(ev, b)
                ctrl = bud[ph] + ev["delta"][ph] - (float(crit.get("w", 0)) if crit.get("source") == ph else 0.0)
                j = self.fc.index(b)
                S = np.column_stack([(self.fc.samples_ex if h in self.rung_homes else self.fc.samples)[h][:, j]
                                     for h in homes])
                cb, feas = water_fill_quantile(S, floors, ctrl, s["plan_quantile"])
                if not feas:
                    self.infeasible.append((ph, b))
                cs.append(cb)
            c[ph] = self._combine(cs)
        if not s["phase_aware"]:
            cmin = min(c.values()) if c else float("inf")
            c = {ph: cmin for ph in c}
        return c

    def _combine(self, cs: List[float]) -> float:
        """One cap must serve every block in the horizon. 'min' guards every block; 'q25' or 'mean'
        plan for most blocks and leave the tight ones to the Node's fast balancing."""
        if not cs:
            return float("inf")
        rule = self.s.get("plan_combine", "min")
        if rule == "min":
            return min(cs)
        top = max([x for x in cs if np.isfinite(x)] + [0.0]) * 1.5 + 1.0
        v = np.array([x if np.isfinite(x) else top for x in cs])
        out = float(np.quantile(v, 0.25)) if rule == "q25" else float(v.mean())
        return float("inf") if out >= top - 1e-9 else out

    def _plan_and_send(self, t: float, reason: str) -> None:
        ev = self.event
        c = self._plan(t)
        ev["c"] = c
        changed = 0
        for h in self.cfg.homes:
            ch = c[self.map[h]]
            target = None if not np.isfinite(ch) else max(ch, self.floors[h])
            mode = ev["mode"] if h not in self.ceiling_flagged else "warning"
            cur = self.intent[h]
            if target is None:
                if cur and cur["kind"] == "limit":
                    self._new_intent(t, h, dict(kind="lift"))
                    changed += 1
                continue
            if (cur is None or cur["kind"] != "limit" or cur["mode"] != mode
                    or abs(target - cur["threshold"]) > self.s["resend_change"] * cur["threshold"]):
                self._new_intent(t, h, dict(kind="limit", threshold=round(target, 1), mode=mode))
                changed += 1
        txt = ", ".join(f"{ph} {('no cap' if not np.isfinite(v) else f'{v:.0f} W')}" for ph, v in c.items())
        self.say(t, f"plan ({reason}): cap {txt}; {changed} meter writes")
        ev["plan_sent"] = True

    def _new_intent(self, t: float, h: str, cmd: dict) -> None:
        self._iid += 1
        it = dict(cmd, id=self._iid, confirmed=False, t_first=t, t_last=t, sends=0)
        if cmd["kind"] == "limit":
            it.setdefault("mode", "warning")
        self.intent[h] = it
        self._send(t, h)

    def _send(self, t: float, h: str) -> None:
        it = self.intent[h]
        cmd = dict(kind=it["kind"], intent=it["id"])
        if it["kind"] == "limit":
            cmd.update(threshold=it["threshold"], mode=it["mode"])
        self.he.send(t, self.meter_of[h], cmd)
        it["t_last"] = t
        it["sends"] += 1

    def _lift_all(self, t: float) -> None:
        for h in self.cfg.homes:
            cur = self.intent[h]
            if cur and cur["kind"] == "limit":
                self._new_intent(t, h, dict(kind="lift"))
        self.event["lift_sent"] = True
        self.say(t, "lift sent to all limited meters")

    # rebalancing advice ------------------------------------------------------------------------
    def phase_peaks(self, mapping: Dict[str, str]) -> Dict[str, float]:
        cfg = self.cfg
        out = {}
        for ph in cfg.phases():
            homes = [h for h in cfg.homes if mapping[h] == ph]
            peak = max(self.fc.group_mean(homes, b, phase=ph) for b in self.fc.blocks)
            out[ph] = peak / cfg.sources[ph].rating_w
        return out

    def compute_advice(self, t: float, max_moves: int = 2) -> List[dict]:
        cfg = self.cfg
        if len(cfg.phases()) < 2:
            return []
        mapping = dict(self.map)
        advice = []
        for _ in range(max_moves):
            peaks = self.phase_peaks(mapping)
            worst = max(peaks.values())
            best = None
            for h, ph in mapping.items():
                if peaks[ph] < worst - 1e-9:
                    continue
                for q in cfg.homes[h].supply:
                    if q == ph or cfg.sources[q].kind != "phase":
                        continue
                    m2 = dict(mapping, **{h: q})
                    w2 = max(self.phase_peaks(m2).values())
                    if best is None or w2 < best[0]:
                        best = (w2, h, ph, q)
            if not best or best[0] > worst - 0.05:
                break
            w2, h, ph, q = best
            advice.append(dict(home=h, frm=ph, to=q, before=worst, after=w2))
            mapping[h] = q
        self.advice = advice
        for a in advice:
            self.say(t, f"rebalancing advice: move {a['home']} {a['frm']} -> {a['to']} "
                        f"(heaviest phase {a['before']:.0%} -> {a['after']:.0%} of rating)")
        return advice

    def maybe_protect(self, t: float) -> None:
        """Day-ahead: start a DT-protection event for blocks where a phase is forecast over rating."""
        cfg = self.cfg
        if self.event or not cfg.node["protect_phases"] or len(cfg.phases()) < 2:
            return
        over = []
        for b in self.fc.blocks:
            for ph in cfg.phases():
                homes = [h for h in cfg.homes if self.map[h] == ph]
                if self.fc.group_mean(homes, b, phase=ph) > cfg.sources[ph].rating_w:
                    over.append(b)
                    break
        if not over:
            return
        t0, t1 = min(over), max(over) + cfg.block_min
        self._activate(t, dict(kind="protect", cut=None, t0=t0, t1=t1, declared_by="policy", declared_at=t),
                       approved_by="pre-approved DT-protection policy")

    # per-tick --------------------------------------------------------------------------------
    def step(self, t: float, block_avgs: Dict[str, Dict[float, float]], dark_min: Dict[str, float]) -> None:
        s = self.s
        self.dark_min = dark_min
        for c in self.he.poll(t):
            h = next(k for k, m in self.meter_of.items() if m == c["meter"])
            it = self.intent[h]
            if it and c["intent"] == it["id"] and not it["confirmed"]:
                it["confirmed"] = True
                it["t_conf"] = c["t"]
        ev = self.event
        if not ev:
            return
        if not ev["plan_sent"] and t >= ev["send_at"]:
            self._plan_and_send(t, reason="send-ahead" if t < ev["t0"] else "no notice")
        if ev["plan_sent"] and not ev["lift_sent"] and t >= ev["next_corr"] and t < ev["lift_at"] - self.cfg.block_min:
            b_last = self.cfg.block_start(t) - self.cfg.block_min
            if b_last >= ev["t0"]:
                for ph in self.cfg.phases():
                    meas = block_avgs.get(ph, {}).get(b_last)
                    bud = ev["budgets"].get(b_last, {}).get(ph)
                    if meas is None or bud is None:
                        continue
                    e = meas - bud
                    if e > 0:            # over budget: tighten by the full error
                        d = -s["correction_gain"] * e
                    else:                # under budget: relax cautiously, beyond a dead band
                        d = s["relax_gain"] * s["correction_gain"] * max(0.0, -e - s["relax_deadband"] * bud)
                    # never give back more than half the cut: B + delta <= F(1 - X/2)
                    up = s["relax_max"] * bud if ev["kind"] != "cut" else min(
                        s["relax_max"] * bud, 0.5 * ev["cut"] / max(1e-9, 1 - ev["cut"]) * bud)
                    ev["delta"][ph] = float(np.clip(ev["delta"][ph] + d, -0.3 * bud, up))
                self._plan_and_send(t, reason=f"45-min correction from Node measurement")
            ev["next_corr"] = t + s["correction_min"]
        if ev["mode"] == "trip" and not ev["lift_sent"]:
            lim = s["darkness_ceiling_min"] - max(s["lockout_min"])
            for h, dm in dark_min.items():
                if dm >= lim and h not in self.ceiling_flagged:
                    self.ceiling_flagged.add(h)
                    cur = self.intent[h]
                    if cur and cur["kind"] == "limit":
                        self._new_intent(t, h, dict(kind="limit", threshold=cur["threshold"], mode="warning"))
                    self.say(t, f"{h} near the darkness ceiling ({dm:.0f} min dark): switched to warning only")
        if not ev["lift_sent"] and t >= ev["lift_at"]:
            self._lift_all(t)
        for h, it in self.intent.items():
            if it and not it["confirmed"] and t - it["t_last"] >= s["retry_min"] - 1e-9:
                self._send(t, h)
        if not ev["audited"] and t >= ev["audit_at"]:
            ev["audited"] = True
            still = [h for h, it in self.intent.items() if it and it["kind"] == "lift" and not it["confirmed"]]
            ev["still_limited"] = still
            if still:
                self.say(t, "audit: lift not yet confirmed for " + ", ".join(still)
                         + " - their limits stay at or above their floors; retrying")
            else:
                self.say(t, "audit: every meter confirmed the lift")
