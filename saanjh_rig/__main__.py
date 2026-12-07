"""Command line.

  python -m saanjh_rig list                         scenarios
  python -m saanjh_rig run S2                       one evening on the mock plant (instant), writes runs/...
  python -m saanjh_rig batch S2 --seeds 20          many evenings, mean metrics
  python -m saanjh_rig run S2 --live --dashboard    compressed real time (1 grid minute per second) + console
  python -m saanjh_rig serve                        live console; operators declare cuts from the browser
  python -m saanjh_rig report --seeds 20            every scenario x 20 evenings -> runs/report.json + report.md

On the Pi, add --hw to read the PZEM meters. Contactors are only switched with --hw --armed;
--hw alone is listen-only (real meters, relays not driven) for checking readings safely.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

import numpy as np

from .config import hm_str
from .scenarios import SCENARIOS, build


def _fmt(s: dict) -> str:
    keys = ["event", "cut", "mode", "notice_min", "blocks_within_budget", "first_hour_within_budget", "homes_tripped",
            "minutes_dark_mean", "minutes_capped_before_window_mean", "floor_breaches", "curtailed_wh", "jain_index",
            "node_actions", "still_limited_after_60", "topology_accuracy"]
    out = []
    for k in keys:
        if k in s and s[k] is not None:
            v = s[k]
            out.append(f"  {k:36s} {v:.3f}" if isinstance(v, float) else f"  {k:36s} {v}")
    for ph, d in (s.get("phases") or {}).items():
        out.append(f"  phase {ph:30s} peak {d['peak_block_loading']}, {d['minutes_over_rating']:.0f} min over rating, "
                   f"{d['curtailed_wh']} Wh curtailed")
    return "\n".join(out)


def _controller(a, name):
    if a.hw:
        if not a.armed:
            print("listen-only: real meters are read, relay outputs are NOT touched (add --armed to switch)")
        return build(name, config_path=a.config, seed=a.seed, mock=False, realtime=True, speed=a.speed, armed=a.armed)
    return build(name, config_path=a.config, seed=a.seed, mock=True, realtime=a.live or a.dashboard, speed=a.speed)


REPORT_KEYS = ["blocks_within_budget", "first_hour_within_budget", "homes_tripped", "minutes_dark_mean",
               "minutes_dark_after_event_mean", "minutes_capped_before_window_mean", "curtailed_wh", "jain_index",
               "node_actions", "floor_breaches"]


def report(seeds: int, out: str) -> int:
    """Every scenario over `seeds` evenings on the mock plant; the numbers quoted in the plan PDF."""
    rep = {}
    for name, sc in SCENARIOS.items():
        res = []
        for sd in range(1, seeds + 1):
            c = build(name, seed=sd)
            c.run()
            s = c.summary()
            s["want_wh"] = round(sum(c.metrics.want_wh.values()), 1)
            res.append(s)
        m = {}
        for k in REPORT_KEYS + ["want_wh"]:
            vals = [r[k] for r in res if r.get(k) is not None]
            if vals:
                m[k] = float(np.mean(vals))
        m["still_limited_runs"] = sum(bool(r.get("still_limited_after_60")) for r in res)
        if res[0].get("phases"):
            m["phases"] = {ph: {k: float(np.mean([r["phases"][ph][k] for r in res])) for k in res[0]["phases"][ph]}
                           for ph in res[0]["phases"]}
        if "topology_accuracy" in res[0]:
            m["topology_accuracy"] = float(np.mean([r["topology_accuracy"] or 0 for r in res]))
        rep[name] = dict(title=sc["title"], mean=m)
        print(f"{name:4s} {sc['title']}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(dict(seeds=seeds, scenarios=rep), f, indent=1)
    lines = ["| Scenario | Blocks within budget | Homes tripped | Minutes dark per home | Energy curtailed (Wh) |",
             "|---|---|---|---|---|"]
    for name, r in rep.items():
        m = r["mean"]
        bw = f"{m['blocks_within_budget']:.1%}" if "blocks_within_budget" in m else "-"
        lines.append(f"| {name} {r['title']} | {bw} | {m.get('homes_tripped', 0):.0%} | "
                     f"{m.get('minutes_dark_mean', 0):.1f} | {m.get('curtailed_wh', 0):.0f} |")
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(f"Mean of {seeds} simulated evenings per scenario (mock plant).\n\n" + "\n".join(lines) + "\n")
    print(f"wrote {out}/report.json and {out}/report.md")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="saanjh_rig")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    rp = sub.add_parser("report")
    rp.add_argument("--seeds", type=int, default=20)
    rp.add_argument("--out", default="runs")
    for cmd in ("run", "serve", "batch"):
        q = sub.add_parser(cmd)
        if cmd != "serve":
            q.add_argument("scenario")
        q.add_argument("--config", default=None, help="override the scenario's config file")
        q.add_argument("--seed", type=int, default=None)
        q.add_argument("--speed", type=float, default=60.0, help="grid minutes per wall minute (60: 1 grid min/s)")
        q.add_argument("--live", action="store_true", help="run in compressed real time")
        q.add_argument("--dashboard", action="store_true")
        q.add_argument("--port", type=int, default=8080)
        q.add_argument("--hw", action="store_true", help="real meters (and relays with --armed) on the Pi")
        q.add_argument("--armed", action="store_true", help="allow the software to switch contactors")
        q.add_argument("--out", default="runs")
        q.add_argument("--seeds", type=int, default=20)
    a = p.parse_args(argv)

    if a.cmd == "list":
        for k, v in SCENARIOS.items():
            print(f"{k:4s} {v['title']}  [{v['config']}]")
        return 0

    if a.cmd == "report":
        return report(a.seeds, a.out)

    if a.cmd == "batch":
        if a.hw:
            sys.exit("batch runs are for the mock plant")
        res = []
        for sd in range(1, a.seeds + 1):
            c = build(a.scenario, config_path=a.config, seed=sd)
            c.run()
            res.append(c.summary())
        keys = ["blocks_within_budget", "first_hour_within_budget", "homes_tripped", "minutes_dark_mean",
                "minutes_capped_before_window_mean", "curtailed_wh", "jain_index", "node_actions", "floor_breaches"]
        agg = {k: float(np.mean([r[k] for r in res if r.get(k) is not None])) for k in keys if any(r.get(k) is not None for r in res)}
        print(f"{a.scenario}: {SCENARIOS[a.scenario.upper()]['title']} - mean of {a.seeds} evenings")
        print(_fmt(agg))
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, f"batch_{a.scenario.upper()}.json"), "w") as f:
            json.dump(dict(mean=agg, runs=res), f, indent=1, default=float)
        return 0

    name = "S1" if a.cmd == "serve" else a.scenario
    ctrl = _controller(a, name)
    if a.cmd == "serve":
        ctrl.title = "live console (declare a cut from the browser)"

    def stop(*_):
        ctrl.rig.relays.all_off()
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    srv = None
    if a.dashboard or a.cmd == "serve":
        from .dashboard.server import serve
        srv = serve(ctrl, a.port)
        print(f"console: http://localhost:{a.port}  (on the Pi: http://<pi-address>:{a.port})")
    print(f"{ctrl.scenario}: {ctrl.title}")
    try:
        ctrl.run()
    except KeyboardInterrupt:
        print("stopped; all relays off")
    finally:
        ctrl.rig.relays.all_off()
    out = os.path.join(a.out, f"{time.strftime('%Y%m%d-%H%M%S')}_{ctrl.scenario}" + ("_hw" if a.hw else ""))
    ctrl.save(out)
    print(_fmt(ctrl.summary()))
    print(f"saved to {out}/ (timeseries.csv, events.txt, commands.json, summary.json)")
    if srv:
        print("console stays up for a minute to show the final state (Ctrl-C to exit)")
        try:
            time.sleep(60)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
