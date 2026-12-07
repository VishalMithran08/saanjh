"""Reproduce the v3.2 comparison: python -m saanjh_rig.dispatch.study [--data data/phase_voltage_ist.csv]

Runs every policy on the six-month R/Y/B recording (as recorded, and with stress events added),
the ablations, and writes runs/v32/results.json plus the figures used in the report.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from . import twin

LABEL = {"saanjh": "Saanjh v3.2 (source + load)", "ats": "Existing ATS (source only)",
         "priority": "Priority-based priority (load only)", "aps": "Retail phase selectors",
         "fixed": "Fixed wiring", "source_only": "v3.2 source layer only",
         "load_only": "v3.2 load layer only"}
COLOR = {"saanjh": "#257de0", "ats": "#f47230", "priority": "#00b894", "aps": "#f2a600", "fixed": "#ee7fac",
         "source_only": "#f47230", "load_only": "#00b894"}
PH_COLOR = {"R": "#ec4647", "Y": "#f2a600", "B": "#257de0", "BAT": "#008a17"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load_voltage(path: str) -> pd.DataFrame:
    v = pd.read_csv(path, index_col=0, parse_dates=True)
    full = pd.date_range(v.index.min(), v.index.max(), freq="10min")
    return v.reindex(full)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_voltage(v: pd.DataFrame, out: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = v.dropna()
    h = ok.index.hour
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.2), dpi=200)
    ax = axs[0]
    ax.axhspan(216.2, 243.8, color="#f0f0f0", lw=0)
    ax.text(13.0, 216.8, "+/-6 % band (216-244 V)", fontsize=7, color=INK2, va="bottom")
    for p in ("R", "Y", "B"):
        med = ok[p].groupby(h).median()
        ax.plot(med.index, med.values, color=PH_COLOR[p], lw=2, label=f"{p} phase")
        ax.text(23.3, med.values[-1], p, color=INK, fontsize=8, va="center")
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3))
    ax.set_ylabel("median voltage (V)", fontsize=8, color=INK2)
    ax.set_xlabel("hour of day (IST)", fontsize=8, color=INK2)
    ax.set_title("Median voltage by hour", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    _style(ax)
    ax = axs[1]
    for p in ("R", "Y", "B"):
        share = ok[p].groupby(h).apply(lambda s: 100 * ((s < 216.2) & (s >= 100)).mean())
        ax.plot(share.index, share.values, color=PH_COLOR[p], lw=2, label=f"{p} phase")
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3))
    ax.set_ylabel("% of 10-min readings below 216 V", fontsize=8, color=INK2)
    ax.set_xlabel("hour of day (IST)", fontsize=8, color=INK2)
    ax.set_title("How often each phase is below the band", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_compare(res: dict, out: str, order, title_suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [("energy_in_band6_pct", "Load energy delivered\nwithin +/-6 % (%)", "{:.1f}"),
               ("dark_hours_total", "Hours with an essential\ncircuit unserved", "{:.0f}"),
               ("protection_trips_total", "Protection trips\n(MCB / inverter)", "{:.0f}"),
               ("undervolt207_hours", "Output-hours below\n207 V (-10 %)", "{:.0f}"),
               ("transfers_per_day", "Source transfers\nper day", "{:.1f}"),
               ("pv_used_pct", "Solar energy used\n(not spilled, %)", "{:.0f}")]
    fig, axs = plt.subplots(2, 3, figsize=(9.6, 5.0), dpi=200)
    y = np.arange(len(order))[::-1]
    for ax, (k, t, fmt) in zip(axs.ravel(), metrics):
        vals = [res[p][k] for p in order]
        ax.barh(y, vals, color=[COLOR[p] for p in order], height=0.62, edgecolor="white", linewidth=1)
        vmax = max(vals) if max(vals) > 0 else 1
        for yi, val in zip(y, vals):
            ax.text(val + vmax * 0.02, yi, fmt.format(val), va="center", fontsize=7, color=INK)
        ax.set_xlim(0, vmax * 1.28)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[p] for p in order] if ax in (axs[0, 0], axs[1, 0]) else [], fontsize=7, color=INK)
        ax.set_title(t, fontsize=8, color=INK, loc="left")
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_day(trace_a: pd.DataFrame, trace_b: pd.DataFrame, day: str, out: str, la="ats", lb="saanjh"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    a = trace_a.loc[day]
    b = trace_b.loc[day]
    hrs = a.index.hour + a.index.minute / 60.0
    fig, axs = plt.subplots(4, 1, figsize=(9.2, 7.8), dpi=200, gridspec_kw=dict(height_ratios=[1.1, 1.1, 1, 1]))
    ax = axs[0]
    ax.axhspan(216.2, 243.8, color="#f0f0f0", lw=0)
    for p in ("R", "Y", "B"):
        ax.plot(hrs, a[f"V{p}"], color=PH_COLOR[p], lw=1.8, label=f"{p} phase")
    ax.set_ylabel("V", fontsize=8, color=INK2)
    ax.set_title(f"{day}: phase voltages (recorded; stress events added)", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower left")
    _style(ax)
    ax = axs[1]
    for tr, lab in ((a, la), (b, lb)):
        dem = sum(tr[f"dem_O{i}"] for i in range(1, 5)) / 1000
        srv = sum(tr[f"srv_O{i}"] for i in range(1, 5)) / 1000
        ax.plot(hrs, srv, color=COLOR[lab], lw=2.4 if lab == la else 1.8, label=f"served: {LABEL[lab]}")
    ax.plot(hrs, dem, color=INK, lw=0.9, ls=(0, (3, 2)), label="demand")
    ax.set_ylabel("kW", fontsize=8, color=INK2)
    ax.set_ylim(0, max(6.0, float(dem.max()) * 1.45))
    ax.set_title("Load served by the cluster", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center")
    _style(ax)
    for ax, tr, lab in ((axs[2], a, la), (axs[3], b, lb)):
        for i in range(1, 5):
            src = tr[f"src_O{i}"].fillna("open").values
            srv = tr[f"srv_O{i}"].values
            dem = tr[f"dem_O{i}"].values
            for k in range(len(hrs)):
                col = PH_COLOR.get(src[k], "#ffffff")
                dark = dem[k] > 0 and srv[k] <= 0
                ax.barh(5 - i, 1 / 6, left=hrs[k], height=0.7, color="#191919" if dark else col,
                        edgecolor="none")
        ax.set_yticks([4, 3, 2, 1])
        ax.set_yticklabels(["O1 health", "O2 homes A", "O3 homes B", "O4 pump+lights"], fontsize=7, color=INK)
        ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3))
        ax.set_title(f"Which source feeds each output: {LABEL[lab]}", fontsize=9, color=INK, loc="left")
        _style(ax)
        ax.grid(False)
    handles = [Patch(color=PH_COLOR[s], label=s if s != "BAT" else "solar + battery") for s in ("R", "Y", "B", "BAT")]
    handles.append(Patch(color="#191919", label="dark (supply lost)"))
    axs[3].legend(handles=handles, fontsize=7, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.42))
    for ax in axs[:2]:
        ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3))
    axs[3].set_xlabel("hour of day (IST)", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "phase_voltage_ist.csv"))
    ap.add_argument("--out", default="runs/v32")
    ap.add_argument("--no-figs", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    v = load_voltage(a.data)
    cfg = twin.TwinConfig()
    stress = twin.make_stress(v.index)
    res = {"config": {k: (list(x) if isinstance(x, tuple) else x) for k, x in cfg.__dict__.items()}}
    traces = {}
    for tag, st in (("recorded", None), ("stress", stress)):
        res[tag] = {}
        for name, P in twin.POLICIES.items():
            r = twin.run(v, P(cfg), cfg, stress=st, record=(tag == "stress" and name in ("ats", "saanjh", "priority")))
            if "trace" in r:
                traces[name] = r.pop("trace")
            res[tag][name] = r
            print(f"{tag:9s} {name:9s} band6 {r['energy_in_band6_pct']:6.2f}%  dark {r['dark_hours_total']:6.1f} h  "
                  f"trips {r['protection_trips_total']:4d}  transfers/day {r['transfers_per_day']:5.2f}")
    res["ablation_stress"] = {}
    for name, P in twin.ABLATIONS.items():
        r = twin.run(v, P(cfg), cfg, stress=stress)
        res["ablation_stress"][name] = r
        print(f"ablation  {name:11s} band6 {r['energy_in_band6_pct']:6.2f}%  dark {r['dark_hours_total']:6.1f} h  "
              f"trips {r['protection_trips_total']:4d}")
    # the stress day where the existing ATS lost the most essential supply
    ta = traces["ats"]
    dark = sum(((ta[f"dem_O{i}"] > 0) & (ta[f"srv_O{i}"] <= 0)).astype(int) for i in range(1, 5))
    worst = dark.groupby(ta.index.normalize()).sum().idxmax()
    res["event_day"] = str(worst.date())
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=str)
    for k, t in traces.items():
        t.loc[str(worst.date())].to_csv(os.path.join(a.out, f"trace_{k}_{worst.date()}.csv"))
    if not a.no_figs:
        order = ["saanjh", "ats", "priority", "fixed"]
        fig_voltage(v, os.path.join(a.out, "fig_voltage.png"))
        fig_compare(res["recorded"], os.path.join(a.out, "fig_compare_recorded.png"), order)
        fig_compare(res["stress"], os.path.join(a.out, "fig_compare_stress.png"), order)
        fig_day(traces["ats"], traces["saanjh"], str(worst.date()), os.path.join(a.out, "fig_event_day.png"))
    return res


if __name__ == "__main__":
    main()
