"""
Saanjh v3 extras - what moves the absorbable cut ("depth"), in two seasons.

Depth is the deepest feeder cut a DT can meet with every home at or above its
personal floor (the same measure as fig_boundary). It is computed for two test
months, because evening cooling load (coolers, ACs) is what sits above floors:

  May : pre-monsoon heat (test days 30 Apr - 29 May; floors trained on March-April)
  July: monsoon onset   (test days 29 Jun - 28 Jul; the main test month of run_all.py)

Levers tested:
  1. Stage A, voluntary: only members get relays, inverter shifts and a cap at
     their floor; every other home keeps its full load. Members either volunteer
     at random or are invited by the ML ranking (half of invited homes accept).
  2. Floor band: the policy minimum for floors (300 W in v2) against 250 W and
     200 W (200 W is where Tier 3 of the World Bank Multi-Tier Framework starts).
  3. Feeder type: lighter or heavier discretionary evening load (cooler and AC
     ownership scaled).
  4. Storage: a DT battery sized at 15% of the DT's evening load.

    python extras.py      (about 5 minutes; writes extras.json and figs/fig_levers.png)
"""
import json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen import feeder, EVE
import floors, targeting

GREEN, BLUE, ORANGE, VIOLET = "#009530", "#2a78d6", "#eb6834", "#6250d6"
INK, SUB, MUTED, GRID = "#1F2A24", "#52514e", "#8A8F8C", "#E6E8E6"
SEASONS = {"may": dict(train=(0, 55), cal=(45, 60), test=(60, 90), label="May: pre-monsoon heat"),
           "jul": dict(train=(0, 100), cal=(100, 120), test=(120, 150), label="July: monsoon onset")}
MIXES = {"lighter": dict(cooler=0.5, ac=0.25), "base": None, "heavier": dict(cooler=1.6, ac=3.0)}

_cache, _orig = {}, floors.qr_home


def _qr_cached(F, i, days, tau):
    key = (id(F), i, days, tau)
    if key not in _cache:
        _cache[key] = _orig(F, i, days, tau)
    return _cache[key]


floors.qr_home = _qr_cached


def set_season(s):
    floors.TRAIN_DAYS, floors.CAL_DAYS, floors.TEST_DAYS = s["train"], s["cal"], s["test"]
    targeting.TRAIN = s["train"]


def depth(F, fl, **kw):
    """Median over DTs of each DT's mean depth over the 30 test evenings, in %."""
    return float(np.median(floors.ladder_boundary(F, fl, **kw).mean(1)) * 100)


def above_floor_share(F, fl):
    """Share of the homes' 7-10 PM energy that sits above their floors (what caps can reach)."""
    d0, d1 = floors.TEST_DAYS
    L = F["L"][d0:d1][:, EVE, :]
    return float(np.clip(L - fl[:, None, :], 0, None).sum() / L.sum())


def stage_a(F, fl, rs, reps):
    N, dt, J = F["L"].shape[2], F["dt_of"], len(F["sizes"])
    phi_hat, _ = targeting.predicted_flex(F, fl)
    out = {}
    for s in (0.2, 0.4, 0.6):
        out[f"random_{int(s*100)}"] = float(np.mean([depth(F, fl, members=rs.random(N) < s) for _ in range(reps)]))
        if s <= 0.4:                                            # invite s/0.5 of homes, half accept
            targ = []
            for _ in range(reps):
                m = np.zeros(N, bool)
                for j in range(J):
                    idx = np.nonzero(dt == j)[0]
                    inv = idx[np.argsort(-phi_hat[idx])[:int(round(min(1.0, s / 0.5) * idx.size))]]
                    m[inv[rs.random(inv.size) < 0.5]] = True
                targ.append(depth(F, fl, members=m))
            out[f"targeted_{int(s*100)}"] = float(np.mean(targ))
    out["random_40_battery"] = float(np.mean([depth(F, fl, members=rs.random(N) < 0.4, battery_frac=0.15) for _ in range(reps // 2)]))
    return out


def main(seed=0, panel_size=40, reps=20):
    t0 = time.time()
    feeders = {name: feeder(mix=mix) for name, mix in MIXES.items()}
    N = feeders["base"]["L"].shape[2]
    panel = np.random.default_rng(seed).choice(N, panel_size, replace=False)      # same panel as floors.run
    others = np.setdiff1d(np.arange(N), panel)
    rs = np.random.default_rng(seed + 1)
    out = {}
    for sk, s in SEASONS.items():
        set_season(s)
        r = {"label": s["label"], "test_days": list(s["test"])}
        d0, d1 = s["test"]
        Fb = feeders["base"]
        r["evening_temp_c"] = float(Fb["W"]["T"][d0:d1][:, EVE].mean())
        for name, G in feeders.items():
            fl, _ = floors.estimate(G, "qr", panel=panel)
            ev = floors.evaluate(G, fl, others)
            r[name] = dict(home_evening_w_p50=float(np.median(G["L"][d0:d1][:, EVE, :].mean((0, 1)))),
                           cooler_share=float(G["H"]["has_cooler"].mean()), ac_share=float(G["H"]["has_ac"].mean()),
                           cover=ev["cover_all"], floor_mean_w=ev["floor_mean_w"],
                           depth=depth(G, fl), depth_battery=depth(G, fl, battery_frac=0.15),
                           caps_only=float(np.median(floors.cap_only_boundary(G, fl).mean(1)) * 100),
                           above_floor_share=above_floor_share(G, fl))
            if name == "base":
                r["stage_a"] = stage_a(G, fl, rs, reps)
                band = {}
                for lo in (250, 200):
                    f_b, _ = floors.estimate(G, "qr", panel=panel, lo=float(lo))
                    e_b = floors.evaluate(G, f_b, others)
                    band[str(lo)] = dict(cover=e_b["cover_all"], floor_mean_w=e_b["floor_mean_w"], depth=depth(G, f_b),
                                         above_floor_share=above_floor_share(G, f_b))
                r["floor_band"] = band
            print(sk, name, {k: round(v, 3) for k, v in r[name].items()}, round(time.time() - t0), "s", flush=True)
        print(sk, "stage A", {k: round(v, 2) for k, v in r["stage_a"].items()}, flush=True)
        print(sk, "floor band", r["floor_band"], flush=True)
        out[sk] = r
    set_season(SEASONS["jul"])
    json.dump(out, open("extras.json", "w"), indent=1)
    figure(out)
    print("extras done", round(time.time() - t0), "s")


def figure(o):
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": SUB, "xtick.color": SUB,
                         "ytick.color": SUB, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
    rows = [("Stage A: 20% of homes volunteer", lambda r: r["stage_a"]["random_20"]),
            ("Stage A: 40% volunteer", lambda r: r["stage_a"]["random_40"]),
            ("Stage A: 40% enrolled via ML invitations", lambda r: r["stage_a"]["targeted_40"]),
            ("All homes capped, floors 300-600 W (v3 base)", lambda r: r["base"]["depth"]),
            ("All homes, floor minimum lowered to 200 W", lambda r: r["floor_band"]["200"]["depth"]),
            ("All homes, lighter-load feeder", lambda r: r["lighter"]["depth"]),
            ("All homes, heavier-load feeder", lambda r: r["heavier"]["depth"]),
            ("v3 base + DT battery (15% of evening load)", lambda r: r["base"]["depth_battery"])]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    y = np.arange(len(rows))[::-1].astype(float)
    h = 0.36
    for k, (sk, col) in enumerate((("may", ORANGE), ("jul", BLUE))):
        vals = [f(o[sk]) for _, f in rows]
        yy = y + (h / 2 if k == 0 else -h / 2)
        ax.barh(yy, vals, height=h, color=col, edgecolor="white", lw=1.2, label=o[sk]["label"])
        for v, yv in zip(vals, yy):
            ax.text(v + 0.35, yv, f"{v:.1f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    for xv, lab in ((3.0, "India's evening\nshortfall, ~3%"), (17.0, "Kerala gap,\n16-18%")):
        ax.axvline(xv, color=INK, lw=1, ls="--")
        ax.text(xv + 0.3, len(rows) - 0.45, lab, fontsize=7.5, color=SUB, va="top")
    ax.set_xlim(0, 36); ax.set_ylim(-0.6, len(rows) + 0.25)
    ax.set_xlabel("deepest feeder cut absorbed with every home at or above its floor (%, median DT)")
    ax.grid(True, axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("What moves the absorbable cut", loc="left")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.savefig("figs/fig_levers.png"); plt.close(fig)


if __name__ == "__main__":
    main()
