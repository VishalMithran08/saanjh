"""
Run every Saanjh ML experiment, save results.json and the figures in figs/.

    python run_all.py          (about 8-10 minutes on a laptop CPU)

Components
  1 forecast.py   censoring-aware probabilistic DT forecaster + conformal calibration
  2 floors.py     personal essential floors with a conformal margin from a sub-metered panel
  3 theft.py      theft / NTL screener + controllable share k from the DT energy balance
  4 targeting.py  whom to invite to the voluntary Stage A
  + firm-flexibility forecast: the MW a feeder can promise with 90% confidence
"""
import json, os, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen import feeder, PLAN, EVE, B
import forecast, floors, theft, targeting

OUT = "figs"
os.makedirs(OUT, exist_ok=True)
# palette: validated with the dataviz validator (adjacent pairs pass CVD and normal-vision checks)
GREEN, BLUE, ORANGE, VIOLET = "#009530", "#2a78d6", "#eb6834", "#6250d6"
INK, SUB, MUTED, GRID, TINT = "#1F2A24", "#52514e", "#8A8F8C", "#E6E8E6", "#F3F5F3"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": SUB, "xtick.color": SUB,
                     "ytick.color": SUB, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)


def main():
    t0 = time.time()
    F = feeder()
    R = {"data": dict(homes=int(F["L"].shape[2]), dts=len(F["sizes"]), days=int(F["W"]["D"]),
                      supply_hours_per_day=float(24 - F["outage"].sum() / F["W"]["D"] / 4),
                      outage_evenings=int(F["outage"][:, PLAN].any(1).sum()),
                      home_evening_mean_w_p50=float(np.median(F["L"][:, EVE, :].mean((0, 1)))),
                      home_evening_peak_w_p50=float(np.median(F["L"][:, EVE, :].max(1).mean(0))),
                      need_w_p10_p50_p90=np.percentile(F["need"], [10, 50, 90]).round(0).tolist(),
                      dt_evening_kw=F["latent"][:, PLAN, :].mean((0, 1)).round(1).tolist())}

    # 1 forecasting -----------------------------------------------------------------------
    fres, fst = forecast.run(F)
    R["forecast"] = fres
    print("forecast done", round(time.time() - t0), "s", flush=True)

    # 2 floors ----------------------------------------------------------------------------
    flres, flst, panel = floors.run(F)
    R["floors"] = flres
    # coverage versus panel size (QR estimates fitted once)
    N = F["L"].shape[2]
    coef = np.array([floors.qr_home(F, i, floors.TRAIN_DAYS, 0.35) for i in range(N)])
    D = F["W"]["D"]
    Tf = floors.eve_temp(F, 0, D)
    raw = np.maximum(coef[:, 0][None] + coef[:, 1][None] * Tf[:, None], 50)
    need = F["need"]
    rng = np.random.default_rng(5)
    curve = {}
    for ps in (20, 40, 80, 160, 320):
        covs = []
        for rep in range(40):
            pnl = rng.choice(N, ps, replace=False); oth = np.setdiff1d(np.arange(N), pnl)
            fl = np.empty((30, N))
            for w0 in range(120, 150, 7):
                s = (need[w0 - 15:w0 - 1] / raw[w0 - 15:w0 - 1])[:, pnl].ravel()
                m = np.quantile(s, min(1.0, np.ceil((s.size + 1) * 0.95) / s.size))
                fl[w0 - 120:min(w0 + 7, 150) - 120] = raw[w0:w0 + 7][: min(7, 150 - w0)] * m
            fl = np.clip(fl, 300, 600)
            covs.append(float((fl >= need[120:150])[:, oth].mean()))
        curve[ps] = dict(mean=float(np.mean(covs)), p10=float(np.quantile(covs, 0.1)))
    R["floors_panel_curve"] = curve
    nd = need[120:150]; fq = flst["qr"]; oth = np.setdiff1d(np.arange(N), panel)
    short = (nd - fq)[:, oth][(fq < nd)[:, oth]]
    R["floors_shortfall_w_p50_p90"] = np.percentile(short, [50, 90]).round(0).tolist()
    R["floors_shortfall_under_50w_share"] = float((short < 50).mean())
    print("floors done", round(time.time() - t0), "s", flush=True)

    # 3 theft and k -----------------------------------------------------------------------
    tres, tst = theft.run(F)
    R["theft"] = tres
    d0, d1 = 120, 150
    stolen = np.clip(F["L_obs"][d0:d1][:, EVE] - tst["R"][d0:d1][:, EVE], 0, None) * tst["bypass"][None, None, :]
    Lctrl = np.clip(F["L"][d0:d1][:, EVE] - stolen, 0, None)
    fl = flst["qr"]
    bnd = {"no_meter_theft": floors.ladder_boundary(F, fl),
           "theft_undetected": floors.ladder_boundary(F, fl, tst["unc_none"], L_override=Lctrl),
           "after_ml_inspection": floors.ladder_boundary(F, fl, tst["unc_ml"], L_override=Lctrl + stolen * tst["top"][None, None, :]),
           "after_random_inspection": floors.ladder_boundary(F, fl, tst["unc_random"], L_override=Lctrl + stolen * tst["rnd"][None, None, :])}
    R["boundary_theft"] = {k: float(np.median(v.mean(1)) * 100) for k, v in bnd.items()}
    print("theft done", round(time.time() - t0), "s", flush=True)

    # 4 targeting -------------------------------------------------------------------------
    R["targeting"] = targeting.run(F, flst["qr"])
    print("targeting done", round(time.time() - t0), "s", flush=True)

    # 5 firm flexibility: forecast tomorrow's cap-able evening flexibility per DT and declare a
    #   lower bound that holds with 90% probability (one-sided conformal on out-of-sample errors)
    fbar = fl.mean(0)
    dt = F["dt_of"]
    J = len(F["sizes"])
    flex_obs = np.stack([np.clip(F["L_obs"][:, :, dt == j] - fbar[dt == j][None, None, :], 0, None).sum(2) / 1000 for j in range(J)], 2)
    flex_lat = np.stack([np.clip(F["L"][:, :, dt == j] - fbar[dt == j][None, None, :], 0, None).sum(2) / 1000 for j in range(J)], 2)
    F2 = dict(F); F2["observed"] = flex_obs.astype(np.float32); F2["latent"] = flex_lat.astype(np.float32)
    Pf, _ = forecast.rolling(F2, aware=True)
    mask = F["contam"]
    cov, dec_pct, rows = [], [], []
    for dd in range(120, 150):
        sc = []
        for x in range(dd - 21, dd - 1):
            cb = [b for b in EVE if not mask[x, b]]
            if cb and not np.isnan(Pf[x, cb]).any():
                sc.append((Pf[x, cb, :, 0] - flex_obs[x, cb]).ravel())
        sc = np.concatenate(sc)
        thr = np.quantile(sc, min(1.0, np.ceil((sc.size + 1) * 0.9) / sc.size))
        declared = np.maximum(Pf[dd, EVE, :, 0] - thr, 0)                        # (12, J) kW
        actual = flex_lat[dd, EVE]
        cov.append((actual >= declared).mean())
        dec_pct.append((declared.mean(0) / F["latent"][dd, EVE].mean(0)).mean() * 100)
        rows.append((declared[:, 2].mean(), actual[:, 2].mean(), Pf[dd, EVE, 2, 1].mean()))
    R["firm_flex"] = dict(cover=float(np.mean(cov)), declared_pct_of_load=float(np.mean(dec_pct)),
                          actual_pct_of_load=float((flex_lat[120:150][:, EVE].mean((0, 1)) / F["latent"][120:150][:, EVE].mean((0, 1))).mean() * 100))
    print("firm flex done", round(time.time() - t0), "s", flush=True)

    json.dump(R, open("results.json", "w"), indent=1, default=float)
    figures(F, R, fst, flst, tst, bnd, np.array(rows))
    print("all done", round(time.time() - t0), "s")


def figures(F, R, fst, flst, tst, bnd, ff_rows):
    lat, obs, mask = F["latent"], F["observed"], F["contam"]
    # A forecast example ----------------------------------------------------------------
    j = 2
    best, d_start = -1, 120
    for d in range(120, 146):
        n = mask[d:d + 4][:, PLAN].any(1).sum()
        if n > best:
            best, d_start = n, d
    days = range(d_start, d_start + 4)
    t = np.arange(4 * B) / 4.0
    y_true = np.concatenate([lat[d, :, j] for d in days])
    y_obs = np.concatenate([obs[d, :, j] for d in days])
    Pn = np.concatenate([fst["naive"]["P"][d, :, j, 1] for d in days])
    Pa = fst["aware"]["P"]
    thr = R["forecast"]["aware"]["static_threshold_kw"]
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    for k, d in enumerate(days):
        ax.axvspan(k * 24 + 18, k * 24 + 23, color=TINT, lw=0)
        lo = Pa[d, PLAN, j, 0] - thr; hi = Pa[d, PLAN, j, 2] + thr
        ax.fill_between(k * 24 + PLAN / 4.0, lo, hi, color=GREEN, alpha=0.16, lw=0,
                        label="80% conformal band (aware)" if k == 0 else None)
    ax.plot(t, y_obs, color=MUTED, lw=1.1, ls=(0, (2, 2)), label="recorded meter data (zero in outages)")
    ax.plot(t, y_true, color=INK, lw=1.5, label="true demand (ground truth)")
    ax.plot(t, Pn, color=ORANGE, lw=1.6, label="naive forecast (median)")
    ax.plot(t, np.concatenate([Pa[d, :, j, 1] for d in days]), color=GREEN, lw=1.8, label="censoring-aware forecast (median)")
    ax.set_xticks([k * 24 + 12 for k in range(4)]); ax.set_xticklabels([f"day {d - 119}" for d in days])
    ax.set_ylabel("DT load (kW)"); ax.set_ylim(0, None); ax.set_xlim(0, 96)
    grid(ax)
    ax.set_title("Day-ahead forecast for one transformer, four test days (shaded: 6-11 PM)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
    fig.savefig(f"{OUT}/fig_forecast_example.png"); plt.close(fig)

    # B forecast accuracy and calibration (two panels, one measure each) -------------------
    fr = R["forecast"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(wspace=0.55))
    names = ["Last-week average", "Naive LightGBM", "Censoring-aware LightGBM"]
    vals = [fr["seasonal_naive"]["mae_pct"], fr["naive"]["mae_pct"], fr["aware"]["mae_pct"]]
    cols = [MUTED, ORANGE, GREEN]
    a1.barh(names, vals, color=cols, height=0.55, edgecolor="white", lw=1.5)
    for k, v in enumerate(vals):
        a1.text(v + 0.2, k, f"{v:.1f}%", va="center", color=INK, fontsize=9)
    a1.set_xlabel("evening error, % of load (MAE)"); a1.set_xlim(0, max(vals) * 1.25); grid(a1, "x")
    a1.set_title("Accuracy, 6-11 PM", loc="left")
    labs = ["Naive, raw", "Aware, raw", "Aware + conformal", "Aware + rolling conformal", "Aware + adaptive (ACI)"]
    cv = [fr["naive"]["cover_raw"], fr["aware"]["cover_raw"], fr["aware"]["cover_static"], fr["aware"]["cover_rolling"], fr["aware"]["cover_aci"]]
    wd = [fr["naive"]["width_raw_kw"], fr["aware"]["width_raw_kw"], fr["aware"]["width_static_kw"], fr["aware"]["width_rolling_kw"], fr["aware"]["width_aci_kw"]]
    c2 = [ORANGE, MUTED, GREEN, GREEN, GREEN]
    a2.barh(labs, [c * 100 for c in cv], color=c2, height=0.55, edgecolor="white", lw=1.5)
    a2.axvline(80, color=INK, lw=1, ls="--"); a2.text(80.8, -0.75, "target 80%", fontsize=8, color=SUB)
    for k, (c, w) in enumerate(zip(cv, wd)):
        a2.text(c * 100 + 1, k, f"{c*100:.0f}%  (band {w:.0f} kW)", va="center", color=INK, fontsize=8)
    a2.set_xlim(0, 135); a2.set_xlabel("share of true load inside the 80% band"); grid(a2, "x")
    a2.set_title("Calibration of the 80% band", loc="left")
    fig.savefig(f"{OUT}/fig_forecast_metrics.png"); plt.close(fig)

    # C feeder coherence ------------------------------------------------------------------
    fe = R["forecast"]["feeder"]
    fig, ax = plt.subplots(figsize=(7.4, 2.0))
    keys = [("independent", "DT errors assumed independent"), ("joint_by_date", "DT errors resampled jointly by date"),
            ("sum_of_dt_intervals", "sum of DT intervals")]
    cols = [ORANGE, GREEN, BLUE]
    for k, ((key, lab), c) in enumerate(zip(keys, cols)):
        ax.barh(k, fe[key]["cover"] * 100, color=c, height=0.55, edgecolor="white", lw=1.5)
        ax.text(fe[key]["cover"] * 100 + 1, k, f"{fe[key]['cover']*100:.0f}%  (band {fe[key]['width_kw']:.0f} kW)", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(3)); ax.set_yticklabels([l for _, l in keys])
    ax.axvline(80, color=INK, lw=1, ls="--"); ax.set_xlim(0, 120)
    ax.set_xlabel("share of true feeder load inside the 80% band"); grid(ax, "x")
    ax.set_title("Feeder total from six DT forecasts", loc="left")
    fig.savefig(f"{OUT}/fig_feeder.png"); plt.close(fig)

    # D floors -----------------------------------------------------------------------------
    fl = R["floors"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(wspace=0.6, width_ratios=[1.25, 1]))
    order = [("fixed_400", "Fixed 400 W (v1)"), ("mean_rule", "1.1 x own evening mean"),
             ("global_gbm", "Global LightGBM + conformal"), ("qr", "Quantile regression + conformal"),
             ("oracle", "Oracle (true need)")]
    cols = [MUTED, MUTED, BLUE, GREEN, INK]
    for k, ((key, lab), c) in enumerate(zip(order, cols)):
        a1.barh(k, fl[key]["cover_all"] * 100, color=c, height=0.55, edgecolor="white", lw=1.5)
        a1.text(fl[key]["cover_all"] * 100 + 1, k, f"{fl[key]['cover_all']*100:.0f}%  (mean floor {fl[key]['floor_mean_w']:.0f} W)", va="center", fontsize=8, color=INK)
    a1.set_yticks(range(len(order))); a1.set_yticklabels([l for _, l in order])
    a1.set_xlim(0, 140); a1.set_xlabel("home-evenings with essentials covered"); grid(a1, "x")
    a1.set_title("Essential coverage by floor rule", loc="left")
    cur = R["floors_panel_curve"]
    ps = sorted(int(k) for k in cur)
    a2.plot(ps, [cur[p]["mean"] * 100 for p in ps], color=GREEN, lw=1.8, marker="o", ms=5, label="mean of 40 random panels")
    a2.plot(ps, [cur[p]["p10"] * 100 for p in ps], color=BLUE, lw=1.4, marker="s", ms=4.5, ls="--", label="unlucky panel (10th pct)")
    a2.axhline(95, color=INK, lw=1, ls=":"); a2.text(ps[-1], 95.4, "target 95%", ha="right", fontsize=8, color=SUB)
    a2.set_xscale("log"); a2.set_xticks(ps); a2.set_xticklabels(ps)
    a2.set_xlabel("sub-metered panel size (homes)"); a2.set_ylabel("coverage (%)"); grid(a2)
    a2.set_title("Bigger panel, safer floors", loc="left"); a2.legend(fontsize=7.5, loc="lower right")
    fig.savefig(f"{OUT}/fig_floors.png"); plt.close(fig)

    # E theft ------------------------------------------------------------------------------
    th = R["theft"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw=dict(wspace=0.45, width_ratios=[1.2, 1]))
    mods = [("isolation_forest", "Isolation forest (no labels)"), ("gbm_consumption", "LightGBM, consumption"),
            ("gbm_plus_balance", "LightGBM + DT balance")]
    x = np.arange(3); w = 0.36
    p5 = [th[m]["precision_at_5"] * 100 for m, _ in mods]; hc = [th[m]["auc_hard_case"] * 100 for m, _ in mods]
    a1.bar(x - w / 2, p5, w, color=GREEN, edgecolor="white", lw=1.5, label="precision, top 5% inspected")
    a1.bar(x + w / 2, hc, w, color=BLUE, edgecolor="white", lw=1.5, label="AUC on hard cases x100")
    for k in range(3):
        a1.text(x[k] - w / 2, p5[k] + 2, f"{p5[k]:.0f}", ha="center", fontsize=8, color=INK)
        a1.text(x[k] + w / 2, hc[k] + 2, f"{hc[k]:.0f}", ha="center", fontsize=8, color=INK)
    a1.set_xticks(x); a1.set_xticklabels(["Isolation\nforest", "LightGBM\nconsumption", "LightGBM\n+ DT balance"], fontsize=8)
    a1.set_ylim(0, 118); grid(a1); a1.legend(fontsize=7.5, loc="upper left", ncol=1)
    a1.set_title("Finding thieves (hard cases: subtle\nunder-recording vs honest drops)", loc="left")
    kt, ke = th["k_true"], th["k_est_from_dt_meter"]
    a2.plot([0.6, 1.0], [0.6, 1.0], color=MUTED, lw=1, ls="--")
    a2.scatter(kt, ke, s=42, color=GREEN, edgecolor="white", lw=1, zorder=3)
    for k, (a, b) in enumerate(zip(kt, ke)):
        a2.text(a + 0.008, b - 0.022, f"DT{k+1}", fontsize=7.5, color=SUB)
    a2.set_xlim(0.6, 1.0); a2.set_ylim(0.6, 1.0)
    a2.set_xlabel("true controllable share k"); a2.set_ylabel("k from DT energy balance")
    grid(a2, "both"); a2.set_title(f"k from the DT meter (error {th['k_est_abs_err']*100:.1f} pts)", loc="left")
    fig.savefig(f"{OUT}/fig_theft.png"); plt.close(fig)

    # F targeting --------------------------------------------------------------------------
    tg = R["targeting"]
    sh = [s * 100 for s in tg["shares"]]
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    for key, lab, c, mk, ls in (("oracle", "oracle (perfect knowledge)", INK, "D", ":"),
                                ("risk_adjusted", "ML ranking, risk-adjusted", GREEN, "o", "-"),
                                ("targeted", "ML ranking, mean only", BLUE, "s", "--"),
                                ("random", "random invitation", ORANGE, "^", "-")):
        ax.plot(sh, tg[key]["firm_pct"], color=c, lw=1.8, marker=mk, ms=5, ls=ls, label=lab)
        ax.text(sh[-1] + 0.8, tg[key]["firm_pct"][-1], f"{tg[key]['firm_pct'][-1]:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_xlabel("homes enrolled in Stage A (% of homes; half of invited homes accept)")
    ax.set_ylabel("firm flexibility\n(% of DT evening load)")
    ax.set_xticks(sh); ax.set_xlim(sh[0] - 2, sh[-1] + 6); grid(ax)
    ax.set_title("Firm cap-able flexibility on a bad evening (10th percentile), by who is invited", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(f"{OUT}/fig_targeting.png"); plt.close(fig)

    # G how deep a cut each DT can absorb ---------------------------------------------------
    fl = R["floors"]["qr"]
    lad = np.array(fl["ladder_boundary_by_dt"])
    caps = floors.cap_only_boundary(F, flst["qr"]).mean(1) * 100
    batt = floors.ladder_boundary(F, flst["qr"], battery_frac=0.15).mean(1) * 100
    x = np.arange(len(lad)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.bar(x - w, caps, w, color=BLUE, edgecolor="white", lw=1.5, label="caps only")
    ax.bar(x, lad, w, color=GREEN, edgecolor="white", lw=1.5, label="full ladder (relays, inverter shifts, shop trim, caps)")
    ax.bar(x + w, batt, w, color=VIOLET, edgecolor="white", lw=1.5, label="full ladder + battery sized at 15% of DT load")
    ax.axhline(26.5, color=INK, lw=1, ls="--")
    ax.text(len(lad) - 0.5, 27.2, "v2 assumption: 26.5%", ha="right", fontsize=8, color=SUB)
    for k in range(len(lad)):
        ax.text(x[k], lad[k] + 0.6, f"{lad[k]:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"DT{k+1}\nk={F['k'][k]:.2f}" for k in range(len(lad))], fontsize=8)
    ax.set_ylabel("deepest cut absorbed\nwithout rotation (%)"); ax.set_ylim(0, 34); grid(ax)
    ax.set_title("Recalibrated to Indian meter data: absorbable cut per transformer", loc="left")
    ax.legend(fontsize=7.5, loc="upper left", ncol=1)
    fig.savefig(f"{OUT}/fig_boundary.png"); plt.close(fig)

    # H firm flexibility declaration --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    dd = np.arange(len(ff_rows))
    ax.plot(dd, ff_rows[:, 1], color=INK, lw=1.5, marker="o", ms=4, label="actual cap-able flexibility")
    ax.plot(dd, ff_rows[:, 2], color=BLUE, lw=1.4, ls="--", label="forecast median")
    ax.plot(dd, ff_rows[:, 0], color=GREEN, lw=1.8, marker="s", ms=4, label="declared firm value (90% conformal lower bound)")
    ax.set_xlabel("test evening"); ax.set_ylabel("DT3 evening flexibility (kW)"); grid(ax); ax.set_ylim(0, None)
    ax.set_title(f"What Saanjh can promise the DISCOM a day ahead (held on {R['firm_flex']['cover']*100:.0f}% of blocks, all DTs)", loc="left")
    ax.legend(fontsize=8, loc="upper right", ncol=1)
    fig.savefig(f"{OUT}/fig_firm_flex.png"); plt.close(fig)


if __name__ == "__main__":
    main()
