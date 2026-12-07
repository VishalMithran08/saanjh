"""
Saanjh ML component 3 - theft and non-technical-loss (NTL) screener.

Why it matters to Saanjh
  The v2 stress test showed that the controllable share k of a DT's load
  moves the absorbable cut more than anything else: bypassed load cannot be
  capped. Finding bypass raises k on the feeders Saanjh will run on.

What is new compared with most published theft detectors
  Most papers (e.g. the SGCC benchmark, 42,372 customers) use only each
  customer's own consumption. Indian RDSS feeders also get DT meters, so we
  add an energy-balance signal: the DT's unexplained energy (DT meter minus the
  sum of customer meters, shops and expected losses) and how a customer's own
  shortfall co-moves with it. Jokar et al. (2016) combined area meters with
  consumption patterns in the same spirit.

Attack models
  The six standard false-reading patterns of Jokar, Arianpoo and Leung (2016):
  h1 scale all readings, h2 zero readings in a daily window (bypass), h3 scale
  each reading randomly, h4 random fraction of the daily mean, h5 report the
  daily mean (flatten), h6 reverse the day's order. h5 and h6 do not lower the
  day's energy; they only move it in time (relevant under ToD tariffs).
"""
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from data_gen import EVE

P_ATT = [0.25, 0.25, 0.15, 0.15, 0.10, 0.10]
ATT_NAMES = ["h1 scale", "h2 bypass window", "h3 random scale", "h4 random mean", "h5 flatten", "h6 reverse"]
REF, REC = (0, 40), (111, 150)


def inject(F, seed=0):
    rng = np.random.default_rng(seed)
    X = F["L_obs"]
    D, B, N = X.shape
    k = F["k"][F["dt_of"]]
    thief = rng.random(N) < 0.04 + 0.4 * (1 - k)               # more theft where hooking is common
    start = rng.integers(40, 111, N)
    att = rng.choice(6, N, p=P_ATT)
    R = X.copy()
    for i in np.nonzero(thief)[0]:
        s, x, a = start[i], X[start[i]:, :, i], att[i]
        if a == 0:
            R[s:, :, i] = x * rng.uniform(0.2, 0.8)
        elif a == 1:
            m = np.ones(B, np.float32); st = rng.integers(68, 84); m[st:st + rng.integers(8, 24)] = 0
            R[s:, :, i] = x * m[None, :]
        elif a == 2:
            R[s:, :, i] = x * rng.uniform(0.2, 0.8, x.shape)
        elif a == 3:
            R[s:, :, i] = x.mean(1, keepdims=True) * rng.uniform(0.2, 0.8, x.shape)
        elif a == 4:
            R[s:, :, i] = np.repeat(x.mean(1, keepdims=True), B, 1)
        else:
            R[s:, :, i] = x[:, ::-1]
    bypass = np.isin(att, [0, 1, 2, 3]) & thief                 # physical bypass: the limiter cannot cap it
    return R.astype(np.float32), thief, start, att, bypass


def dt_residual(F, R, seed=1):
    """Unexplained DT energy (kW) per block: DT meter - customer meters - shops - critical - 4% losses."""
    rng = np.random.default_rng(seed)
    J = len(F["sizes"])
    meter = F["observed"] * (1 + rng.normal(0, 0.005, F["observed"].shape)).astype(np.float32)
    rec = np.stack([R[:, :, F["dt_of"] == j].sum(2) / 1000.0 for j in range(J)], 2)
    on = (~F["outage"])[:, :, None]
    metered = rec + (F["shops"] + F["crit"]) * on
    return meter - metered * 1.04, metered


def features(F, R, res, metered):
    D, B, N = R.shape
    ok = ~F["contam"]
    dt = F["dt_of"]
    J = len(F["sizes"])
    m = np.where(ok[:, :, None], R, np.nan)
    def win_mean(a, w): return np.nanmean(a[w[0]:w[1]], axis=(0, 1))
    mean_ref, mean_rec = win_mean(m, REF), win_mean(m, REC)
    ratio = mean_rec / np.maximum(mean_ref, 1)
    rel_ratio = ratio / np.array([np.median(ratio[dt == j]) for j in range(J)])[dt]
    daily = np.nanmean(m, 1)                                              # (D, N)
    cv_rec = np.nanstd(daily[REC[0]:REC[1]], 0) / np.maximum(np.nanmean(daily[REC[0]:REC[1]], 0), 1)
    zero_rec = np.nanmean((m[REC[0]:REC[1]] < 5).astype(float) + 0 * m[REC[0]:REC[1]], axis=(0, 1))
    eve_share = lambda w: np.nanmean(m[w[0]:w[1]][:, EVE], axis=(0, 1)) / np.maximum(win_mean(m, w), 1)
    d_eve = eve_share(REC) - eve_share(REF)
    prof = lambda w: np.nanmean(m[w[0]:w[1]], axis=0)                    # (B, N)
    pa, pb = prof(REF), prof(REC)
    pa_c, pb_c = pa - pa.mean(0), pb - pb.mean(0)
    prof_corr = (pa_c * pb_c).sum(0) / np.sqrt((pa_c ** 2).sum(0) * (pb_c ** 2).sum(0) + 1e-9)
    rough = lambda w: np.nanmean(np.abs(np.diff(m[w[0]:w[1]], axis=1)), axis=(0, 1)) / np.maximum(win_mean(m, w), 1)
    rough_ratio = rough(REC) / np.maximum(rough(REF), 1e-3)
    tmax = F["W"]["tmax"]
    def slope(w):
        t = tmax[w[0]:w[1]] - tmax[w[0]:w[1]].mean(); y = daily[w[0]:w[1]]
        return np.nansum(t[:, None] * (y - np.nanmean(y, 0)), 0) / (t ** 2).sum()
    s_ref, s_rec = slope(REF), slope(REC)
    temp_ratio = (s_rec / np.maximum(np.abs(s_ref), 0.5))
    temp_rel = temp_ratio / np.array([np.median(temp_ratio[dt == j]) for j in range(J)])[dt]
    p5p50 = np.nanquantile(m[REC[0]:REC[1]].reshape(-1, N), 0.05, 0) / np.maximum(np.nanquantile(m[REC[0]:REC[1]].reshape(-1, N), 0.5, 0), 1)
    cons = np.column_stack([rel_ratio, cv_rec, zero_rec, d_eve, prof_corr, rough_ratio, temp_rel, p5p50])
    # energy balance: DT residual (with its hooking part proportional to load removed) and co-movement
    res_d = np.where(ok[:, :, None], res, np.nan)
    met_d = np.where(ok[:, :, None], metered, np.nan)
    r_day, mt_day = np.nanmean(res_d, 1), np.nanmean(met_d, 1)            # (D, J)
    r_adj = np.zeros_like(r_day)
    for j in range(J):
        a, b = REF
        beta = np.nansum(r_day[a:b, j] * mt_day[a:b, j]) / np.nansum(mt_day[a:b, j] ** 2)
        r_adj[:, j] = r_day[:, j] - beta * mt_day[:, j]
    dt_shift = (np.nanmean(r_adj[REC[0]:REC[1]], 0) - np.nanmean(r_adj[REF[0]:REF[1]], 0)) / np.nanmean(mt_day, 0)
    scale = mt_day / np.nanmean(mt_day[REF[0]:REF[1]], 0)                # DT-wide trend
    expected = mean_ref[None, :] * scale[:, dt]
    gap = expected - daily                                                 # (D, N)
    comove = np.zeros(N)
    for i in range(N):
        g, r = gap[:, i], r_adj[:, dt[i]]
        okk = ~np.isnan(g) & ~np.isnan(r)
        gc, rc = g[okk] - g[okk].mean(), r[okk] - r[okk].mean()
        comove[i] = (gc * rc).sum() / np.sqrt((gc ** 2).sum() * (rc ** 2).sum() + 1e-9)
    bal = np.column_stack([dt_shift[dt], comove])
    return np.nan_to_num(cons), np.nan_to_num(bal)


def evaluate(scores, y, budget=0.05):
    k = max(1, int(round(budget * y.size)))
    top = np.argsort(-scores)[:k]
    return dict(auc=float(roc_auc_score(y, scores)), precision_at_5=float(y[top].mean()),
                recall_at_5=float(y[top].sum() / max(1, y.sum())))


def run(F, seed=0):
    R, thief, start, att, bypass = inject(F, seed)
    res, metered = dt_residual(F, R)
    cons, bal = features(F, R, res, metered)
    dt = F["dt_of"]
    y = thief.astype(int)
    out = {"n_thieves": int(y.sum()), "theft_rate": float(y.mean())}
    folds = [np.isin(dt, [0, 2, 4]), np.isin(dt, [1, 3, 5])]           # train on three DTs, test on the other three
    preds = {k: np.zeros(y.size) for k in ("isolation_forest", "gbm_consumption", "gbm_plus_balance")}
    for tr in folds:
        te = ~tr
        Xc = (cons - cons[tr].mean(0)) / (cons[tr].std(0) + 1e-9)
        iso = IsolationForest(n_estimators=300, random_state=seed).fit(Xc[tr])
        preds["isolation_forest"][te] = -iso.score_samples(Xc[te])
        for name, Xf in (("gbm_consumption", cons), ("gbm_plus_balance", np.column_stack([cons, bal]))):
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1,
                                   random_state=seed, scale_pos_weight=float((1 - y[tr]).sum() / max(1, y[tr].sum())))
            m.fit(Xf[tr], y[tr])
            preds[name][te] = m.predict_proba(Xf[te])[:, 1]
    for name, p in preds.items():
        out[name] = evaluate(p, y)
    # recall by attack type for the best model at a 5% inspection budget
    p = preds["gbm_plus_balance"]
    top = np.zeros(y.size, bool); top[np.argsort(-p)[:int(round(0.05 * y.size))]] = True
    out["recall_by_attack"] = {ATT_NAMES[a]: float((top & thief & (att == a)).sum() / max(1, (thief & (att == a)).sum()))
                               for a in range(6)}
    # what inspecting the top 5% does to the uncontrollable load in the evening window
    Xo = F["L_obs"]
    d0, d1 = 120, 150
    stolen = np.clip(Xo[d0:d1][:, EVE] - R[d0:d1][:, EVE], 0, None) * bypass[None, None, :]     # W
    rnd = np.zeros(y.size, bool); rnd[np.random.default_rng(seed).choice(y.size, top.sum(), replace=False)] = True
    J = len(F["sizes"])
    def unc(mask_found):
        s = stolen * (~mask_found)[None, None, :]
        return np.stack([s[:, :, dt == j].sum(2) / 1000.0 for j in range(J)], 2)
    out["stolen_eve_kw_per_dt"] = float(stolen.sum(2).mean() / 1000.0 / J)
    out["stolen_recovered_share_ml"] = float(1 - unc(top).sum() / max(1e-9, unc(np.zeros(y.size, bool)).sum()))
    out["stolen_recovered_share_random"] = float(1 - unc(rnd).sum() / max(1e-9, unc(np.zeros(y.size, bool)).sum()))
    store = dict(R=R, thief=thief, att=att, bypass=bypass, preds=preds, top=top, rnd=rnd,
                 unc_none=unc(np.zeros(y.size, bool)), unc_ml=unc(top), unc_random=unc(rnd), y=y)
    return out, store


if __name__ == "__main__":
    import json, time
    from data_gen import feeder
    t0 = time.time()
    F = feeder()
    out, _ = run(F)
    print(json.dumps(out, indent=1))
    print("time", round(time.time() - t0, 1), "s")
