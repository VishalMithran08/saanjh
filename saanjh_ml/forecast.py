"""
Saanjh ML component 1 - day-ahead probabilistic forecaster for each DT.

What it does
  Forecasts tomorrow's load for every DT in 15-minute blocks as quantiles
  (10th, 50th, 90th percentile), so the planner knows both the expected load
  and how wrong it might be.

Why these choices (see the design PDF for sources)
  * Global LightGBM quantile model: strong, CPU-cheap baseline for LV feeders
    (Hertel et al. 2026: within 10% of the best Transformer on 200 LV feeders);
    Chronos-2 is kept as a zero-shot challenger for later.
  * Censoring-aware training: outage blocks are not demand, they are missing
    demand; the surge after restoration (cold-load pickup, inverter recharge)
    is not normal demand either. Both are masked and imputed instead of
    learned (censored-data literature; Tobit-style losses).
  * Conformalized quantile regression (Romano et al. 2019) gives intervals with
    a finite-sample coverage guarantee; adaptive conformal inference
    (Gibbs and Candes 2021) keeps coverage under seasonal drift.
  * Feeder totals are built by resampling DT errors jointly by date, so the
    feeder interval respects the correlation between DTs (Ben Taieb, Taylor
    and Hyndman 2021: allocation down a hierarchy needs coherent forecasts).
"""
import numpy as np
import lightgbm as lgb
from data_gen import B, PLAN

QS = (0.1, 0.5, 0.9)
TRAIN, CAL, TEST = (9, 100), (100, 120), (120, 150)
FEATS = ["block", "dow", "dt", "homes", "temp_fc", "tmax_fc", "tmax_d2", "lag_d2", "lag_d7",
         "mean_d2_d8", "daymean_d2", "evemean_d2"]


def features(Y, W, sizes, days):
    J = Y.shape[2]
    d, b, j = (a.ravel() for a in np.meshgrid(np.asarray(days), np.arange(B), np.arange(J), indexing="ij"))
    per = Y / sizes[None, None, :]
    m7 = np.mean([per[d - k, b, j] for k in range(2, 9)], axis=0)
    X = np.column_stack([b, W["dow"][d], j, sizes[j], W["Tfc"][d, b], W["tmax_fc"][d], W["tmax"][d - 2],
                         per[d - 2, b, j], per[d - 7, b, j], m7, per.mean(1)[d - 2, j],
                         per[:, PLAN, :].mean(1)[d - 2, j]]).astype(np.float32)
    return X, d, b, j


def fit_quantiles(X, y, seed=0):
    models = {}
    for q in QS:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=400, learning_rate=0.05,
                              num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.9, verbose=-1, random_state=seed)
        m.fit(X, y, categorical_feature=[2])
        models[q] = m
    return models


def predict(models, X):
    P = np.column_stack([models[q].predict(X) for q in QS])
    return np.sort(P, axis=1)                                   # no quantile crossing


def impute_series(observed, mask, W, sizes, iters=2):
    """Replace masked blocks with model predictions, using past information only via lags."""
    D, _, J = observed.shape
    Y = observed.copy()
    M = np.broadcast_to(mask[:, :, None], Y.shape)
    # start: same block, mean of up to 7 previous clean days
    for dd in range(D):
        for bb in np.nonzero(mask[dd])[0]:
            prev = [Y[x, bb] for x in range(max(0, dd - 7), dd) if not mask[x, bb]]
            Y[dd, bb] = np.mean(prev, 0) if prev else observed[~mask[:, bb], bb].mean(0)
    days_all = np.arange(9, D)
    for _ in range(iters):
        X, d, b, j = features(Y, W, sizes, days_all)
        clean = ~M[d, b, j]
        tr = clean & (d >= TRAIN[0]) & (d < TRAIN[1])
        med = lgb.LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=400, learning_rate=0.05,
                                num_leaves=31, min_child_samples=40, verbose=-1, random_state=1)
        med.fit(X[tr], (observed[d, b, j] / sizes[j])[tr], categorical_feature=[2])
        fill = ~clean
        Y[d[fill], b[fill], j[fill]] = med.predict(X[fill]) * sizes[j[fill]]
    return Y


def cqr_threshold(scores, alpha):
    n = scores.size
    return np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))


def run(F, alpha=0.2, seed=0):
    W, sizes, obs, lat, mask = F["W"], F["sizes"].astype(np.float32), F["observed"], F["latent"], F["contam"]
    D, _, J = obs.shape
    days_cal, days_test = np.arange(*CAL), np.arange(*TEST)
    res = {}
    store = {}
    for name in ("naive", "aware"):
        Y = obs if name == "naive" else impute_series(obs, mask, W, sizes)
        X, d, b, j = features(Y, W, sizes, np.arange(TRAIN[0], D))
        y_obs = obs[d, b, j] / sizes[j]
        tr = (d < TRAIN[1]) if name == "naive" else ((d < TRAIN[1]) & ~mask[d, b])
        models = fit_quantiles(X[tr], y_obs[tr], seed)
        P = predict(models, X) * sizes[j][:, None]
        store[name] = dict(P=P, d=d, b=b, j=j, models=models)
        ev = np.isin(d, days_test) & np.isin(b, PLAN)
        truth = lat[d, b, j][ev]
        p = P[ev]
        res[name] = dict(
            mae_kw=float(np.abs(p[:, 1] - truth).mean()),
            bias_pct=float((p[:, 1] - truth).mean() / truth.mean() * 100),
            cover_raw=float(((truth >= p[:, 0]) & (truth <= p[:, 2])).mean()),
            width_raw_kw=float((p[:, 2] - p[:, 0]).mean()),
            pinball=float(np.mean([np.mean(np.maximum(q * (truth - p[:, k]), (q - 1) * (truth - p[:, k])))
                                   for k, q in enumerate(QS)])))
        # bias on the evenings right after an outage (lags are corrupted there)
        after = np.isin(d, days_test) & np.isin(b, PLAN) & mask[d - 2].any(1)
        res[name]["bias_after_outage_pct"] = float((P[after, 1] - lat[d, b, j][after]).mean() / lat[d, b, j][after].mean() * 100)
        res[name]["mae_pct"] = res[name]["mae_kw"] / float(truth.mean()) * 100

    # seasonal-naive baseline: mean of the same block on the last 7 clean days (d-8..d-2)
    sn = []
    for dd in days_test:
        for bb in PLAN:
            prev = [obs[x, bb] for x in range(dd - 8, dd - 1) if not mask[x, bb]]
            sn.append((np.mean(prev, 0) if prev else obs[dd - 7, bb], lat[dd, bb]))
    sn_pred = np.array([s[0] for s in sn]).ravel(); sn_true = np.array([s[1] for s in sn]).ravel()
    res["seasonal_naive"] = dict(mae_kw=float(np.abs(sn_pred - sn_true).mean()),
                                 bias_pct=float((sn_pred - sn_true).mean() / sn_true.mean() * 100),
                                 mae_pct=float(np.abs(sn_pred - sn_true).mean() / sn_true.mean() * 100))

    # conformal calibration of the aware model on clean calibration blocks
    A = store["aware"]
    d, b, j, P = A["d"], A["b"], A["j"], A["P"]
    cal = np.isin(d, days_cal) & np.isin(b, PLAN) & ~mask[d, b]
    y = obs[d, b, j]
    scores = np.maximum(P[cal, 0] - y[cal], y[cal] - P[cal, 2])
    thr = cqr_threshold(scores, alpha)
    ev = np.isin(d, days_test) & np.isin(b, PLAN)
    truth = lat[d, b, j][ev]
    lo, hi = P[ev, 0] - thr, P[ev, 2] + thr
    res["aware"]["cover_cqr"] = float(((truth >= lo) & (truth <= hi)).mean())
    res["aware"]["width_cqr_kw"] = float((hi - lo).mean())
    res["aware"]["cqr_threshold_kw"] = float(thr)

    # adaptive conformal inference, updated each day from clean observed blocks only
    a_t, gamma, pool = alpha, 0.05, list(scores)
    cover_aci, width_aci, alphas = [], [], []
    for dd in days_test:
        sel = (d == dd) & np.isin(b, PLAN)
        t_ = np.quantile(pool, float(np.clip(1 - a_t, 0, 1)))
        l_, h_ = P[sel, 0] - t_, P[sel, 2] + t_
        tr_ = lat[dd, b[sel], j[sel]]
        cover_aci.append(((tr_ >= l_) & (tr_ <= h_)).mean()); width_aci.append((h_ - l_).mean()); alphas.append(a_t)
        cl = ~mask[dd, b[sel]]
        if cl.any():
            yo = obs[dd, b[sel], j[sel]][cl]
            s_ = np.maximum(P[sel, 0][cl] - yo, yo - P[sel, 2][cl])
            err = float(np.mean(s_ > t_))
            a_t = a_t + gamma * (alpha - err)
            pool.extend(s_.tolist())
    res["aware"]["cover_aci"] = float(np.mean(cover_aci))
    res["aware"]["width_aci_kw"] = float(np.mean(width_aci))

    # feeder-level coherence: three ways to turn DT forecasts into a feeder interval
    med = np.zeros((D, B, J), np.float32)
    med[d, b, j] = P[:, 1]
    lo_dt = np.zeros((D, B, J), np.float32); hi_dt = np.zeros((D, B, J), np.float32)
    lo_dt[d, b, j] = P[:, 0] - thr; hi_dt[d, b, j] = P[:, 2] + thr
    rng = np.random.default_rng(seed)
    cov = {"sum_of_dt_intervals": [], "independent": [], "joint_by_date": []}
    wid = {k: [] for k in cov}
    for dd in days_test:
        for bb in PLAN:
            truth_f = lat[dd, bb].sum()
            l_, h_ = lo_dt[dd, bb].sum(), hi_dt[dd, bb].sum()
            cov["sum_of_dt_intervals"].append(l_ <= truth_f <= h_); wid["sum_of_dt_intervals"].append(h_ - l_)
            pool_days = [x for x in days_cal for bb2 in (bb - 1, bb, bb + 1)
                         if 0 <= bb2 < B and not mask[x, bb2]]
            pool_blocks = [bb2 for x in days_cal for bb2 in (bb - 1, bb, bb + 1) if 0 <= bb2 < B and not mask[x, bb2]]
            R = np.array([obs[x, bb2] - med[x, bb2] for x, bb2 in zip(pool_days, pool_blocks)])   # (n, J)
            S = 400
            joint = R[rng.integers(0, len(R), S)].sum(1)
            indep = R[rng.integers(0, len(R), (S, J)), np.arange(J)[None, :]].sum(1)
            for key, samp in (("joint_by_date", joint), ("independent", indep)):
                ql, qh = np.quantile(med[dd, bb].sum() + samp, [alpha / 2, 1 - alpha / 2])
                cov[key].append(ql <= truth_f <= qh); wid[key].append(qh - ql)
    res["feeder"] = {k: dict(cover=float(np.mean(cov[k])), width_kw=float(np.mean(wid[k]))) for k in cov}
    res["importance"] = dict(zip(FEATS, store["aware"]["models"][0.5].booster_.feature_importance("gain").round(0).tolist()))
    return res, store


if __name__ == "__main__":
    import json, time
    from data_gen import feeder
    t0 = time.time()
    F = feeder()
    res, _ = run(F)
    print(json.dumps({k: v for k, v in res.items() if k != "importance"}, indent=1))
    print("time", round(time.time() - t0, 1), "s")
