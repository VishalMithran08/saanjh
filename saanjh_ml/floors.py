"""
Saanjh ML component 2 - personal essential floors from meter history.

Problem
  Each home needs a floor that covers its own essentials (lights, fans, TV,
  phone, fridge) but no more: a floor that is too low trips essentials, a
  floor that is too high wastes the transformer's budget and lowers the cut
  Saanjh can absorb. Smart meters report 15-minute averages, which is far too
  coarse for appliance disaggregation (NILM needs about 1 Hz or faster), so
  we do not try to identify appliances.

Method (statistical learning, not NILM)
  1. Quantile regression per home: the tau-quantile of the home's evening
     15-minute load as a linear function of temperature (fans). Low-to-mid
     quantiles track the always-on essentials because discretionary loads
     (cooler, iron, pump, AC) come and go.
  2. A conformal margin learned on a small instrumented panel of homes whose
     true essential load is known (sub-metered or audited, e.g. a Prayas
     eMARC-style sample). Adding the panel's (1 - alpha) quantile of
     "need minus estimate" gives a distribution-free guarantee that about
     (1 - alpha) of homes have their essentials covered.
  3. Policy band: floors are clipped to 300-600 W; homes whose need exceeds
     600 W go to a needs registry (large families, medical equipment).
  A global LightGBM quantile model with home-level summary features is also
  tested, because it needs only two weeks of history (new connections).
"""
import numpy as np
import lightgbm as lgb
import statsmodels.api as sm
from data_gen import EVE

TRAIN_DAYS, CAL_DAYS, TEST_DAYS = (0, 100), (100, 120), (120, 150)
LO, HI = 300.0, 600.0


def evening_obs(F, i, days):
    """Clean evening 15-minute observations for home i: load (W) and block temperature."""
    d0, d1 = days
    L = F["L_obs"][d0:d1][:, EVE, i]
    T = F["W"]["T"][d0:d1][:, EVE]
    ok = ~F["contam"][d0:d1][:, EVE]
    return L[ok], T[ok]


def qr_home(F, i, days, tau):
    y, t = evening_obs(F, i, days)
    if y.size < 30:
        return np.array([np.quantile(y, tau) if y.size else 350.0, 0.0])
    X = sm.add_constant(t.astype(float))
    try:
        return sm.QuantReg(y.astype(float), X).fit(q=tau, max_iter=2000).params
    except Exception:
        return np.array([np.quantile(y, tau), 0.0])


def eve_temp(F, d0, d1):
    return F["W"]["Tfc"][d0:d1][:, EVE].max(1)          # forecast peak evening temperature


def estimate(F, method, tau=0.35, alpha=0.05, panel=None, history=None, seed=0):
    """Return floors (days_test, N) for the test days, plus the panel margin used."""
    N = F["L"].shape[2]
    tr = TRAIN_DAYS if history is None else (TRAIN_DAYS[1] - history, TRAIN_DAYS[1])
    Tt = eve_temp(F, *TEST_DAYS)                        # (Dt,)
    Tc = eve_temp(F, *CAL_DAYS)
    if method == "fixed_400":
        return np.full((Tt.size, N), 400.0), 0.0
    if method == "mean_rule":
        m = np.array([evening_obs(F, i, tr)[0].mean() for i in range(N)])
        return np.clip(np.tile(1.1 * m, (Tt.size, 1)), LO, HI), 0.0
    if method == "oracle":
        return np.clip(F["need"][TEST_DAYS[0]:TEST_DAYS[1]], LO, HI), 0.0
    if method == "qr":
        coef = np.array([qr_home(F, i, tr, tau) for i in range(N)])        # (N, 2)
        raw_t = coef[:, 0][None, :] + coef[:, 1][None, :] * Tt[:, None]
        raw_c = coef[:, 0][None, :] + coef[:, 1][None, :] * Tc[:, None]
    elif method == "global_gbm":
        raw_t, raw_c = _global_gbm(F, tr, tau, Tt, Tc, seed)
    else:
        raise ValueError(method)
    need_c = F["need"][CAL_DAYS[0]:CAL_DAYS[1]]
    s = (need_c - raw_c)[:, panel].ravel()                                 # conformity scores on the panel
    n = s.size
    margin = float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)))
    return np.clip(raw_t + margin, LO, HI), margin


def _home_stats(F, tr):
    d0, d1 = tr
    L = F["L_obs"][d0:d1]
    ok = ~F["contam"][d0:d1]
    eve = np.where(ok[:, EVE, None], L[:, EVE, :], np.nan)
    night = np.where(ok[:, 8:16, None], L[:, 8:16, :], np.nan)            # 02:00-04:00
    q = np.nanquantile(eve.reshape(-1, eve.shape[2]), [0.1, 0.25, 0.5, 0.75], axis=0)
    return np.vstack([q, np.nanmean(night.reshape(-1, night.shape[2]), 0)]).T   # (N, 5)


def _global_gbm(F, tr, tau, Tt, Tc, seed):
    S = _home_stats(F, tr)
    d0, d1 = tr
    N = F["L"].shape[2]
    L = F["L_obs"][d0:d1][:, EVE, :]
    T = F["W"]["T"][d0:d1][:, EVE]
    ok = ~F["contam"][d0:d1][:, EVE]
    dd, bb, ii = np.nonzero(np.broadcast_to(ok[:, :, None], L.shape))
    X = np.column_stack([T[dd, bb], S[ii]]).astype(np.float32)
    y = L[dd, bb, ii]
    m = lgb.LGBMRegressor(objective="quantile", alpha=tau, n_estimators=300, learning_rate=0.05,
                          num_leaves=31, min_child_samples=100, subsample=0.5, subsample_freq=1,
                          verbose=-1, random_state=seed)
    m.fit(X, y)
    pred = lambda Tv: m.predict(np.column_stack([np.repeat(Tv, N), np.tile(S, (Tv.size, 1))]).astype(np.float32)).reshape(Tv.size, N)
    return pred(Tt), pred(Tc)


def evaluate(F, floors, homes=None):
    """Score floors on the test days; `homes` picks the homes the floors cover (all by default)."""
    need = F["need"][TEST_DAYS[0]:TEST_DAYS[1]]
    if homes is not None:
        need = need[:, homes]
    covered = floors >= need
    in_band = need <= HI
    return dict(cover_all=float(covered.mean()),
                cover_in_band=float(covered[in_band].mean()),
                excess_w=float(np.clip(floors - need, 0, None).mean()),
                floor_mean_w=float(floors.mean()), need_mean_w=float(need.mean()),
                share_need_above_600=float((~in_band).mean()))


def cap_only_boundary(F, floors, uncontrolled=None):
    """Deepest feeder cut met with every home held at its floor and nothing else (no relays, storage).
    Per DT: 1 - (sum_i min(evening load, floor) + shops + critical + uncontrolled) / evening load."""
    d0, d1 = TEST_DAYS
    L = F["L"][d0:d1][:, EVE, :]                                          # latent W
    capped = np.minimum(L, floors[:, None, :])
    out = []
    for j in range(len(F["sizes"])):
        sel = F["dt_of"] == j
        unc = F["unmet"][d0:d1][:, EVE, j] if uncontrolled is None else uncontrolled[:, :, j]
        rest = F["shops"][d0:d1][:, EVE, j] + F["crit"][d0:d1][:, EVE, j] + unc
        total = F["latent"][d0:d1][:, EVE, j]
        hold = (capped[:, :, sel].sum(2) / 1000.0 + rest) * 1.04
        out.append(1 - hold.mean(1) / total.mean(1))
    return np.array(out)                                                    # (J, days)


def run(F, seed=0, panel_size=40):
    rng = np.random.default_rng(seed)
    N = F["L"].shape[2]
    panel = rng.choice(N, panel_size, replace=False)
    others = np.setdiff1d(np.arange(N), panel)
    res, floors_store = {}, {}
    for name, kw in (("fixed_400", {}), ("mean_rule", {}), ("qr", dict(tau=0.35)),
                     ("global_gbm", dict(tau=0.35)), ("oracle", {}),
                     ("qr_14d_history", dict(tau=0.35, history=14)), ("global_gbm_14d_history", dict(tau=0.35, history=14))):
        meth = name.replace("_14d_history", "")
        f, margin = estimate(F, meth, panel=panel, seed=seed, **kw)
        r = evaluate(F, f[:, others], homes=others) if f.ndim == 2 else evaluate(F, f)
        Fsub = None
        bnd = cap_only_boundary(F, f)
        r.update(margin_w=margin, cap_only_boundary_pct=float(np.median(bnd.mean(1)) * 100))
        res[name] = r
        floors_store[name] = f
    return res, floors_store, panel


if __name__ == "__main__":
    import json, time
    from data_gen import feeder
    t0 = time.time()
    F = feeder()
    res, _, _ = run(F)
    for k, v in res.items():
        print(f"{k:24s}", {a: round(b, 3) for a, b in v.items()})
    json.dump(res, open("floors_results.json", "w"), indent=1)
    print("time", round(time.time() - t0, 1), "s")
