"""
Saanjh ML component 4 - whom to invite to the voluntary Stage A.

Stage A depends on opt-in caps, so which homes are invited decides how much
firm flexibility it delivers. Kwac and Rajagopal (2016) frame recruitment as
a stochastic knapsack: pick homes that maximise expected response while
penalising uncertainty. Here a home's response is its evening load above its
own floor (what a cap can trim), learned from meter history, and the risk
term is its day-to-day variability.

Assumption: half of invited homes accept, independently of their flexibility.
"""
import numpy as np
from data_gen import EVE

TRAIN, TEST = (0, 100), (120, 150)


def run(F, floors_test, shares=(0.1, 0.2, 0.3, 0.4), accept=0.5, lam=0.5, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    N = F["L"].shape[2]
    fbar = floors_test.mean(0)
    L_tr = F["L_obs"][TRAIN[0]:TRAIN[1]][:, EVE, :]
    ok = ~F["contam"][TRAIN[0]:TRAIN[1]][:, EVE]
    flex_tr = np.where(ok[:, :, None], np.clip(L_tr - fbar[None, None, :], 0, None), np.nan)
    daily = np.nanmean(flex_tr, 1)                                       # (days, N) W
    phi_hat, sig_hat = np.nanmean(daily, 0), np.nanstd(daily, 0)
    L_te = F["L"][TEST[0]:TEST[1]][:, EVE, :]
    flex_te = np.clip(L_te - floors_test[:, None, :], 0, None).mean(1)  # (test days, N) W
    phi = flex_te.mean(0)
    dt = F["dt_of"]
    J = len(F["sizes"])
    load = F["latent"][TEST[0]:TEST[1]][:, EVE, :].mean((0, 1))         # kW per DT
    scores = {"targeted": phi_hat, "risk_adjusted": phi_hat - lam * sig_hat, "oracle": phi}
    out = {k: {"mean_pct": [], "firm_pct": []} for k in ("random", "targeted", "risk_adjusted", "oracle")}
    for s in shares:
        acc = {k: {"mean": [], "firm": []} for k in out}
        for r in range(reps):
            enrolled = {}
            for k in out:
                chosen = []
                for j in range(J):
                    idx = np.nonzero(dt == j)[0]
                    n_inv = int(round(min(1.0, s / accept) * idx.size))
                    if k == "random":
                        inv = rng.choice(idx, n_inv, replace=False)
                    else:
                        inv = idx[np.argsort(-scores[k][idx])[:n_inv]]
                    chosen.append(inv[rng.random(inv.size) < accept])
                enrolled[k] = chosen
            for k, chosen in enrolled.items():
                per_dt = np.stack([flex_te[:, c].sum(1) / 1000.0 for c in chosen], 1)    # (days, J) kW
                acc[k]["mean"].append(float(np.mean(per_dt.mean(0) / load)) * 100)
                acc[k]["firm"].append(float(np.mean(np.quantile(per_dt, 0.1, axis=0) / load)) * 100)
        for k in out:
            out[k]["mean_pct"].append(float(np.mean(acc[k]["mean"])))
            out[k]["firm_pct"].append(float(np.mean(acc[k]["firm"])))
    out["shares"] = list(shares)
    # how concentrated is flexibility? share of all evening flex held by the top 20% of homes
    top = np.argsort(-phi)[: int(0.2 * N)]
    out["top20_share_of_flex"] = float(phi[top].sum() / phi.sum())
    out["rank_corr_pred_vs_actual"] = float(np.corrcoef(np.argsort(np.argsort(phi_hat)), np.argsort(np.argsort(phi)))[0, 1])
    return out
