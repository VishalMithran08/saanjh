"""
Saanjh ML component - two promises, one self-correcting rule.

Saanjh shares a shortage by giving every home a power limit that never goes below the home's
essential floor. Two margins in that plan used to be set by hand: the margin on the transformer's
limit, and the margin on each home's floor. Hand-set margins go wrong when the weather turns, when
people tire of warnings, or when meter commands stop arriving. Here both correct themselves:

    after a miss      the margin goes up   by step x (1 - aim)
    after a success   the margin goes down by step x aim           aim = 4 %, so up 24 times faster

The ups and downs can only balance when 4 cases in 100 are misses, so the rule steers itself there.

Promise 1, to the grid:  each transformer stays within the limit Saanjh accepted in at least 95 % of
                         15-minute blocks. A miss is read from the transformer's own meter.
Promise 2, to each home: the home keeps its essentials on at least 95 % of the evenings it is limited.
                         A miss is a free missed call, counted only if the meter shows the home was at
                         its limit. A few limited homes are phoned every evening to learn how many short
                         homes really call, and the aim is scaled by that share.
Honest refusal:          if both promises cannot be kept tonight, Saanjh says so at 6 pm and gives the
                         kW it is short, so the DISCOM can find them elsewhere.

Why it is a guarantee: if a large enough margin always prevents a miss, then for ANY weather, forecast
error or lost command, over n updates,
    average miss rate <= aim + (range of the margin + step) / (step x n).
This is adaptive conformal inference (Gibbs and Candes, 2021) used as a controller (Lekeufack et al.,
"Conformal decision theory", 2023). The closest use in power systems we found is the voltage-control
margin of Tekumalla and Pullaguram (2026). What we add is the rule on both sides of a shortage at once.

This is a SIMULATION on the project's synthetic feeder (data_gen.py). It has not run on real meters.
"""
import numpy as np
import lightgbm as lgb
from data_gen import EVE, B, feeder
from floors import qr_home, eve_temp
from forecast import features, impute_series

DAY0, DAY1 = 60, 150              # 90 shortage evenings, 30 April to 28 July, across the monsoon onset
T = EVE.size                      # 12 blocks of 15 minutes, 19:00-22:00
PRE = np.arange(68, 71)           # 17:00-17:45, measured just before the 6 pm plan
LO, HI = 300.0, 600.0             # policy band for the starting floors (W), as in floors.py
CEILING = 800.0                   # confirmed calls can lift a home's floor up to this
LOSS = 1.04                       # LT and DT losses, as in data_gen.py
FREE = 1e5                        # "no limit"

ASSUME = dict(
    cut=(0.02, 0.10),             # tonight the DISCOM has 2-10 % less than it would normally plan for (its 95 % band)
    refresh=0.7,                  # share of the 17:00-17:45 forecast error carried into the 6 pm plan
    link_good=0.985, link_poor=0.65, share_poor=0.15,   # chance that a meter can be reached this evening
    follow=(0.90, 0.75),          # share of reached homes that follow the limit: first to last evening
    bad_network=(100, 114, 0.75), # two weeks of poor mobile network: every link is multiplied by this
    calls=0.80,                   # share of homes left short that give the missed call
    phoned=0.05, answer=0.70,     # share of limited homes phoned each evening, and share that answer
    recon_err=0.03,               # error in rebuilding the unrestricted load of a limited evening
    planner_response=0.84,        # what the planner assumes: 93.5 % reachable x 90 % follow
    nudge_ok=0.92,                # only with correct=True: chance that a mid-evening command lands (15-45 min late)
)


class SelfCorrectingMargin:
    """margin <- margin + step * (missed - aim), kept inside [lo, hi]. Works on arrays."""

    def __init__(self, start, step, aim=0.04, lo=-np.inf, hi=np.inf):
        self.m = np.array(start, dtype=float)
        self.step, self.aim, self.lo, self.hi = step, aim, lo, hi

    def update(self, missed, tested=True):
        new = np.clip(self.m + self.step * (np.asarray(missed, float) - self.aim), self.lo, self.hi)
        self.m = np.where(tested, new, self.m)
        return self.m

    def bound(self, n, start):
        """Worst average miss rate possible after n updates, if a margin of hi - step always prevents a miss."""
        return self.aim + (self.hi - start) / (self.step * np.maximum(np.asarray(n, float), 1.0))


# ------------------------------------------------------------------ inputs shared by every policy
def day_ahead(F, rng, qs=(0.5, 0.7, 0.95), every=15, cal=20):
    """Day-ahead quantiles of each DT's unrestricted load (kW), retrained every 15 days from day 60.
    Days 40-59 are forecast too, by a model trained before them, to measure a fixed margin once."""
    W, sizes, lat = F["W"], F["sizes"].astype(np.float32), F["latent"]
    D, _, J = lat.shape
    Y = impute_series(F["observed"], F["contam"], W, sizes)
    Y[DAY0:] = lat[DAY0:] * (1 + rng.normal(0, ASSUME["recon_err"], (D - DAY0, 1, J)))
    X, d, b, j = features(Y, W, sizes, np.arange(9, D))
    keep = np.isin(b, np.arange(PRE[0], EVE[-1] + 1))
    X, d, b, j = X[keep], d[keep], b[keep], j[keep]
    y = Y[d, b, j] / sizes[j]
    out = np.zeros((D, B, J, len(qs)), np.float32)
    for s, e in [(DAY0 - cal, DAY0)] + [(s, s + every) for s in range(DAY0, DAY1, every)]:
        tr, te = d < s - 1, (d >= s) & (d < e)
        P = []
        for q in qs:
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=300, learning_rate=0.05, num_leaves=31,
                                  min_child_samples=40, subsample=0.8, subsample_freq=1, verbose=-1, random_state=1, n_jobs=1)
            m.fit(X[tr], y[tr], categorical_feature=[2])
            P.append(m.predict(X[te]) * sizes[j[te]])
        out[d[te], b[te], j[te]] = np.sort(np.column_stack(P), 1)
    return out


def start_floors(F, panel, tau=0.35, alpha=0.05):
    """Floors as Saanjh set them until now: one regression per home plus a margin from 40 sub-metered homes."""
    N = F["L"].shape[2]
    coef = np.array([qr_home(F, i, (9, DAY0 - 15), tau) for i in range(N)])
    temp = eve_temp(F, 0, F["L"].shape[0])
    raw = np.maximum(coef[:, 0][None] + coef[:, 1][None] * temp[:, None], 50.0)        # (D, N)
    s = (F["need"][DAY0 - 15:DAY0] - raw[DAY0 - 15:DAY0])[:, panel].ravel()
    return raw, float(np.quantile(s, min(1.0, np.ceil((s.size + 1) * (1 - alpha)) / s.size)))


def world(seed=7, mix=None, **change):
    """One synthetic summer plus every random event, so all policies face the same evenings."""
    A = dict(ASSUME, **change)
    F = feeder(seed=seed, mix=mix)
    rng = np.random.default_rng(1000 + seed)
    D, _, N = F["L"].shape
    J = len(F["sizes"])
    full = day_ahead(F, rng)
    fc, kw = full[:, EVE], F["latent"][9:DAY0][:, EVE].mean((0, 1))
    supply = (1 - rng.uniform(*A["cut"], (D, 1, 1))) * fc[..., 2]                      # what the DISCOM can give tonight
    seen = F["latent"][:, PRE].mean(1) / np.maximum(full[..., 0][:, PRE].mean(1), 1e-6) - 1     # 17:00-17:45 error
    fresh = 1 + A["refresh"] * np.clip(seen, -0.3, 0.3)                                # (D, J), used at 6 pm
    cal = np.arange(DAY0 - 20, DAY0)
    ok = ~F["contam"][cal][:, np.r_[PRE, EVE]].any(1)
    err = (F["latent"][cal][:, EVE] - fc[cal][..., 0] * fresh[cal][:, None])[ok] / kw
    link = np.where(rng.random(N) < A["share_poor"], A["link_poor"], A["link_good"])
    net = np.ones(D)
    a, b, f = A["bad_network"]
    net[a:b] = f
    follow = np.interp(np.arange(D), [DAY0, DAY1 - 1], A["follow"])
    raw, fixed = start_floors(F, rng.choice(N, 40, replace=False))
    clean = [d for d in range(DAY0 - 1, 8, -1) if not F["contam"][d, EVE].any()][:14]
    return dict(A=A, F=F, fc=fc, fresh=fresh, once=np.quantile(err.reshape(-1, J), 0.95, axis=0), supply=supply,
                raw=raw, fixed=fixed, J=J, N=N, dt=F["dt_of"], kw=kw,
                reached=rng.random((D, N)) < link[None] * net[:, None], follows=rng.random((D, N)) < follow[:, None],
                nudge=rng.random((D, 3, N)) < A["nudge_ok"], late=rng.integers(1, 4, (D, 3, N)),
                calls=rng.random((D, N)) < A["calls"], phoned=rng.random((D, N)) < A["phoned"] * A["answer"],
                hist=F["L_obs"][clean][:, EVE], hist_dt=F["observed"][clean][:, EVE].mean(0),
                lat=F["latent"][:, EVE], L=F["L"][:, EVE], need=F["need"],
                rest=(F["shops"] + F["crit"] + F["unmet"])[:, EVE])


# ------------------------------------------------------------------ one transformer, one evening
class Transformer:
    """The planner's picture of one transformer for one evening."""

    def __init__(self, hist, hist_dt, fc, floors, response):
        self.h = hist * np.clip(fc / hist_dt, 0.5, 2.0)[None, :, None]     # each home's usual evening, scaled
        self.fc, self.fl, self.k = fc.astype(float).copy(), floors, LOSS * response / 1000.0
        self.base = self.h.sum(2).mean(0)

    def load(self, c, blocks):
        """Expected transformer load (kW) if every home is limited to max(c, its floor)."""
        kept = np.minimum(self.h[:, blocks], np.maximum(c, self.fl)).sum(2).mean(0)
        return self.fc[blocks] - self.k * (self.base[blocks] - kept)

    def level(self, target, blocks):
        """Largest common level c (W) whose average expected load over `blocks` meets the average target."""
        if self.fc[blocks].mean() <= target:
            return FREE
        if self.load(0.0, blocks).mean() >= target:
            return 0.0
        a, b = 0.0, 4000.0
        for _ in range(16):
            c = 0.5 * (a + b)
            a, b = (c, b) if self.load(c, blocks).mean() <= target else (a, c)
        return a


POLICIES = {                       # name: (floors, grid margin)
    "no_control": ("off", "rule"),           # nobody is limited: the lowest limit the DISCOM could count on anyway
    "one_limit": ("none", "rule"),           # the same limit for every home, no floor
    "floor_400": ("400", "rule"),            # the same 400 W floor for every home
    "before": ("learned once", "q70"),       # Saanjh until now: learned floors, hand-set margins
    "band_95": ("learned once", "q95"),      # the same, with the forecast model's own 95 % band as the margin
    "measured_once": ("learned once", "once"),   # the same, with a margin measured on 20 evenings before the season
    "grid_rule": ("learned once", "rule"),
    "home_rule": ("rule", "q70"),
    "two_promises": ("rule", "rule"),
    "no_panel": ("rule, no panel", "rule"),  # no sub-metered homes at all: floors start from the regression alone
}


def simulate(Wd, policy, step_grid=0.10, step_home=100.0, aim=0.04, ceiling=CEILING, correct=False, phone=True, game=None):
    """90 evenings under one policy. Steps were tuned on seeds 101-103 only.
    correct: also adjust the limits every 45 minutes during the evening (the older v3.1 loop)
    phone:   phone a few limited homes each evening to learn how many short homes call
    game:    homes that call every evening they are at their limit, short or not"""
    floors, gridm = POLICIES[policy]
    learn = floors.startswith("rule")
    A, J, N, dt, kw = Wd["A"], Wd["J"], Wd["N"], Wd["dt"], Wd["kw"]
    homes_of = [np.nonzero(dt == j)[0] for j in range(J)]
    band = (Wd["fc"][DAY0, :, :, 2] - Wd["fc"][DAY0, :, :, 0]).mean(0) / kw          # start: the forecast model's own band
    grid = SelfCorrectingMargin(band, step_grid, aim, -0.10, 0.40)
    home = SelfCorrectingMargin(np.zeros(N), step_home, aim)                           # W added to the starting floor
    knew, called = 20.0, 16.0                                                          # phoned homes found short / that had called; prior 80 %
    R = dict(over=np.zeros((90, T, J), bool), load=np.zeros((90, T, J)), accepted=np.zeros((90, T, J)),
             refused=np.zeros((90, J)), margin=np.zeros((90, J)), short=np.zeros((90, N), bool),
             limited=np.zeros((90, N), bool), at_floor=np.zeros((90, N), bool), floor=np.zeros((90, N)),
             limit=np.full((90, N), np.inf), cut_kwh=np.zeros((90, N)), aim=np.zeros(90), calls=np.zeros((90, N), bool))
    for n, d in enumerate(range(DAY0, DAY1)):
        L, need = Wd["L"][d], Wd["need"][d]
        if floors in ("none", "400", "off"):
            fl = np.full(N, {"none": 0.0, "400": 400.0, "off": FREE}[floors])
        else:
            start = np.clip(Wd["raw"][d] + (0.0 if floors == "rule, no panel" else Wd["fixed"]), LO, HI)
            if learn:
                home.m = np.clip(home.m, LO - start, ceiling - LO)                     # never wind up past the band
            fl = np.minimum(start + home.m, ceiling) if learn else start
        reached, act = Wd["reached"][d], Wd["reached"][d] & Wd["follows"][d]
        cap = np.full((T, N), np.inf)
        ev = np.arange(T)
        for j, who in enumerate(homes_of):
            q = Wd["fc"][d, :, j]
            m = {"q70": (q[:, 1] - q[:, 0]).mean(), "q95": (q[:, 2] - q[:, 0]).mean(),
                 "once": Wd["once"][j] * kw[j]}.get(gridm, grid.m[j] * kw[j])
            tr = Transformer(Wd["hist"][:, :, who], Wd["hist_dt"][:, j], q[:, 0] * Wd["fresh"][d, j], fl[who], A["planner_response"])
            # 6 pm: can both promises be kept? If not, refuse the difference now
            lack = max(0.0, (tr.load(0.0, ev) - Wd["supply"][d, :, j]).mean() + m)
            accepted = Wd["supply"][d, :, j] + lack
            lim = lambda c: np.where(np.maximum(c, fl[who]) < FREE, np.maximum(c, fl[who]), np.inf)
            c = tr.level(accepted.mean() - m, ev)
            now = np.where(reached[who], lim(c), np.inf)
            if not correct:                                                            # one limit for the whole evening
                cap[:, who] = now
                x = np.where(act[who], np.minimum(L[:, who], now), L[:, who])
                load = (x.sum(1) / 1000.0 + Wd["rest"][d, :, j]) * LOSS
            else:
                due, level, load = {}, np.full(T, c), np.zeros(T)
                for t in range(T):
                    for idx, val in due.pop(t, []):
                        now[idx] = val[idx]
                    cap[t, who] = now
                    x = np.where(act[who], np.minimum(L[t, who], now), L[t, who])
                    load[t] = (x.sum() / 1000.0 + Wd["rest"][d, t, j]) * LOSS
                    if t in (2, 5, 8):                                                 # from the transformer's own meter
                        k = (t - 2) // 3
                        err = np.mean([load[s] - tr.load(level[s], np.array([s]))[0] for s in range(t - 2, t + 1)])
                        tr.fc[t + 1:] += err if k == 0 else 0.7 * err
                        ahead = np.arange(t + 1, min(t + 5, T))
                        c = tr.level(accepted[ahead].mean() - m, ahead)
                        ok = reached[who] & Wd["nudge"][d, k, who]
                        for w in (1, 2, 3):
                            due.setdefault(t + w, []).append((ok & (Wd["late"][d, k, who] == w), lim(c)))
                        level[t + 2:] = c
            R["load"][n, :, j], R["accepted"][n, :, j], R["over"][n, :, j] = load, accepted, load > accepted
            R["refused"][n, j], R["margin"][n, j] = lack, m
        lowest = cap.min(0)
        limited = act & np.isfinite(lowest)
        at_floor = limited & (lowest <= fl + 1e-9)
        short = limited & (need > lowest)
        call = short & Wd["calls"][d]
        if game is not None:
            call = call | (game & at_floor)
        R["limited"][n], R["limit"][n], R["floor"][n], R["at_floor"][n] = limited, lowest, fl, at_floor
        R["short"][n], R["calls"][n], R["aim"][n] = short, call, home.aim
        R["cut_kwh"][n] = np.where(act[None], np.clip(L - cap, 0, None), 0).sum(0) * 0.25 / 1000.0
        if gridm == "rule":
            grid.update(R["over"][n].mean(0))
        if learn:
            if phone:
                asked = short & Wd["phoned"][d]
                knew, called = knew + asked.sum(), called + (asked & call).sum()
                home.aim = (aim + 0.01) * called / knew                                # 5 % of short evenings x share that call
            home.update(call, tested=at_floor | call)
    R["grid"], R["home"] = grid, home
    return R


def score(Wd, R, min_evenings=20, settle=30):
    """Headline numbers for one run. The *_after numbers leave out the first `settle` evenings."""
    over, lat, kw = R["over"], Wd["lat"][DAY0:DAY1], Wd["kw"].sum()

    def homes(first):
        ev, sh = R["limited"][first:].sum(0), R["short"][first:].sum(0)
        known = ev >= min_evenings
        if not known.any():
            return (np.nan,) * 3
        kept = 1 - sh[known] / ev[known]
        return 1 - sh.sum() / ev.sum(), float((kept < 0.90).mean()), float(np.sort(kept)[:max(1, int(0.05 * known.sum()))].mean())

    (h, h90, h5), (h_, h90_, h5_) = homes(0), homes(settle)
    return dict(grid=1 - over.mean(), grid_after=1 - over[settle:].mean(), grid_worst2wk=min(1 - over[i:i + 14].mean() for i in range(77)),
                grid_worst_dt=1 - over.mean((0, 1)).max(), homes=h, homes_after=h_, homes_under90=h90, homes_under90_after=h90_,
                homes_worst5pc=h5, homes_worst5pc_after=h5_, limit=R["accepted"].sum(2).mean() / kw,
                asked=Wd["supply"][DAY0:DAY1].sum(2).mean() / kw, refused=R["refused"].sum(1).mean() / kw,
                refused_evenings=float((R["refused"].sum(1) > 0.005 * kw).mean()), margin=float((R["margin"] / Wd["kw"]).mean()),
                load=R["load"].sum(2).mean() / kw, no_control_load=lat.sum(2).mean() / kw,
                cut_wh=float(R["cut_kwh"].mean() * 1000), limited=float(R["limited"].mean()), floor=float(R["floor"].mean()))


if __name__ == "__main__":
    import sys, time, warnings
    warnings.filterwarnings("ignore")
    for s in [int(a) for a in sys.argv[1:]] or [7]:
        t0 = time.time()
        Wd = world(s)
        print("seed", s, "| world", round(time.time() - t0, 1), "s")
        for name in POLICIES:
            sc = score(Wd, simulate(Wd, name))
            print(f"{name:13s}", " ".join(f"{a}={b:.3f}" for a, b in sc.items()))
