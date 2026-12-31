"""
Final test of the two promises on ten summers that were never used while designing or tuning.

Seeds 101-103 were used to tune the steps; seeds 1-6 and 8-11 tested a first design, whose results led to
three changes (floors above 600 W must be earned by confirmed calls; a few homes are phoned; one limit per
evening instead of four). The numbers we report are for seeds 12-21 only. The guarantee check on those
summers found one clipping bug that touched 4 of 12,000 homes; it was fixed and the summers were run again
(the headline numbers moved by less than 0.2 points).

    python two_promises_study.py            all ten summers, about 1 minute each on one core
    python two_promises_study.py 12 13      some of them (results are saved per summer in runs/)
    python two_promises_study.py --join     collect them into results/two_promises.json and print the table
"""
import json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
import two_promises as tp

SEEDS = list(range(12, 22))
RICHER = dict(cooler=1.4, ac=3.0)


def check_bound(Wd, R):
    """Is the guarantee itself respected, transformer by transformer and home by home?"""
    kw = Wd["kw"]
    start = (Wd["fc"][tp.DAY0, :, :, 2] - Wd["fc"][tp.DAY0, :, :, 0]).mean(0) / kw
    grid = R["over"].mean((0, 1)) <= 0.04 + (0.40 - start) / (0.10 * 90)
    n = (R["at_floor"] | R["calls"]).sum(0)
    homes = R["calls"].sum(0)[n > 0] / n[n > 0] <= R["aim"].max() + (tp.CEILING - tp.LO + 100.0) / (100.0 * n[n > 0])
    return dict(transformers_ok=int(grid.sum()), transformers=int(grid.size), homes_ok=int(homes.sum()), homes=int(homes.size),
                largest_margin=float((R["margin"] / kw).max()))


KEEP = ("one_limit", "floor_400", "before", "band_95", "two_promises", "no_panel")      # policies whose homes are saved


def rounded(x):
    """Five decimals are plenty and keep the results file small; "not a number" is saved as null."""
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 5)
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return [rounded(v) for v in x] if isinstance(x, list) else x


def one(seed):
    Wd = tp.world(seed)
    out = dict(seed=seed, kw=Wd["kw"].tolist(), main={}, per_dt={}, per_home={}, trace={}, stress={}, calm={}, richer={})
    for p in tp.POLICIES:
        R = tp.simulate(Wd, p)
        out["main"][p] = tp.score(Wd, R)
        out["per_dt"][p] = (1 - R["over"].mean((0, 1))).tolist()
        ev = R["limited"].sum(0)
        if p in KEEP:                                                   # share of limited evenings with essentials on, per home
            out["per_home"][p] = [None if e < 20 else round(1 - s / e, 3) for s, e in zip(R["short"].sum(0).tolist(), ev.tolist())]
        if p in ("two_promises", "band_95", "before"):
            out["trace"][p] = dict(margin=(R["margin"] / Wd["kw"]).tolist(), over=R["over"].mean(1).tolist(),
                                   accepted=R["accepted"].mean(1).tolist(), load=R["load"].mean(1).tolist(), refused=R["refused"].tolist())
        if p == "two_promises":
            out["bound"] = check_bound(Wd, R)
            out["evenings_limited"] = float(ev.mean())
    # what if ...
    S = lambda W, p, **k: tp.score(W, tp.simulate(W, p, **k))
    out["stress"]["mid_evening"] = S(Wd, "two_promises", correct=True)
    rng = np.random.default_rng(5000 + seed)
    game = rng.random(Wd["N"]) < 0.10
    R = tp.simulate(Wd, "two_promises", game=game)
    sc = tp.score(Wd, R)
    sc["others_kept"] = float(1 - R["short"][:, ~game].sum() / R["limited"][:, ~game].sum())
    sc["callers_floor"], sc["others_floor"] = float(R["floor"][-1][game].mean()), float(R["floor"][-1][~game].mean())
    out["stress"]["tenth_always_call"] = sc
    for c in (0.5, 0.3):
        W2 = dict(Wd, calls=np.random.default_rng(6000 + seed).random((150, Wd["N"])) < c)
        out["stress"][f"calls_{c}"], out["stress"][f"calls_{c}_no_phoning"] = S(W2, "two_promises"), S(W2, "two_promises", phone=False)
    lost = rng.random(Wd["N"]) < 0.30                                   # from 14 June, 30 % of homes cannot be reached
    W3 = dict(Wd, reached=Wd["reached"].copy())
    W3["reached"][105:, lost] = False
    for p in ("two_promises", "band_95", "before"):
        R = tp.simulate(W3, p)
        s3 = tp.score(W3, R)
        s3["grid_from_then"], s3["grid_last30"] = float(1 - R["over"][45:].mean()), float(1 - R["over"][60:].mean())
        out["stress"]["lost_30pc_" + p] = s3
    if seed < 17:                                                       # five summers each
        W4 = tp.world(seed, follow=(0.90, 0.90), bad_network=(100, 114, 1.0))
        out["calm"] = {p: S(W4, p) for p in ("no_control", "before", "band_95", "two_promises")}
        W5 = tp.world(seed, mix=RICHER)
        out["richer"] = {p: S(W5, p) for p in ("no_control", "one_limit", "band_95", "two_promises")}
        out["richer_kw"] = W5["kw"].tolist()
    return out


def table(runs):
    v = lambda p, k: 100 * np.array([np.nan if r["main"][p][k] is None else r["main"][p][k] for r in runs], float)
    nc = v("no_control", "limit")
    print("policy         grid kept [min-max] worst DT  worst 2 wk | homes kept [min-max]  <90%   worst 5% | bankable cut [min-max] refused")
    for p in runs[0]["main"]:
        dt = 100 * np.concatenate([r["per_dt"][p] for r in runs])
        g, h, b = v(p, "grid"), v(p, "homes"), nc - v(p, "limit")
        print(f"{p:14s} {g.mean():5.1f} [{g.min():5.1f}-{g.max():5.1f}]   {dt.min():5.1f}-{dt.max():5.1f}  {v(p, 'grid_worst2wk').min():5.1f}  | {h.mean():5.1f} [{h.min():5.1f}-{h.max():5.1f}] "
              f"{v(p, 'homes_under90').mean():5.1f} [{v(p, 'homes_under90').max():4.1f}] {v(p, 'homes_worst5pc').mean():5.1f} | {b.mean():5.1f} [{b.min():5.1f}-{b.max():5.1f}]  {v(p, 'refused').mean():4.1f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args != ["--join"]:
        os.makedirs("runs", exist_ok=True)
        for s in [int(a) for a in args] or SEEDS:
            json.dump(rounded(one(s)), open(f"runs/{s}.json", "w"), default=float)
            print("summer", s, "done", flush=True)
    if not args or args == ["--join"]:
        runs = [rounded(json.load(open(f"runs/{s}.json"))) for s in SEEDS]
        os.makedirs("results", exist_ok=True)
        json.dump(dict(seeds=SEEDS, runs=runs), open("results/two_promises.json", "w"), separators=(",", ":"))
        table(runs)
