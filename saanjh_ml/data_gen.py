"""
Saanjh ML - synthetic feeder data with ground truth.

One 11 kV feeder with six distribution transformers (DTs), 1,200 homes, shops,
critical loads and unmetered (hooked) load, simulated in 15-minute blocks for
150 summer days (1 March - 28 July 2026).

Why synthetic: real Indian smart-meter data with outage logs (CEEW Mathura /
Bareilly, Prayas eMARC) must be requested, and no public dataset gives the
ground truth we need to score the models: each home's true essential load,
the demand hidden by outages, and which homes are stealing. The generator is
calibrated to published Indian evidence (evening peaks of roughly 500-600 W
per home in Prayas eMARC data; about 22 hours of supply a day in the CEEW
Mathura-Bareilly sample; inverter ownership around 30% in UP).

Every number below is an ASSUMPTION and can be changed in one place.
"""
import numpy as np

B = 96                                   # 15-minute blocks per day
HOURS = np.arange(B) / 4.0               # start hour of each block
EVE = np.arange(76, 88)                  # 19:00-22:00, the Saanjh event window
PLAN = np.arange(72, 92)                 # 18:00-23:00, the forecast window
DT_SIZES = [220, 180, 250, 160, 210, 180]
K_TRUE = [0.95, 0.90, 0.80, 0.75, 0.88, 0.70]   # metered (controllable) share per DT


def win(h, start, end, ramp=0.5):
    """1 inside [start, end), linear ramps of `ramp` hours on both sides."""
    up = np.clip((h - (start - ramp)) / ramp, 0, 1)
    down = np.clip(((end + ramp) - h) / ramp, 0, 1)
    return np.minimum(up, down)


def weather(D=150, seed=0):
    rng = np.random.default_rng(seed)
    d = np.arange(D)
    season = 31.0 + 12.0 * np.exp(-((d - 85) / 45.0) ** 2)      # ~31 C in March, ~43 C late May
    a = np.zeros(D)
    for t in range(1, D):
        a[t] = 0.7 * a[t - 1] + rng.normal(0, 1.6)
    tmax = season + a
    span = 11.0 - 4.0 * (d >= 115)                              # monsoon from late June: smaller swing
    shape = 0.5 * (1 + np.cos(2 * np.pi * (HOURS - 15.0) / 24.0))
    T = (tmax - span)[:, None] + span[:, None] * shape[None, :]
    err = rng.normal(0, 1.2, D)                                  # day-ahead forecast error, shared by the feeder
    Tfc = T + err[:, None] + rng.normal(0, 0.3, (D, B))
    return dict(tmax=tmax, tmax_fc=tmax + err, T=T.astype(np.float32), Tfc=Tfc.astype(np.float32),
                dow=(d + 6) % 7, D=D)


def make_homes(N, rng, p_inv=0.30, mix=None):
    """mix scales cooler and AC ownership, e.g. dict(cooler=1.4, ac=3.0) for a better-off feeder."""
    mix = mix or {}
    mc, ma = mix.get("cooler", 1.0), mix.get("ac", 1.0)
    size = rng.choice([1, 2, 3], N, p=[0.35, 0.45, 0.20])
    return dict(
        size=size,
        n_light=rng.integers(2, 4, N) + 2 * (size - 1), w_light=rng.choice([10., 15., 20.], N, p=[.5, .35, .15]),
        n_fan=np.clip(size + rng.integers(0, 2, N), 1, 4), w_fan=rng.uniform(55, 75, N),
        has_tv=rng.random(N) < 0.75, w_tv=rng.uniform(60, 110, N),
        has_fridge=rng.random(N) < 0.25 + 0.15 * size, fridge_avg=rng.uniform(45, 70, N),
        fridge_rated=rng.uniform(110, 160, N),
        has_cooler=rng.random(N) < np.minimum((0.15 + 0.12 * size) * mc, 0.95), w_cooler=rng.uniform(150, 220, N),
        has_ac=rng.random(N) < np.minimum(np.where(size == 3, 0.14, np.where(size == 2, 0.04, 0.0)) * ma, 0.9),
        w_ac=rng.uniform(1100, 1500, N),
        has_pump=rng.random(N) < 0.35, has_iron=rng.random(N) < 0.5, has_erick=rng.random(N) < 0.03,
        has_inv=rng.random(N) < p_inv, base=rng.uniform(20, 55, N), shift=rng.integers(-2, 3, N))


def _sessions(rng, D, N, owner, p_day, windows, p_first, dur_lo, dur_hi, power):
    """One short appliance session per day for owners, in one of two windows of block indices."""
    out = np.zeros((D, B, N), np.float32)
    dd, nn = np.nonzero((rng.random((D, N)) < p_day) & owner[None, :])
    first = rng.random(dd.size) < p_first
    lo = np.where(first, windows[0][0], windows[1][0])
    hi = np.where(first, windows[0][1], windows[1][1])
    start = rng.integers(lo, hi)
    dur = rng.integers(dur_lo, dur_hi + 1, dd.size)
    frac = rng.uniform(0.6, 1.0, dd.size)
    for k in range(dur_hi):
        on = dur > k
        bb = np.minimum(start + k, B - 1)
        out[dd[on], bb[on], nn[on]] += (power[nn[on]] * frac[on]).astype(np.float32)
    return out


def home_loads(W, H, rng):
    """Latent 15-minute loads (W) per home plus ground truth for the essential floor."""
    D, N = W["D"], len(H["size"])
    T = W["T"][:, :, None]
    hs = ((HOURS[None, :] - H["shift"][:, None] * 0.25) % 24).T[None, :, :]     # (1,B,N)
    day = lambda p: (rng.random((D, 1, N)) < p).astype(np.float32)
    lights = H["n_light"] * H["w_light"] * (0.9 * win(hs, 18.75, 22.75, 0.75) + 0.35 * win(hs, 5.25, 6.75) + 0.05)
    lights = lights * rng.uniform(0.85, 1.15, (D, 1, N))
    occ = 0.55 + 0.45 * (1 - win(hs, 9.5, 17.0, 1.0))
    fans = H["n_fan"] * H["w_fan"] * np.clip((T - 25.0) / 9.0, 0, 1) * occ
    tv = H["has_tv"] * H["w_tv"] * (0.8 * win(hs, 19.0, 22.5) + 0.25 * win(hs, 12.5, 14.0, 0.25)) * day(0.9)
    fridge = H["has_fridge"] * H["fridge_avg"] * (1 + 0.25 * (T - 30.0) / 10.0)
    ess = (lights + fans + tv + fridge + H["base"]).astype(np.float32)
    # ground truth floor need: the home's full essential set at that evening's temperature
    need = ((lights + fans + tv)[:, EVE, :].max(1) + H["has_fridge"] * H["fridge_rated"] + H["base"]).astype(np.float32)
    night = win(hs, 18.5, 23.99) + win(hs, 0.0, 6.0)
    cooler = H["has_cooler"] * H["w_cooler"] * np.clip((T - 31.0) / 6.0, 0, 1) * night * day(0.85)
    ac = H["has_ac"] * H["w_ac"] * (T > 33) * (0.5 * win(hs, 19.5, 21.5) + 0.85 * (win(hs, 21.5, 24, .25) + win(hs, 0, 5.5))) * day(0.8)
    cook = 250.0 * (0.25 * win(hs, 6.5, 8.0, .25) + 0.2 * win(hs, 12.0, 13.0, .25) + 0.3 * win(hs, 19.0, 20.5, .25))
    cook = cook * rng.uniform(0.5, 1.5, (D, 1, N))
    erick = H["has_erick"] * 800.0 * win(hs, 20.0, 23.99, 0.25) * day(0.9)
    pump = _sessions(rng, D, N, H["has_pump"], 0.85, ((24, 34), (72, 82)), 0.6, 1, 2, np.full(N, 750.0))
    iron = _sessions(rng, D, N, H["has_iron"], 0.25, ((28, 36), (76, 84)), 0.5, 1, 2, np.full(N, 550.0))
    disc = (cooler + ac + cook + erick).astype(np.float32) + pump + iron
    L = ess + disc + 15.0 * H["has_inv"]
    return L.astype(np.float32), need, ess


def feeder(D=150, seed=7, mix=None):
    """Generate the whole feeder. Returns a dict of arrays (kW unless noted)."""
    rng = np.random.default_rng(seed)
    W = weather(D, seed)
    N = sum(DT_SIZES)
    H = make_homes(N, rng, mix=mix)
    L_w, need_w, ess_w = home_loads(W, H, rng)
    dt_of = np.repeat(np.arange(len(DT_SIZES)), DT_SIZES)
    J = len(DT_SIZES)
    T = W["T"]
    homes = np.zeros((D, B, J), np.float32)
    for j in range(J):
        homes[:, :, j] = L_w[:, :, dt_of == j].sum(2) / 1000.0
    shops = np.zeros((D, B, J), np.float32)
    crit = np.zeros((D, B, J), np.float32)
    for j in range(J):
        ns = rng.integers(12, 25)
        kw = rng.uniform(0.4, 1.4, ns).sum()
        shops[:, :, j] = kw * win(HOURS, 10, 21.5)[None, :] * (0.6 + 0.4 * np.clip((T - 28) / 10, 0, 1)) \
            + 0.15 * ns * win(HOURS, 18.5, 21.5)[None, :]
    crit[:, :, 0] = 2.0 + 1.0 * win(HOURS, 9, 17)[None, :]
    crit[:, :, 3] = 2.0 + 1.0 * win(HOURS, 9, 17)[None, :]
    crit[:, :, 1] = 5.0 * (win(HOURS, 5, 8, .25) + win(HOURS, 17, 20, .25))[None, :]
    k = np.array(K_TRUE)
    unmet = homes * ((1 - k) / k)[None, None, :] * (1 + 0.3 * win(HOURS, 18.5, 23.5)[None, :, None]) \
        * rng.uniform(0.85, 1.15, (D, 1, J)).astype(np.float32)
    served = homes + shops + crit + unmet
    latent = (served * 1.04).astype(np.float32)                      # + about 4% LT and DT losses

    # feeder outages: evening rotation on shortage (hot) days, plus random faults
    p_short = 0.05 + 0.6 / (1 + np.exp(-(W["tmax"] - 39.0) / 1.2))
    out = np.zeros((D, B), bool)
    for d in np.nonzero(rng.random(D) < p_short)[0]:
        s = rng.integers(74, 87); out[d, s:s + rng.integers(2, 6)] = True
    for d in np.nonzero(rng.random(D) < 0.06)[0]:
        s = rng.integers(0, B); out[d, s:s + rng.integers(1, 9)] = True
    # cold-load pickup and inverter recharge after each restoration
    clpu = np.ones((D, B), np.float32)
    recharge_home = np.zeros((D, B), np.float32)                     # number of blocks of recharge left
    flat = out.reshape(-1)
    ends = np.nonzero(flat[:-1] & ~flat[1:])[0] + 1
    clpu_f, rech_f = clpu.reshape(-1), recharge_home.reshape(-1)
    for e in ends:
        for kk in range(4):
            if e + kk < flat.size:
                clpu_f[e + kk] *= 1 + 0.30 * np.exp(-kk / 1.5)
        rech_f[e:e + 7] = 1.0
    inv_kw = np.array([(H["has_inv"] & (dt_of == j)).sum() * 0.22 for j in range(J)], np.float32)
    observed = latent * (~out)[:, :, None] * clpu[:, :, None] + recharge_home[:, :, None] * inv_kw[None, None, :]
    # blocks to mask when learning: outage plus 8 blocks (2 h) after restoration
    contam = out.copy().reshape(-1)
    for e in ends:
        contam[e:e + 8] = True
    contam = contam.reshape(D, B)
    # per-home observed meter (W): zero in outages, pickup and recharge afterwards
    L_obs = L_w * (~out)[:, :, None] * clpu[:, :, None] + recharge_home[:, :, None] * (220.0 * H["has_inv"])[None, None, :]
    return dict(W=W, H=H, L=L_w, L_obs=L_obs.astype(np.float32), need=need_w, ess=ess_w, dt_of=dt_of,
                latent=latent, observed=observed.astype(np.float32), outage=out, contam=contam,
                homes=homes, shops=shops, crit=crit, unmet=unmet, sizes=np.array(DT_SIZES), k=k)


if __name__ == "__main__":
    import time
    t0 = time.time()
    F = feeder()
    print("generated in", round(time.time() - t0, 1), "s")
    L = F["L"]
    eve = L[:, EVE, :].mean((0, 1))
    print("home evening mean W  p10/p50/p90:", np.percentile(eve, [10, 50, 90]).round(0))
    print("home evening peak (15-min) W p50/p90:", np.percentile(L[:, EVE, :].max(1).mean(0), [50, 90]).round(0))
    print("need W p10/p50/p90:", np.percentile(F["need"], [10, 50, 90]).round(0))
    print("outage evenings:", int(F["outage"][:, PLAN].any(1).sum()), "of", F["W"]["D"],
          "| hours of supply per day:", round(24 - F["outage"].sum() / F["W"]["D"] / 4, 2))
    print("DT evening latent kW:", F["latent"][:, PLAN, :].mean((0, 1)).round(1))
    print("tmax range:", F["W"]["tmax"].min().round(1), F["W"]["tmax"].max().round(1))
