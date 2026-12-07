# Saanjh ML prototype code (v3)

Machine-learning components for Saanjh, each tested against ground truth on a
simulated 11 kV feeder. Everything runs on a laptop CPU. The design note
"Saanjh v3: Research-Grounded Design and an ML Layer That Earns Its Place"
explains the choices and reports every number produced here.

| File | Component | What it produces |
| --- | --- | --- |
| `data_gen.py` | Simulated feeder: 6 DTs, 1,200 homes, 150 summer days, 15-minute blocks, outages, losses, hooked load | Ground truth for every test |
| `forecast.py` | Censoring-aware day-ahead DT forecaster (LightGBM quantiles), conformal and adaptive conformal bands, coherent feeder totals | Tomorrow's load per DT with calibrated bands |
| `floors.py` | Personal essential floors: quantile regression per home + conformal margin from a sub-metered panel; depth per DT (caps only, full ladder, with battery) | Each home's floor (W) and how deep a cut each DT can absorb |
| `theft.py` | Theft / NTL screener (Jokar et al. attack models, honest look-alikes) and controllable share k from the DT energy balance | Inspection list and k per DT |
| `targeting.py` | Stage A recruitment ranking (after Kwac and Rajagopal) | Whom to invite |
| `run_all.py` | Runs everything, writes `results.json` and figures 2-9 in `figs/` | |
| `extras.py` | Depth by season (May, July), feeder type, floor minimum and Stage A opt-in | `extras.json`, `figs/fig_levers.png` |
| `arch_v3.py` | Architecture diagram | `figs/fig_architecture.png` |
| `v2/check_v2_boundary.py` | Re-runs v2.1's boundary calculation and the corrected rule in v2's own model | `v2/v2_boundary_check.json` |

## Run

```bash
pip install -r requirements.txt
python run_all.py              # about 6 minutes on two cores
python extras.py               # about 4 minutes
python v2/check_v2_boundary.py # a few seconds (run from inside v2/)
python run_all.py --figures    # redraw figures only, from results.json and figs_cache.npz
```

Each module also runs on its own, for example `python forecast.py`.

## Swapping in real data

`data_gen.feeder()` returns a dictionary of NumPy arrays. To use real meter data,
build the same keys from your files:

- `observed` (days x 96 x DTs, kW): DT meter readings, zero during outages
- `contam` (days x 96, bool): outage blocks plus two hours after restoration (from the meters' power-failure logs)
- `L_obs` (days x 96 x homes, W): customer meter readings
- `W`: temperatures (`T`, `Tfc` forecast, `tmax`, `tmax_fc`) and day of week (`dow`)
- `sizes`, `dt_of`, `shops`, `crit`: DT sizes, home-to-DT map, shop and critical loads

`latent`, `L`, `need` and `unmet` are ground truth that only a simulation has; on real data,
evaluate on clean (non-outage) blocks instead, and get `need` from the sub-metered panel only.

Good first datasets: Prayas eMARC (15-minute data public), FeederBW (200 LV feeders, 1-minute),
the SGCC theft dataset, and CEEW's Mathura-Bareilly smart-meter study (on request).

## Honest limits

- The feeder is synthetic, so the numbers show relative performance, not field accuracy.
- Theft detection is optimistic: the supervised model is trained on the same six attack patterns it is tested on.
- Depth depends strongly on load assumptions (cooling load, e-rickshaw chargers, appliance sessions);
  that is why Saanjh declares depth per DT from meter data rather than assuming it.
