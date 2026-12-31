# Saanjh: ration watts, not hours

Saanjh (साँझ, "dusk") is a controller for India's evening power shortfalls. When a transformer has
less power than its homes want, the usual answer is to switch whole feeders off in turns, so homes,
clinics, water pumps and street lights all go dark together. Saanjh shares the shortfall instead:
essential loads stay on, and only flexible loads (appliances, pumps, battery charging) pause.

Team PSG iTech, PSG Institute of Technology and Applied Research, for Schneider Electric Yuva Yodha
2026, Challenge 03: Vishal Mitaran D (lead), Dhanya C S, Bhavan Krithik, Joshitha T.

## What the prototype is

A Raspberry Pi 5 runs the Saanjh controller and drives a real 4-source × 4-output contactor panel
(16 contactors) over one RS-485 bus (Modbus RTU, 9,600 baud). Two grid phases and two battery inputs
can feed any of four outputs, each standing for a group of consumers: a health centre, two groups of
homes, and a water pump with street lights. Lamps stand in for their loads; each output also has a
16 W bulb on a fifth relay that Saanjh can pause.

Every 2 to 3 seconds the controller:

- reads every meter and tracks each source's health with hysteresis, opening any output on a dead
  source at once;
- takes each phase's limit (the operator's slider, standing in for the utility) and each circuit's
  priority;
- shares the limit with water-filling caps that keep essential floors, pausing appliances before it
  moves whole outputs;
- scores which source should feed each output on voltage, spare capacity, battery and switching;
- switches break-before-make and reads back every relay write.

## Measured on the real panel, 5 December 2026

- **A grid phase failed** (its breaker switched off): Saanjh moved three outputs to the healthy phase.
  The fixed lamp on Output 3 was dark for 6.05 s in all; the healthy phase carried 158 to 181 W of its
  200 W limit, with the appliance bulbs paused.
- **Grid limit at 60 %** (120 W per phase): one 16 W appliance paused, both phases settled at
  112.4 W and 111.8 W, and every light stayed on. At 45 %, 50 % and 55 %, the 114 W street-light lamp
  alone was over the limit, so its whole output went off while the health centre's bulb stayed on.

Limits we found: about 2.5 s of the 6 s outage was detection, so the next version watches for lost
voltage between control cycles; and a "must stay on" pump switched off its output's street lights at
a 60 % limit, so "must stay on" will pause only the appliance. The meters' trip was emulated in
software and switched off in these tests.

## In simulation

`--ab` replays one day with recorded phase voltages and the same evening stress for two policies:
a conventional automatic transfer rule with no load control, and Saanjh.

| | Transfer only | Saanjh |
|---|---|---|
| Essential output-minutes dark | 221 | 3 |
| Health-centre minutes dark | 32 | 0 |
| Supply trips | 4 | 0 |
| Energy served | 90.8 % | 91.7 % |

The cost: Saanjh paused 194 Wh of appliance energy.

## New: two promises that correct themselves (simulation)

Limiting homes through their meters instead of cutting feeders already exists. What we add is a promise to both
sides, and one rule that keeps it:

- **To the grid:** each transformer stays within the limit Saanjh accepted in 95 % of 15-minute blocks.
- **To each home:** its essentials stay on for 95 % of the evenings it is limited.
- If both can't be kept tonight, Saanjh says so at 6 pm and tells the utility how many kW it is short.

After a miss a safety margin goes up; after a success it comes down 24 times more slowly, so it settles when
about 4 cases in 100 are misses. A home's floor moves +96 W after a confirmed missed call and -4 W after a good
evening. The transformer's margin follows the same rule, from its own meter.

![Share of time each transformer stayed within the promised limit](docs/two_promises.svg)

Ten simulated summers that were kept out of the design (6 transformers, 1,200 homes, 90 shortage evenings each):

| | Blocks within the limit | Limited evenings with essentials on | Homes short more than 1 time in 10 | Cut the utility can count on |
|---|---|---|---|---|
| One limit for every home | 95.3 % | 78.1 % | 53.3 % | 10.0 % |
| Saanjh before, margin set by hand | 72.5 % | 98.1 % | 5.0 % | none |
| Saanjh before, forecast model's own 95 % band | 91.8 % | 96.4 % | 10.5 % | none |
| **Saanjh with two promises** | **95.3 %** | **97.8 %** | **0.3 %** | **6.8 %** |

The cost: with home limits alone, no relays or batteries, Saanjh accepted about two-thirds of the cut asked for and
refused the rest in advance. This has not run on the panel or on real meters.

```bash
cd saanjh_ml
python two_promises.py 12          # one summer, every method, under a minute
python two_promises_study.py       # the ten summers and the stress tests
```

The rule is adaptive conformal inference (Gibbs and Candès, 2021) used as a controller (Lekeufack et al.,
Conformal Decision Theory, 2023). The closest use we found in power systems is a voltage-control margin by
Tekumalla and Pullaguram (2026).

## What is in this repository

| Folder | What it holds |
|---|---|
| `saanjh_rig/dispatch/` | The Saanjh dispatcher: source health, source scoring, water-filling caps, the simulation twin |
| `saanjh_rig/hw/` | Modbus RTU driver, relay bank with read-back, break-before-make source selectors |
| `saanjh_rig/panel/` | The runner for the contactor panel, its operator console and household page (`web/`) |
| `saanjh_rig/tools/` | A read-only RS-485 bus scan |
| `config/panel.yaml` | The panel map: relay modules, meters, outputs, limits and timings |
| `tests/` | The pytest suite |
| `saanjh_ml/` | The offline ML layer: synthetic feeder, day-ahead forecasts, personal floors, theft screen, two promises |
| `data/` | Recorded phase voltages used to replay the grid in simulation |
| `sql/`, `docs/` | MariaDB tables and Grafana panel queries |

## Run it without hardware

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
python -m saanjh_rig.panel.fused --mock --live --web 8080   # simulated panel; open http://localhost:8080
python -m saanjh_rig.panel.fused --ab                        # a whole day: transfer only against Saanjh
```

The ML layer: each part runs on its own on a laptop.

```bash
cd saanjh_ml && pip install -r requirements.txt
python forecast.py    # day-ahead forecasts with calibrated bands
python floors.py      # personal essential floors
```

`run_all.py`, which joins the parts into one report, is still being finished.

## On the real panel

```bash
python -m saanjh_rig.panel.fused --hw --web 8080           # real meters, relays not driven
python -m saanjh_rig.panel.fused --hw --armed --web 8080   # real switching: supervisor at the panel
```

Mains wiring and armed runs only under lab supervision, with the emergency stop in reach. Every relay
goes off when the program exits. The database password is read from the `SAANJH_DB_PASSWORD`
environment variable; no passwords or API keys are stored in this repository.

## Version

This snapshot is the controller as of 1 December 2026, with 52 tests, plus the two-promises study of
29 December, with 21 more. The live priority controls in the console and the further controller tests used
on 5 December (104 tests in all) were added on the lab's Raspberry Pi and will be pushed from there.
