# Saanjh: ration watts, not hours

Saanjh (साँझ, "dusk") is a controller for India's evening power shortfalls. When a transformer has
less power than its homes want, the usual answer is to switch whole feeders off in turns, so homes,
clinics, water pumps and street lights all go dark together. Saanjh shares the shortfall instead:
essential loads stay on, and only flexible loads (appliances, pumps, battery charging) pause.

Team PSG iTech, PSG Institute of Technology and Applied Research, for Schneider Electric Yuva Yodha
2026, Challenge 03: Dhanya C S (lead), Bhavan Krithik, Vishal Mitaran D, Joshitha T.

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

## What is in this repository

| Folder | What it holds |
|---|---|
| `saanjh_rig/dispatch/` | The Saanjh dispatcher: source health, source scoring, water-filling caps, the simulation twin |
| `saanjh_rig/hw/` | Modbus RTU driver, relay bank with read-back, break-before-make source selectors |
| `saanjh_rig/panel/` | The runner for the contactor panel, its operator console and household page (`web/`) |
| `saanjh_rig/tools/` | A read-only RS-485 bus scan |
| `config/panel.yaml` | The panel map: relay modules, meters, outputs, limits and timings |
| `tests/` | The pytest suite |
| `saanjh_ml/` | The offline ML layer: synthetic feeder, day-ahead forecasts, personal floors, theft screen |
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

This snapshot is the controller as of 1 December 2026, with 52 tests. The live priority controls in
the console and the further tests used on 5 December (104 tests in all) were added on the lab's
Raspberry Pi and will be pushed from there.
