# Wiring record and checklist

![bench layout](rig_diagram.png)

## 1. Trace the existing panel (week 1, power isolated, supervised)

Fill this table with `python -m saanjh_rig.tools.trace` plus a continuity check (power off).
Our reading of the photo is a guess: four groups of four contactors, one group per output, one
contactor per source.

| Channel | GPIO (BCM) | Group / position | Joins source | to output | Notes |
|---|---|---|---|---|---|
| K1 | | 1 / 1 | | | |
| K2 | | 1 / 2 | | | |
| K3 | | 1 / 3 | | | |
| K4 | | 1 / 4 | | | |
| K5 | | 2 / 1 | | | |
| ... | | | | | |
| K16 | | 4 / 4 | | | |

Also record: the AC source's rating and type, both inverters' ratings and waveform, battery type and
Ah, the MCB ratings, the meter models (PZEM-016 RS-485 or PZEM-004T TTL) and whether the DC meters
have a Modbus port.

## 2. Homes board (new)

* Each rig output feeds one home: a 1 A fuse, a PZEM-004T (10 A shunt version; it reads small loads
  better than the 100 A CT version), then the home's lamp holders.
* Essential lamp wired straight (always on: the floor). Comfort, cooler, geyser and e-rickshaw lamps
  through the 16-channel relay board's NO contacts.
* MCP23017 at I2C address 0x20, powered from 3.3 V. Power the relay board's input side (VCC) from
  3.3 V and its coil side (JD-VCC) from 5 V with the jumper removed, so a 3.3 V "high" really
  switches the optocouplers off. Pins 0-11 drive appliance relays and pins 12-15 drive the four red
  warning LEDs (with resistors) or buzzers (through an NPN transistor).
* PZEMs: give each its own address on its own (`tools/pzem.py set-address`), then put the home
  meters on one TTL bus (TX/RX in parallel; test two meters first) and the panel's RS-485 meters on
  a USB-RS485 adapter.
* Keep each inverter's total load under 180 W. LED bulbs may flicker on a modified-sine inverter;
  that is cosmetic.

## 3. Before every powered run

- [ ] Supervisor present; terminal covers on; e-stop within reach and tested.
- [ ] RCCB (30 mA) upstream of the panel; MCB on each source.
- [ ] Hardware interlock fitted in each contactor group (NC auxiliary contacts).
- [ ] Listen-only run first (`--hw` without `--armed`); readings match a reference meter.
- [ ] Config pins and supply maps match the traced table above.
