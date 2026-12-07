# v3.2 hardware modification checklist (crossbar panel)

Power circuit isolated and a supervisor present for every step that touches wiring.

1. **Trace (no change).** `tools/busscan.py` to list bus addresses; `tools/relay_probe.py` with
   all source MCBs open to map every relay 1-7 of every module to a contactor. Record the contactor
   coil voltage (LC1D25 suffix) and which supply drives the coils.
2. **Separate the four outputs.** Each contactor group must have its own output terminals. If the
   groups are tied into one load bus (as the circuit diagram suggests), split it: otherwise two
   groups on different sources parallel those sources.
3. **Hardware interlock.** Each source contactor's coil in series with the NC auxiliary contacts of
   the other three source contactors of the same output (add a front 2NC block, e.g. LADN02, to each
   LC1D25 so every contactor has three NC contacts; check the part fits your contactor variant).
4. **Per-output metering.** A fuse and a PZEM-014 (10 A shunt, RS-485, same register map as the
   PZEM-016) in each output; set addresses 5-8 one meter at a time. Recommended: a PZEM-014 on each
   inverter output (addresses 9-10).
5. **Circuits.** In each output: essential lamp wired straight; comfort and heavy lamps through
   relays 5 and 6 of that output's module (NO contact in the line conductor); the pump on relay 7
   of O4. Check the relay contact rating on the module before connecting any load.
6. **Sources.** AC1 = lab socket; AC2 = lab socket through the lab variac (to make a weak or high
   phase on demand); INV1/INV2 = the two 200 W inverters on their batteries. Keep each inverter's
   total load under its planned 150 W.
7. **Protection.** RCCB 30 mA upstream; MCB per source; e-stop mushroom in the coil supply common;
   RS-485 terminated with 120 ohm at both ends.
8. **Before every powered run.** `panel --hw` (listen-only) readings agree with a reference meter;
   then `--hw --armed`, supervisor present, e-stop tested.
