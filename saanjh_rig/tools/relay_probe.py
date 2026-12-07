"""Week-1 tool: map every relay channel to the contactor (or nothing) it drives.

Do this with the POWER CIRCUIT ISOLATED: all source MCBs open, only the 24 V control supply on, a
supervisor present. The relays then only pull in contactor coils; no load or source is switched.

  python -m saanjh_rig.tools.relay_probe --port /dev/ttyUSB0 --slaves 25 26 27 28

For each module and each relay 1-7 the tool closes that one relay for --hold seconds (every other
relay of that module is open), then opens it. Watch which contactor pulls in and type its group and
position (for example "2/3"), or "-" if nothing moves. With the power still off, use a continuity
tester to note which source terminal and which output that contactor joins. The answers go to
relay_map.yaml; copy them into config/panel_crossbar.yaml (contactors: and circuit relay: numbers).

If nothing ever moves, the module may use another write convention: try --fc 5, or
--on 256 --off 512 (some boards use 0x0100 / 0x0200), or --base 1 / --base 0.
"""
from __future__ import annotations

import argparse
import sys
import time

import yaml

from ..hw.modbus import ModbusRTU


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--slaves", type=int, nargs="+", required=True)
    ap.add_argument("--relays", type=int, default=7)
    ap.add_argument("--base", type=int, default=3, help="register of relay 1 (datasheet: 3)")
    ap.add_argument("--fc", type=int, default=6, choices=(5, 6))
    ap.add_argument("--on", type=int, default=1)
    ap.add_argument("--off", type=int, default=0)
    ap.add_argument("--hold", type=float, default=1.5)
    ap.add_argument("--out", default="relay_map.yaml")
    a = ap.parse_args(argv)
    print(__doc__)
    if input("Source MCBs open, only the control supply on, supervisor present? Type YES: ").strip() != "YES":
        sys.exit("stopped")
    bus = ModbusRTU(a.port, 9600, timeout=0.3)

    def put(slave, k, on):
        reg = a.base + k - 1
        if a.fc == 5:
            bus.write_coil(slave, reg, on)
        else:
            bus.write_single(slave, reg, a.on if on else a.off)

    found = {}
    try:
        for s in a.slaves:
            for k in range(1, a.relays + 1):
                put(s, k, False)
            for k in range(1, a.relays + 1):
                input(f"\nmodule {s} relay {k}: Enter to close for {a.hold:.1f} s ...")
                put(s, k, True)
                time.sleep(a.hold)
                put(s, k, False)
                ans = input("  contactor group/position that pulled in (e.g. 2/3), or '-': ").strip()
                note = input("  joins which source and which output (continuity, power off)? ").strip()
                found.setdefault(s, {})[k] = {"contactor": ans, "joins": note}
    finally:
        for s in a.slaves:
            for k in range(1, a.relays + 1):
                try:
                    put(s, k, False)
                except Exception:
                    pass
        with open(a.out, "w") as f:
            yaml.safe_dump(found, f, sort_keys=True)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
