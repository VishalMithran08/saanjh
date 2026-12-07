"""Week-1 tool: trace which Pi output drives which contactor, with the power circuit dead.

The panel came with no wiring diagram, so before Saanjh switches anything we map it:

  1. Open the MCBs of the AC source and both inverters; keep only the 5 V / 12 V control supply on.
  2. python -m saanjh_rig.tools.trace --pins 5 6 12 13 16 17 18 19 20 21 22 23 24 25 26 27
  3. For each pin the tool energises the relay for 1.5 s. Watch which contactor pulls in (its
     indicator window moves) and type its group and position, then - with a multimeter on
     continuity, power still off - which source terminal and which output it joins.
  4. The answers are written to channel_map.yaml; copy them into config/rig_*.yaml.

Run it only on the Pi, only with the power circuit isolated, and with someone supervising.
"""
from __future__ import annotations

import argparse
import sys
import time

import yaml


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pins", type=int, nargs="+", required=True, help="BCM GPIO numbers wired to the relay modules")
    p.add_argument("--active-high", action="store_true", help="relay modules switch on a HIGH input (most are active-low)")
    p.add_argument("--hold", type=float, default=1.5)
    p.add_argument("--out", default="channel_map.yaml")
    a = p.parse_args(argv)

    print(__doc__)
    if input("Power circuit isolated (all source MCBs open) and supervised? Type YES: ").strip() != "YES":
        sys.exit("stopped")
    from gpiozero import DigitalOutputDevice
    devs = {pin: DigitalOutputDevice(pin, active_high=a.active_high, initial_value=False) for pin in a.pins}
    found = {}
    try:
        for pin, d in devs.items():
            input(f"\nGPIO {pin}: press Enter to energise for {a.hold:.1f} s ...")
            d.on()
            time.sleep(a.hold)
            d.off()
            grp = input("  which contactor pulled in? group,position (e.g. 2,3) or Enter if none: ").strip()
            if not grp:
                continue
            what = input("  it joins which source to which output? (e.g. 'AC source -> output 2'): ").strip()
            g, pos = (int(x) for x in grp.split(","))
            name = f"K{4 * (g - 1) + pos}"
            found[name] = dict(gpio=pin, group=g, position=pos, joins=what)
            print(f"  -> {name}")
    finally:
        for d in devs.values():
            d.off()
            d.close()
    with open(a.out, "w") as f:
        yaml.safe_dump(dict(channels=found, active_low=not a.active_high), f, sort_keys=True)
    print(f"\nwrote {a.out}: {len(found)} channels. Put the pins under relays.banks.rig.pins and each home's "
          f"supply map in config/rig_*.yaml.")


if __name__ == "__main__":
    main()
