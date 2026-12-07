"""Find every device on the panel's RS-485 bus and show what it says. Read-only: it never writes.

  python -m saanjh_rig.tools.busscan --port /dev/ttyAMA4 --from 1 --to 30

For each address it tries the reads the panel's original code uses:
  function 4, registers 0-9   PZEM-016 (voltage, current, power, frequency, power factor)
  function 4, registers 0-5   MFM 14DC-M1 DC meter (current at 2-3, voltage at 4-5, word-swapped floats)
  function 3, registers 3-7   relay module (state of relays 3-7: 1 = on)
Any reply counts as "this device is there", even a Modbus error reply (the device answered, it just
does not have that register). An address that never replies is not printed.

Expected on the panel: relay modules 25-28; DC meters 1-2 (if powered); PZEMs 3-4 only while
their AC source is on (a PZEM-016 is powered by the AC it measures).
"""
from __future__ import annotations

import argparse

from ..hw.modbus import ModbusError, ModbusRTU, parse_mfm_dc, parse_pzem_ac


def scan_address(bus: ModbusRTU, addr: int):
    """Lines describing what `addr` answered; [] if it never replied."""
    lines, refused = [], []

    def attempt(label, fn):
        try:
            return fn()
        except ModbusError as e:
            msg = str(e)
            if not msg.startswith("no/short reply"):
                refused.append(f"{label}: {msg}")   # it replied, with an error or a bad frame
            return None
        except OSError:
            return None

    r = attempt("function 4, registers 0-9", lambda: bus.read_input(addr, 0, 10))
    if r is not None:
        m = parse_pzem_ac(r)
        lines.append(f"PZEM-like (fn 4, 0-9): {m['v']:.1f} V  {m['i']:.3f} A  {m['p']:.1f} W  "
                     f"{m['f']:.1f} Hz  pf {m['pf']:.2f}")
    r = attempt("function 4, registers 0-5", lambda: bus.read_input(addr, 0, 6))
    if r is not None:
        m = parse_mfm_dc(r)
        lines.append(f"DC-meter-like (fn 4, 0-5, as the original panel software reads it): {m['v']:.2f} V  {m['i']:.3f} A  {m['p']:.1f} W")
    r = attempt("function 3, registers 3-7", lambda: bus.read_holding(addr, 3, 5))
    if r is not None:
        lines.append(f"relay states (fn 3, registers 3-7): {r}   (1 = on)")
    if not lines and refused:
        lines.append("answers, but refused these reads:")
        lines += ["   " + x for x in refused]
    return lines


def main(argv=None, serial_obj=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyAMA4", help="/dev/ttyAMA4 = Pi pins 32/33, /dev/ttyAMA0 = pins 8/10")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--from", dest="lo", type=int, default=1)
    ap.add_argument("--to", dest="hi", type=int, default=30)
    a = ap.parse_args(argv)
    bus = ModbusRTU(a.port, a.baud, timeout=0.3, serial_obj=serial_obj)
    found = []
    for addr in range(a.lo, a.hi + 1):
        lines = scan_address(bus, addr)
        if lines:
            found.append(addr)
            print(f"address {addr}:")
            for x in lines:
                print("   " + x)
    print(f"done. Answered: {found if found else 'nobody'}")
    if not found:
        print("Nothing answered: check the panel is powered, swap A and B, and check the port (ls -l /dev/ttyAMA4).")
    return found


if __name__ == "__main__":
    main()
