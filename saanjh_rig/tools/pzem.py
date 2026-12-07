"""PZEM meter helper: scan a bus, read a meter, give a meter its own address.

  python -m saanjh_rig.tools.pzem scan --port /dev/ttyUSB0
  python -m saanjh_rig.tools.pzem read --port /dev/ttyUSB0 --address 3
  python -m saanjh_rig.tools.pzem set-address --port /dev/ttyUSB0 --new 3   (ONE meter on the bus only)
  python -m saanjh_rig.tools.pzem reset-energy --port /dev/ttyUSB0 --address 3

Use --dc for PZEM-017 DC meters (9600 8N2). New PZEMs answer at the general address 0xF8; set each
one's address on its own before putting several on one bus.
"""
from __future__ import annotations

import argparse

from ..hw.modbus import ModbusError, ModbusRTU, parse_pzem_ac, parse_pzem_dc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["scan", "read", "set-address", "reset-energy"])
    p.add_argument("--port", default="/dev/ttyUSB0")
    p.add_argument("--address", type=int, default=0xF8)
    p.add_argument("--new", type=int)
    p.add_argument("--dc", action="store_true", help="PZEM-017 DC meter")
    a = p.parse_args(argv)
    bus = ModbusRTU(a.port, 9600, "N", 2 if a.dc else 1)
    count, parse = (8, parse_pzem_dc) if a.dc else (10, parse_pzem_ac)

    if a.cmd == "scan":
        for addr in list(range(1, 33)) + [0xF8]:
            try:
                r = parse(bus.read_input(addr, 0, count))
                print(f"address {addr:3d} (0x{addr:02X}): {r}")
            except (ModbusError, OSError):
                pass
    elif a.cmd == "read":
        print(parse(bus.read_input(a.address, 0, count)))
    elif a.cmd == "set-address":
        if not a.new or not 1 <= a.new <= 0xF7:
            raise SystemExit("--new must be 1..247")
        reg = 0x0002
        bus.write_single(0xF8, reg, a.new)
        print(f"address set to {a.new}; check with: read --address {a.new}")
    elif a.cmd == "reset-energy":
        bus.reset_energy(a.address)
        print("energy counter reset")


if __name__ == "__main__":
    main()
