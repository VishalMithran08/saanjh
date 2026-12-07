"""A pyserial stand-in for the whole crossbar panel's RS-485 bus: PZEM-014/016 meters, the MFM
14DC-M1 DC meter and the 7-channel relay modules. Used by the tests and by `panel --mock`, so the
same driver code that runs on the Pi (frames, CRC, retries) is exercised on a laptop."""
from __future__ import annotations

import struct
from typing import Dict

from .modbus import crc16, f32_regs, frame


class FakePanelSerial:
    def __init__(self, devices: Dict[int, dict], drop_every: int = 0):
        self.dev = devices
        self._out = b""
        self.n = 0
        self.drop_every = drop_every      # simulate a lost reply every N requests (0 = never)
        self.log = []

    def reset_input_buffer(self):
        self._out = b""

    def _regs(self, d: dict, func: int):
        t = d["type"]
        if t in ("pzem016", "pzem014", "pzem004t"):
            i = int(round(d.get("i", 0) * 1000)); p = int(round(d.get("p", 0) * 10)); e = int(d.get("e_wh", 0))
            return [int(round(d.get("v", 0) * 10)), i & 0xFFFF, i >> 16, p & 0xFFFF, p >> 16, e & 0xFFFF, e >> 16,
                    int(round(d.get("f", 50) * 10)), int(round(d.get("pf", 1.0) * 100)), 0]
        if t == "mfm14dc":
            o = d.get("order", "CDAB")
            return [0, 0, 0, 0] + f32_regs(d.get("v", 0), o) + f32_regs(d.get("i", 0), o) + f32_regs(d.get("p", 0), o)
        if t == "mfm_dc":
            return [0, 0] + f32_regs(d.get("i", 0), "CDAB") + f32_regs(d.get("v", 0), "CDAB")
        if t == "relay7":
            return d.setdefault("regs", [0] * 16)
        raise ValueError(t)

    def write(self, data: bytes):
        self.n += 1
        self._out = b""
        if struct.unpack("<H", data[-2:])[0] != crc16(data[:-2]):
            return
        slave, func = data[0], data[1]
        if slave not in self.dev or (self.drop_every and self.n % self.drop_every == 0):
            return
        d = self.dev[slave]
        self.log.append((slave, func, data[2:-2].hex()))
        if func in (3, 4):
            start, count = struct.unpack(">HH", data[2:6])
            regs = self._regs(d, func)
            if start + count > len(regs):
                self._out = frame(struct.pack(">BBB", slave, func | 0x80, 2))
                return
            body = regs[start:start + count]
            self._out = frame(struct.pack(">BBB", slave, func, 2 * count) + struct.pack(">" + "H" * count, *body))
        elif func == 6:
            reg, val = struct.unpack(">HH", data[2:6])
            if d["type"] == "relay7":
                d.setdefault("regs", [0] * 16)[reg] = val
            self._out = data
        elif func == 5:
            reg, val = struct.unpack(">HH", data[2:6])
            if d["type"] == "relay7":
                d.setdefault("regs", [0] * 16)[reg] = 1 if val == 0xFF00 else 0
            self._out = data
        else:
            self._out = frame(struct.pack(">BBB", slave, func | 0x80, 1))

    def read(self, n: int) -> bytes:
        out, self._out = self._out[:n], self._out[n:]
        return out

    # helpers for the bench plant
    def relay(self, slave: int, k: int, base: int = 3, on_value: int = 1) -> bool:
        return self.dev[slave].setdefault("regs", [0] * 16)[base + k - 1] == on_value
