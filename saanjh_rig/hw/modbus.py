"""Minimal Modbus-RTU master for Peacefair PZEM meters (no external Modbus library needed).

PZEM-004T v3.0 (TTL) and PZEM-016 (RS-485) share one register map: 9600 baud 8N1, function 0x04
reads input registers 0x0000-0x0009:
  voltage 0.1 V | current 0.001 A (32-bit) | power 0.1 W (32-bit) | energy 1 Wh (32-bit) |
  frequency 0.1 Hz | power factor 0.01 | alarm (0xFFFF = alarm)
32-bit values are sent low word first. Slave addresses 0x01-0xF7; 0xF8 is the general address that
works only when a single meter is on the bus (used to set an address).

The crossbar panel (PSG folder, "Smart Multi-Source Power Monitoring and Automatic Load Transfer
System") has ONE RS-485 bus at 9600 8N1 carrying: PZEM-016 meters at slaves 3 and 4, the Multispan
MFM 14DC-M1 DC meter at slave 1, and four 7-channel Modbus relay modules (factory slave 25; the
project document uses 26, 27, 28). Confirm every address with tools/busscan.py.

Multispan MFM 14DC-M1 (DC meter, datasheet in the PSG Datasheets folder): function 0x03 or 0x04,
32-bit floats "little endian byte swap": DC voltage at register 4, DC current at 6, DC watts at 8
(kWh at 0 and 2). The word/byte order is configurable because the datasheet wording is ambiguous;
busscan prints all four decodings so you can pick the one that matches the meter's display.

PZEM-017 (DC, RS-485) is assumed at 9600 baud 8N2 with input registers 0x0000-0x0007:
  voltage 0.01 V | current 0.01 A | power 0.1 W (32-bit) | energy 1 Wh (32-bit) | HV alarm | LV alarm
Check the DC meters actually fitted on the panel: if they are display-only meters, read the
battery voltage another way (for example an ADS1115 and a divider) or leave dc meters unset.
"""
from __future__ import annotations

import struct
import threading
import time
from typing import Dict, List, Optional


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def frame(payload: bytes) -> bytes:
    return payload + struct.pack("<H", crc16(payload))


class ModbusError(IOError):
    pass


class ModbusRTU:
    def __init__(self, port: str, baud: int = 9600, parity: str = "N", stopbits: int = 1,
                 timeout: float = 0.25, serial_obj=None):
        if serial_obj is None:
            import serial  # pyserial
            serial_obj = serial.Serial(port, baud, bytesize=8, parity=parity, stopbits=stopbits, timeout=timeout)
        self.ser = serial_obj
        self.lock = threading.Lock()
        self.gap = 3.5 * 11 / baud  # inter-frame silence

    def _xfer(self, req: bytes, expect: int) -> bytes:
        with self.lock:
            try:
                self.ser.reset_input_buffer()
            except Exception:
                pass
            self.ser.write(req)
            resp = self.ser.read(expect)
            time.sleep(self.gap)
        if len(resp) < 4:
            raise ModbusError(f"no/short reply ({len(resp)} bytes) to {req.hex()}")
        if resp[1] & 0x80:
            raise ModbusError(f"exception code {resp[2]} from slave {resp[0]}")
        if len(resp) != expect:
            raise ModbusError(f"reply length {len(resp)} != {expect}")
        if struct.unpack("<H", resp[-2:])[0] != crc16(resp[:-2]):
            raise ModbusError("bad CRC")
        return resp

    def read_input(self, slave: int, start: int, count: int) -> List[int]:
        req = frame(struct.pack(">BBHH", slave, 0x04, start, count))
        resp = self._xfer(req, 5 + 2 * count)
        n = resp[2]
        return list(struct.unpack(">" + "H" * (n // 2), resp[3:3 + n]))

    def read_holding(self, slave: int, start: int, count: int) -> List[int]:
        req = frame(struct.pack(">BBHH", slave, 0x03, start, count))
        resp = self._xfer(req, 5 + 2 * count)
        n = resp[2]
        return list(struct.unpack(">" + "H" * (n // 2), resp[3:3 + n]))

    def read(self, slave: int, start: int, count: int, func: int = 4) -> List[int]:
        return self.read_input(slave, start, count) if func == 4 else self.read_holding(slave, start, count)

    def write_single(self, slave: int, reg: int, value: int) -> None:
        req = frame(struct.pack(">BBHH", slave, 0x06, reg, value))
        self._xfer(req, 8)

    def write_coil(self, slave: int, coil: int, on: bool) -> None:
        req = frame(struct.pack(">BBHH", slave, 0x05, coil, 0xFF00 if on else 0x0000))
        self._xfer(req, 8)

    def reset_energy(self, slave: int) -> None:
        self._xfer(frame(struct.pack(">BB", slave, 0x42)), 4)


def _u32(lo: int, hi: int) -> int:
    return (hi << 16) | lo


def parse_pzem_ac(r: List[int]) -> Dict[str, float]:
    return dict(v=r[0] / 10.0, i=_u32(r[1], r[2]) / 1000.0, p=_u32(r[3], r[4]) / 10.0,
                e_wh=float(_u32(r[5], r[6])), f=r[7] / 10.0, pf=r[8] / 100.0, alarm=r[9] == 0xFFFF)


def parse_pzem_dc(r: List[int]) -> Dict[str, float]:
    return dict(v=r[0] / 100.0, i=r[1] / 100.0, p=_u32(r[2], r[3]) / 10.0, e_wh=float(_u32(r[4], r[5])))


def f32(r0: int, r1: int, order: str = "CDAB") -> float:
    """Decode a 32-bit float from two registers. order names the byte order of the value A B C D
    (A = most significant) as it arrives: ABCD = big-endian, CDAB = word-swapped (common
    'little endian byte swap'), BADC = byte-swapped, DCBA = fully reversed."""
    raw = struct.pack(">HH", r0, r1)          # bytes as received: r0hi r0lo r1hi r1lo
    perm = {"ABCD": (0, 1, 2, 3), "CDAB": (2, 3, 0, 1), "BADC": (1, 0, 3, 2), "DCBA": (3, 2, 1, 0)}[order]
    b = bytes(raw[i] for i in perm)
    return struct.unpack(">f", b)[0]


def f32_regs(value: float, order: str = "CDAB") -> List[int]:
    """Inverse of f32 (used by the fake bus and tests)."""
    b = struct.pack(">f", value)
    perm = {"ABCD": (0, 1, 2, 3), "CDAB": (2, 3, 0, 1), "BADC": (1, 0, 3, 2), "DCBA": (3, 2, 1, 0)}[order]
    raw = bytearray(4)
    for dst, src in enumerate(perm):
        raw[src] = b[dst]
    return list(struct.unpack(">HH", bytes(raw)))


def parse_mfm14dc(r: List[int], order: str = "CDAB") -> Dict[str, float]:
    """Registers 4..9 of the MFM 14DC-M1: V, A, W as floats."""
    return dict(v=f32(r[0], r[1], order), i=f32(r[2], r[3], order), p=f32(r[4], r[5], order))


def parse_mfm_dc(r: List[int]) -> Dict[str, float]:
    """The MFM 14DC-M1 exactly as the panel's original code reads it (pzem_read_fixed.py): function 4,
    registers 0-5, current float at 2-3, voltage float at 4-5, word-swapped (CDAB). P = V x I."""
    i = f32(r[2], r[3], "CDAB")
    v = f32(r[4], r[5], "CDAB")
    if abs(i) < 0.05:
        i = 0.0
    return dict(v=v, i=i, p=v * i)


PRESETS = {
    "pzem004t": dict(start=0, count=10, parse=parse_pzem_ac, parity="N", stopbits=1),
    "pzem016": dict(start=0, count=10, parse=parse_pzem_ac, parity="N", stopbits=1),
    "pzem017": dict(start=0, count=8, parse=parse_pzem_dc, parity="N", stopbits=2),
    "pzem014": dict(start=0, count=10, parse=parse_pzem_ac, parity="N", stopbits=1),
    "mfm14dc": dict(start=4, count=6, parse=parse_mfm14dc, parity="N", stopbits=1, func=3),
    "mfm_dc": dict(start=0, count=6, parse=parse_mfm_dc, parity="N", stopbits=1, func=4),
}


class FakePzemSerial:
    """A pyserial stand-in that answers like PZEM meters; used by the tests and `--fake-serial` runs."""

    def __init__(self, meters: Dict[int, Dict[str, float]], kind: str = "pzem004t"):
        self.meters = meters
        self.kind = kind
        self._out = b""

    def reset_input_buffer(self):
        self._out = b""

    def write(self, data: bytes):
        slave, func = data[0], data[1]
        if struct.unpack("<H", data[-2:])[0] != crc16(data[:-2]) or slave not in self.meters:
            self._out = b""
            return
        m = self.meters[slave]
        if func == 0x04:
            if self.kind == "pzem017":
                p = int(round(m["p"] * 10)); e = int(m.get("e_wh", 0))
                regs = [int(round(m["v"] * 100)), int(round(m["i"] * 100)), p & 0xFFFF, p >> 16, e & 0xFFFF, e >> 16, 0, 0]
            else:
                i = int(round(m["i"] * 1000)); p = int(round(m["p"] * 10)); e = int(m.get("e_wh", 0))
                regs = [int(round(m["v"] * 10)), i & 0xFFFF, i >> 16, p & 0xFFFF, p >> 16, e & 0xFFFF, e >> 16,
                        int(round(m.get("f", 50) * 10)), int(round(m.get("pf", 1.0) * 100)), 0]
            body = struct.pack(">BBB", slave, 0x04, 2 * len(regs)) + struct.pack(">" + "H" * len(regs), *regs)
            self._out = frame(body)
        elif func == 0x06:
            self._out = data
        elif func == 0x42:
            m["e_wh"] = 0
            self._out = data
        else:
            self._out = frame(struct.pack(">BBB", slave, func | 0x80, 1))

    def read(self, n: int) -> bytes:
        out, self._out = self._out[:n], self._out[n:]
        return out


class MeterBus:
    """Reads named meters (from config `meters.devices`) on one or more serial ports."""

    def __init__(self, meters_cfg: dict, serial_factory=None):
        self.devices = dict(meters_cfg.get("devices") or {})
        default_port = (meters_cfg.get("bus") or {}).get("port", "/dev/ttyUSB0")
        baud = int((meters_cfg.get("bus") or {}).get("baud", 9600))
        self.ports: Dict[tuple, ModbusRTU] = {}
        for name, d in self.devices.items():
            preset = PRESETS[d.get("type", "pzem004t")]
            key = (d.get("port", default_port), preset["parity"], preset["stopbits"])
            if key not in self.ports:
                ser = serial_factory(key) if serial_factory else None
                self.ports[key] = ModbusRTU(key[0], baud, key[1], key[2], serial_obj=ser)
            d["_bus"] = self.ports[key]
            d["_preset"] = preset
        self.last: Dict[str, dict] = {}
        self.errors: Dict[str, int] = {n: 0 for n in self.devices}

    def read(self, name: str) -> Optional[dict]:
        d = self.devices[name]
        try:
            pr = d["_preset"]
            regs = d["_bus"].read(int(d["address"]), pr["start"], pr["count"], int(d.get("func", pr.get("func", 4))))
            if d.get("type") == "mfm14dc":
                val = pr["parse"](regs, d.get("float_order", "CDAB"))
            else:
                val = pr["parse"](regs)
            val["stale"] = False
            self.last[name] = val
            return val
        except (ModbusError, OSError):
            self.errors[name] += 1
            if name in self.last:
                v = dict(self.last[name])
                v["stale"] = True
                return v
            return None
