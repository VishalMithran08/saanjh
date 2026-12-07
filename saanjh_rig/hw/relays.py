"""Relay outputs: RS-485 Modbus relay modules, Raspberry Pi 5 GPIO (gpiozero), an MCP23017, or a mock.

The crossbar panel's relays are NOT on the Pi's GPIO: they are four 7-channel Modbus RTU relay
modules on the RS-485 bus (driver `modbus_relay`). The October configs assumed GPIO; use
config/panel_crossbar.yaml for the real panel.

Channel names come from the config (`relays.banks.<bank>.pins`). "on" always means the relay
coil is energised, whatever the module's input polarity (most blue 4-channel modules are
active-low). Safety rules enforced here, independent of the control logic above:

* every channel starts OFF, before anything else runs;
* exclusive groups: at most one channel of a group may be on (one group per home's source
  contactors, so two sources can never be paralleled through a home);
* `all_off()` runs on exit, on Ctrl-C and on any exception in the runner.

The Pi 5 does not support RPi.GPIO; gpiozero (lgpio backend) is the supported library.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple


class InterlockError(RuntimeError):
    pass


class _MockDriver:
    def __init__(self):
        self.level: Dict[int, bool] = {}

    def setup(self, pin: int) -> None:
        self.level[pin] = False

    def set(self, pin: int, on: bool) -> None:
        self.level[pin] = on

    def close(self) -> None:
        pass


class _GpioDriver:
    """gpiozero on the Pi 5. initial_value=False keeps the relay de-energised from the first instant."""

    def __init__(self, active_low: bool):
        from gpiozero import DigitalOutputDevice  # imported here so laptops without gpiozero still work
        self._cls = DigitalOutputDevice
        self.active_low = active_low
        self.dev = {}

    def setup(self, pin: int) -> None:
        self.dev[pin] = self._cls(pin, active_high=not self.active_low, initial_value=False)

    def set(self, pin: int, on: bool) -> None:
        if on:
            self.dev[pin].on()
        else:
            self.dev[pin].off()

    def close(self) -> None:
        for d in self.dev.values():
            d.off()
            d.close()


class _Mcp23017Driver:
    """16 outputs on I2C (default address 0x20) for the homes board: appliance relays and buzzers."""

    IODIRA, IODIRB, OLATA, OLATB = 0x00, 0x01, 0x14, 0x15

    def __init__(self, address: int, bus: int, active_low: bool):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.addr = address
        self.active_low = active_low
        self.olat = 0xFFFF if active_low else 0x0000
        self._write()
        self.bus.write_byte_data(self.addr, self.IODIRA, 0x00)
        self.bus.write_byte_data(self.addr, self.IODIRB, 0x00)

    def _write(self) -> None:
        self.bus.write_byte_data(self.addr, self.OLATA, self.olat & 0xFF)
        self.bus.write_byte_data(self.addr, self.OLATB, (self.olat >> 8) & 0xFF)

    def setup(self, pin: int) -> None:
        self.set(pin, False)

    def set(self, pin: int, on: bool) -> None:
        level = (not on) if self.active_low else on
        if level:
            self.olat |= (1 << pin)
        else:
            self.olat &= ~(1 << pin)
        self._write()

    def close(self) -> None:
        self.olat = 0xFFFF if self.active_low else 0x0000
        self._write()
        self.bus.close()


class _ModbusRelayDriver:
    """One 7-channel RS-485 relay module (datasheet: Modbus RTU, 9600 8N1, factory slave 25,
    relay outputs at registers 3-9, digital inputs at 0-1).

    `pin` is the relay number 1..7. Writing uses function 6 (write single register) with
    on_value / off_value at register register_base + pin - 1. Boards differ (some want FC 5 coils,
    some 0x0100 / 0x0200), so all of it is configurable; check one module with
    tools/relay_probe.py, contactor main circuits isolated, before trusting the map.
    """

    def __init__(self, bus, slave: int, register_base: int = 3, write_fc: int = 6, on_value: int = 1,
                 off_value: int = 0, verify: bool = False, retries: int = 2):
        if bus is None:
            raise ValueError("modbus_relay bank needs the RS-485 bus (meters.bus) to be open")
        self.bus = bus
        self.slave = int(slave)
        self.base = int(register_base)
        self.fc = int(write_fc)
        self.on_v, self.off_v = int(on_value), int(off_value)
        self.verify = verify
        self.retries = retries

    def _reg(self, pin: int) -> int:
        return self.base + int(pin) - 1

    def setup(self, pin: int) -> None:
        self.set(pin, False)

    def set(self, pin: int, on: bool) -> None:
        reg, val = self._reg(pin), (self.on_v if on else self.off_v)
        last = None
        for _ in range(self.retries + 1):
            try:
                if self.fc == 5:
                    self.bus.write_coil(self.slave, reg, on)
                else:
                    self.bus.write_single(self.slave, reg, val)
                if self.verify and self.fc == 6:
                    got = self.bus.read_holding(self.slave, reg, 1)[0]
                    if got != val:
                        raise IOError(f"relay {self.slave}/{pin}: wrote {val}, read back {got}")
                return
            except Exception as e:   # retry, then give up loudly (the caller opens everything)
                last = e
        raise IOError(f"relay module {self.slave} relay {pin}: {last}")

    def close(self) -> None:
        pass


class RelayBank:
    def __init__(self, relays_cfg: dict, mock: bool = True, clock=None, modbus=None):
        self.clock = clock
        self.map: Dict[str, Tuple[object, int]] = {}
        self.state: Dict[str, bool] = {}
        self.groups: Dict[str, List[str]] = {}
        self.group_of: Dict[str, str] = {}
        self.history: List[Tuple[float, str, bool]] = []
        self.drivers = []
        for bname, b in (relays_cfg.get("banks") or {}).items():
            kind = "mock" if mock else b.get("driver", "gpiozero")
            active_low = bool(b.get("active_low", True))
            if kind == "mock":
                drv = _MockDriver()
            elif kind == "gpiozero":
                drv = _GpioDriver(active_low)
            elif kind == "mcp23017":
                drv = _Mcp23017Driver(int(b.get("address", 0x20)), int(b.get("i2c_bus", 1)), active_low)
            elif kind == "modbus_relay":
                drv = _ModbusRelayDriver(modbus, b["slave"], b.get("register_base", 3), b.get("write_fc", 6),
                                         b.get("on_value", 1), b.get("off_value", 0), bool(b.get("verify", False)))
            else:
                raise ValueError(f"relay bank {bname}: unknown driver {kind}")
            self.drivers.append(drv)
            for ch, pin in (b.get("pins") or {}).items():
                drv.setup(int(pin))
                self.map[ch] = (drv, int(pin))
                self.state[ch] = False
        self.coil_enable: Optional[str] = relays_cfg.get("coil_enable")

    # ------------------------------------------------------------------------------------
    def ensure(self, ch: str) -> None:
        """Mock configs may omit pins; create a mock channel on first use."""
        if ch not in self.map:
            drv = _MockDriver()
            drv.setup(0)
            self.map[ch] = (drv, 0)
            self.state[ch] = False

    def add_exclusive_group(self, name: str, channels: Iterable[str]) -> None:
        chans = [c for c in channels if c]
        for c in chans:
            self.ensure(c)
            if c in self.group_of:
                raise InterlockError(f"channel {c} is already in group {self.group_of[c]}")
            self.group_of[c] = name
        self.groups[name] = chans

    def _t(self) -> float:
        return self.clock.wall() if self.clock else 0.0

    def on(self, ch: str) -> None:
        self.ensure(ch)
        g = self.group_of.get(ch)
        if g:
            others = [c for c in self.groups[g] if c != ch and self.state[c]]
            if others:
                raise InterlockError(f"refusing to close {ch}: {others} still closed in group {g}")
        drv, pin = self.map[ch]
        drv.set(pin, True)
        self.state[ch] = True
        self.history.append((self._t(), ch, True))

    def off(self, ch: str) -> None:
        self.ensure(ch)
        drv, pin = self.map[ch]
        drv.set(pin, False)
        self.state[ch] = False
        self.history.append((self._t(), ch, False))

    def set(self, ch: str, on: bool) -> None:
        (self.on if on else self.off)(ch)

    def is_on(self, ch: str) -> bool:
        return self.state.get(ch, False)

    def enable_coils(self) -> None:
        if self.coil_enable:
            self.on(self.coil_enable)

    def all_off(self) -> None:
        for ch in list(self.state):
            if ch != self.coil_enable:
                try:
                    self.off(ch)
                except Exception:
                    pass
        if self.coil_enable:
            try:
                self.off(self.coil_enable)
            except Exception:
                pass

    def close(self) -> None:
        self.all_off()
        for d in self.drivers:
            try:
                d.close()
            except Exception:
                pass
