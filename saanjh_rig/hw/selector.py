"""Per-home source selection through contactors: break-before-make with a dead time.

On the crossbar panel a home (a contactor-group output) can be fed from the AC source or from one of
the two inverters. Those sources are not synchronised, so two of a home's source contactors must
never be closed together. This class (a) opens the closed contactor, (b) waits a dead time longer
than the contactor drop-out and arc time, and only then (c) closes the new one. The relay bank's
exclusive group refuses an overlapping close even if this logic were wrong; fit the hardware
interlock too (normally-closed auxiliary contacts of each source contactor in series with the other
coils of the same home).

Opening (trip, rotation, lockout) is immediate. Re-closing or changing source waits a minimum
dwell so a contactor cannot chatter.
"""
from __future__ import annotations

from typing import Dict, Optional

from .relays import RelayBank


class SourceSelector:
    def __init__(self, home_id: str, channels: Dict[str, str], relays: RelayBank, clock,
                 dead_time_s: float = 0.3, min_dwell_s: float = 2.0):
        self.home = home_id
        self.ch = {s: c for s, c in channels.items() if c}
        self.relays = relays
        self.clock = clock
        self.dead = float(dead_time_s)
        self.dwell = float(min_dwell_s)
        relays.add_exclusive_group(f"supply:{home_id}", self.ch.values())
        self.current: Optional[str] = None
        self.desired: Optional[str] = None
        self.last_change = -1e18
        self.switches = 0

    def request(self, source: Optional[str]) -> None:
        if source is not None and source not in self.ch:
            raise ValueError(f"{self.home}: no contactor for source {source}")
        self.desired = source
        self.apply()

    def apply(self) -> None:
        if self.desired == self.current:
            return
        now = self.clock.wall()
        if self.desired is None:
            self._open_all()
            self.current = None
            self.last_change = now
            self.switches += 1
            return
        if now - self.last_change < self.dwell:
            return  # stays pending; retried on the next tick
        self._open_all()
        if self.current is not None:
            self.clock.sleep_wall(self.dead)
        self.relays.on(self.ch[self.desired])
        self.current = self.desired
        self.last_change = self.clock.wall()
        self.switches += 1

    def _open_all(self) -> None:
        for c in self.ch.values():
            if self.relays.is_on(c):
                self.relays.off(c)

    @property
    def pending(self) -> bool:
        return self.desired != self.current
