"""Grid time versus wall time.

All Saanjh logic runs in grid minutes since midnight (19:00 = 1140). On the bench a whole
evening is compressed: at speed 60, one grid minute passes per wall second, so a 17:00-23:30
evening takes 6.5 minutes and a 15-minute block takes 15 seconds. Hardware timing that must stay
real (contactor dead time, minimum dwell) is always in wall seconds.
"""
from __future__ import annotations

import time


class SimClock:
    """Advanced by the runner; used for tests and fast mock runs (no sleeping)."""

    realtime = False

    def __init__(self, t0: float):
        self.t = float(t0)
        self._wall = 0.0

    def now(self) -> float:
        return self.t

    def advance(self, dt_min: float) -> None:
        self.t += dt_min
        self._wall += dt_min  # pretend one wall second per grid minute for dwell bookkeeping

    def wall(self) -> float:
        return self._wall

    def sleep_wall(self, seconds: float) -> None:
        self._wall += seconds


class WallClock:
    """Real time, compressed by `speed` (grid seconds per wall second)."""

    realtime = True

    def __init__(self, t0: float, speed: float = 60.0):
        self.t0 = float(t0)
        self.speed = float(speed)
        self.w0 = time.monotonic()
        self.t = self.t0

    def now(self) -> float:
        self.t = self.t0 + (time.monotonic() - self.w0) * self.speed / 60.0
        return self.t

    def wall(self) -> float:
        return time.monotonic()

    def sleep_wall(self, seconds: float) -> None:
        time.sleep(seconds)

    def sleep_until(self, t_grid: float) -> None:
        wait = (t_grid - self.now()) * 60.0 / self.speed
        if wait > 0:
            time.sleep(wait)
