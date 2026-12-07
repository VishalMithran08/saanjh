"""Saanjh's allocation rule: water-filling with personal floors.

Given a budget B for a group of homes (a DT, or one phase of it), demands d_i and floors f_i, find
the common cap c such that

    sum_i min(d_i, max(c, f_i)) = B

Every home is limited to max(c, f_i): nobody is pushed below their essential floor, and above the
floors everyone is treated alike. If even the floors do not fit (sum_i min(d_i, f_i) > B) the
allocation is infeasible: all homes sit at their floors and the shortfall goes to residual
rotation, r = (X - Xmax) / (1 - Xmax) of the window.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def served(d: float, f: float, c: float) -> float:
    return min(d, max(c, f))


def water_fill(demand: Dict[str, float], floors: Dict[str, float], budget: float, tol: float = 1e-3
               ) -> Tuple[float, bool]:
    """Return (c, feasible). c = +inf when no cap is needed."""
    if not demand:
        return float("inf"), True
    total = sum(demand.values())
    if total <= budget + tol:
        return float("inf"), True
    floor_total = sum(min(demand[h], floors[h]) for h in demand)
    if floor_total >= budget - tol:
        return 0.0, False
    lo, hi = 0.0, max(demand.values())
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = sum(served(demand[h], floors[h], mid) for h in demand)
        if s > budget:
            hi = mid
        else:
            lo = mid
    return lo, True


def limits(floors: Dict[str, float], c: float) -> Dict[str, float]:
    """Per-home limit written to the meter: max(c, f_i)."""
    return {h: max(c, f) for h, f in floors.items()}


def rotation_share(x_cut: float, x_max: float) -> float:
    """Share of the window a home must be rotated off when the cut exceeds what caps can absorb."""
    if x_cut <= x_max:
        return 0.0
    return min(1.0, (x_cut - x_max) / max(1e-9, 1.0 - x_max))


def water_fill_quantile(samples: np.ndarray, floors: np.ndarray, budget: float, q: float = 0.7
                        ) -> Tuple[float, bool]:
    """Cap level c for a planning quantile of the AGGREGATE served load.

    samples: (draws x homes) demand scenarios for one block (independent households, so row k across
    homes is one joint evening). Finds the largest c with
        quantile_q( sum_i min(D_ki, max(c, f_i)) ) <= budget.
    Planning each home at its own 70th percentile would assume every heavy appliance runs at once;
    planning the aggregate keeps the diversity a feeder actually has.
    """
    f = np.asarray(floors, dtype=float)

    def agg(c):
        return float(np.quantile(np.minimum(samples, np.maximum(c, f)).sum(1), q))

    if agg(np.inf) <= budget:
        return float("inf"), True
    if agg(0.0) > budget:
        return 0.0, False
    lo, hi = 0.0, float(samples.max())
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if agg(mid) > budget:
            hi = mid
        else:
            lo = mid
    return lo, True
