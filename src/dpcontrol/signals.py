"""Time-domain test signals: r(t) references and d(t) input disturbances."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

Signal = Callable[[np.ndarray], np.ndarray]


def make_signal(spec: Optional[dict]) -> Signal:
    """Return a vectorised function f(t).

    {"type": "step",   "amplitude": A, "t0": t0}
    {"type": "ramp",   "slope": m, "t0": t0}
    {"type": "square", "amplitude": A, "period": P, "offset": c, "t0": t0}
    {"type": "sine",   "amplitude": A, "freq_hz": f, "offset": c, "t0": t0}
    {"type": "none"} or None  -> 0
    """
    if not spec or spec.get("type", "none") == "none":
        return lambda t: np.zeros_like(np.asarray(t, float))

    kind = spec["type"]
    t0 = float(spec.get("t0", 0.0))
    A = float(spec.get("amplitude", 1.0))
    c = float(spec.get("offset", 0.0))
    on = lambda t: (np.asarray(t, float) >= t0 - 1e-12)

    if kind == "step":
        return lambda t: A * on(t)
    if kind == "ramp":
        m = float(spec.get("slope", 1.0))
        return lambda t: m * np.maximum(np.asarray(t, float) - t0, 0.0)
    if kind == "square":
        P = float(spec["period"])
        return lambda t: on(t) * (c + A * np.where(((np.asarray(t, float) - t0) % P) < P / 2, 1.0, -1.0))
    if kind == "sine":
        f = float(spec["freq_hz"])
        return lambda t: on(t) * (c + A * np.sin(2 * np.pi * f * (np.asarray(t, float) - t0)))
    raise ValueError(f"unknown signal type {kind!r}")
