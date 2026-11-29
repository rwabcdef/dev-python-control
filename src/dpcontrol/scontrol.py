"""Continuous-time (s-domain) controllers."""
from __future__ import annotations

from dataclasses import dataclass

import control as ct
import numpy as np


@dataclass
class ContinuousPID:
    """C(s) = Kp + Ki/s + Kd*s/(Tf*s + 1)   (filtered derivative)."""

    Kp: float = 0.0
    Ki: float = 0.0
    Kd: float = 0.0
    Tf: float = 0.0

    def tf(self) -> ct.TransferFunction:
        C = ct.tf([float(self.Kp)], [1.0])
        if self.Ki:
            C = C + ct.tf([float(self.Ki)], [1.0, 0.0])
        if self.Kd:
            if self.Tf <= 0:
                raise ValueError("continuous PID with Kd != 0 needs a derivative filter Tf > 0 "
                                 "(a pure derivative is improper)")
            C = C + ct.tf([float(self.Kd), 0.0], [float(self.Tf), 1.0])
        return C

    def gains(self) -> dict:
        return {"Kp": self.Kp, "Ki": self.Ki, "Kd": self.Kd, "Tf": self.Tf}


def make_continuous_controller(spec: dict):
    """Return (C(s), ContinuousPID or None) from a spec dict.

    {"type": "pid", "Kp":.., "Ki":.., "Kd":.., "Tf":..}
    {"type": "tf",  "num": [...], "den": [...]}
    """
    kind = spec.get("type", "pid")
    if kind == "pid":
        pid = ContinuousPID(**{k: float(spec.get(k, 0.0)) for k in ("Kp", "Ki", "Kd", "Tf")})
        return pid.tf(), pid
    if kind == "tf":
        return ct.tf(np.asarray(spec["num"], float), np.asarray(spec["den"], float)), None
    raise ValueError(f"unknown continuous controller type {kind!r} (use 'pid' or 'tf')")
