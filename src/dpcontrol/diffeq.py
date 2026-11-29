"""Bespoke difference-equation controllers (z-domain, run sample-by-sample).

Every controller is a plain Python object with:

    reset()              -> clear internal state
    update(r, y) -> u    -> called once per sample k with reference r[k] and
                            measurement y[k]; returns the control u[k]
    linear_model()       -> optional (Cr(z), Cy(z)) such that, ignoring any
                            nonlinearity (saturation etc.),
                                U(z) = Cr(z) R(z) - Cy(z) Y(z)
                            Return None if there is no meaningful linear model;
                            z-domain linear analysis is then skipped.

Write your own by subclassing DifferenceEquationController (see
examples/custom_controllers.py).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import Optional, Sequence, Tuple

import control as ct
import numpy as np

LinearModel = Optional[Tuple[ct.TransferFunction, ct.TransferFunction]]


class DifferenceEquationController(ABC):
    """Base class for sample-by-sample controllers."""

    def __init__(self, Ts: float, u_min: Optional[float] = None, u_max: Optional[float] = None,
                 **_ignored):
        if Ts <= 0:
            raise ValueError("Ts must be > 0")
        self.Ts = float(Ts)
        self.u_min = -np.inf if u_min is None else float(u_min)
        self.u_max = np.inf if u_max is None else float(u_max)
        if self.u_min >= self.u_max:
            raise ValueError("u_min must be < u_max")

    # -- interface ---------------------------------------------------------
    def reset(self) -> None:  # pragma: no cover - trivial default
        pass

    @abstractmethod
    def update(self, r: float, y: float) -> float:
        """Compute u[k] from r[k], y[k]."""

    def linear_model(self) -> LinearModel:
        return None

    def describe(self) -> str:
        return type(self).__name__

    # -- helpers -----------------------------------------------------------
    @property
    def has_limits(self) -> bool:
        return np.isfinite(self.u_min) or np.isfinite(self.u_max)

    def saturate(self, u: float) -> float:
        return float(min(max(u, self.u_min), self.u_max))


class LinearDifferenceEquation(DifferenceEquationController):
    """General error-driven linear difference equation

        a0 u[k] + a1 u[k-1] + ... + an u[k-n] = b0 e[k] + b1 e[k-1] + ... + bm e[k-m]

    with e = r - y, i.e. C(z) = (b0 + b1 z^-1 + ...)/(a0 + a1 z^-1 + ...).

    If u_min/u_max are given, the *saturated* value is stored in the u history,
    which gives inherent anti-windup for integrating controllers.
    """

    def __init__(self, b: Sequence[float], a: Sequence[float], Ts: float, **kw):
        super().__init__(Ts, **kw)
        b = np.atleast_1d(np.asarray(b, float))
        a = np.atleast_1d(np.asarray(a, float))
        if a.size == 0 or a[0] == 0:
            raise ValueError("a[0] must be non-zero")
        self.b = b / a[0]
        self.a = a / a[0]
        self.reset()

    @classmethod
    def from_tf(cls, Cz: ct.TransferFunction, **kw) -> "LinearDifferenceEquation":
        """Build from a discrete transfer function in positive powers of z."""
        if not Cz.isdtime(strict=True):
            raise ValueError("from_tf needs a discrete-time transfer function")
        num = np.trim_zeros(np.atleast_1d(np.asarray(Cz.num[0][0], float)), "f")
        den = np.trim_zeros(np.atleast_1d(np.asarray(Cz.den[0][0], float)), "f")
        if len(num) > len(den):
            raise ValueError("controller is non-causal (numerator degree > denominator degree)")
        num = np.concatenate([np.zeros(len(den) - len(num)), num])
        return cls(num, den, Ts=Cz.dt, **kw)

    def reset(self) -> None:
        self._e = deque([0.0] * len(self.b), maxlen=len(self.b))
        self._u = deque([0.0] * max(len(self.a) - 1, 1), maxlen=max(len(self.a) - 1, 1))

    def update(self, r: float, y: float) -> float:
        self._e.appendleft(r - y)
        u = float(np.dot(self.b, self._e))
        if len(self.a) > 1:
            u -= float(np.dot(self.a[1:], list(self._u)[: len(self.a) - 1]))
        u = self.saturate(u)
        self._u.appendleft(u)
        return u

    def transfer_function(self) -> ct.TransferFunction:
        n = max(len(self.b), len(self.a))
        num = np.concatenate([self.b, np.zeros(n - len(self.b))])
        den = np.concatenate([self.a, np.zeros(n - len(self.a))])
        return ct.tf(num, den, self.Ts)

    def linear_model(self) -> LinearModel:
        C = self.transfer_function()
        return C, C

    def describe(self) -> str:
        terms = [(v, f"e[k-{i}]" if i else "e[k]") for i, v in enumerate(self.b) if v != 0]
        terms += [(-v, f"u[k-{i}]") for i, v in enumerate(self.a) if i and v != 0]
        rhs = "".join((" - " if v < 0 else " + ") + f"{abs(v):.6g}·{name}"
                      for v, name in terms).lstrip(" +") or "0"
        if rhs.startswith("- "):
            rhs = "-" + rhs[2:]
        sat = f", saturated to [{self.u_min:g}, {self.u_max:g}]" if self.has_limits else ""
        return f"LinearDifferenceEquation: u[k] = {rhs}{sat}"


class PIDDifferenceEquation(DifferenceEquationController):
    """Hand-written discrete PID, positional form, separate P / I / D states.

        P[k] = Kp * e[k]
        I[k] = I[k-1] + (integral rule)                    method:
                  tustin   : Ki*Ts/2*(e[k] + e[k-1])
                  backward : Ki*Ts*e[k]
                  forward  : Ki*Ts*e[k-1]
        D[k] = ad*D[k-1] + bd*(x[k] - x[k-1])              x = e  or  x = -y
                  tustin   : ad = (2Tf-Ts)/(2Tf+Ts), bd = 2Kd/(2Tf+Ts)
                  backward : ad = Tf/(Tf+Ts),        bd = Kd/(Tf+Ts)
                  forward  : ad = (Tf-Ts)/Tf,        bd = Kd/Tf
        u[k] = sat(P + I + D)

    With method='tustin', derivative_on='error' and no saturation this is
    exactly c2d(Kp + Ki/s + Kd s/(Tf s+1), Ts, 'tustin').

    anti_windup: 'clamp' (conditional integration), 'backcalc' (gain Kb), 'none'.
    """

    METHODS = ("tustin", "backward", "forward")

    def __init__(self, Ts: float, Kp: float = 0.0, Ki: float = 0.0, Kd: float = 0.0,
                 Tf: float = 0.0, method: str = "tustin", derivative_on: str = "error",
                 anti_windup: str = "clamp", Kb: Optional[float] = None, **kw):
        super().__init__(Ts, **kw)
        if method not in self.METHODS:
            raise ValueError(f"method must be one of {self.METHODS}")
        if derivative_on not in ("error", "measurement"):
            raise ValueError("derivative_on must be 'error' or 'measurement'")
        if anti_windup not in ("clamp", "backcalc", "none"):
            raise ValueError("anti_windup must be 'clamp', 'backcalc' or 'none'")
        self.Kp, self.Ki, self.Kd, self.Tf = float(Kp), float(Ki), float(Kd), float(Tf)
        self.method, self.derivative_on, self.anti_windup = method, derivative_on, anti_windup
        # default back-calculation gain: 1/Ti  (Ti = Kp/Ki)
        self.Kb = float(Kb) if Kb is not None else (self.Ki / self.Kp if self.Kp else 1.0)

        T, Tf = self.Ts, self.Tf
        if self.Kd:
            if method in ("tustin", "forward") and Tf <= 0:
                raise ValueError(f"method={method!r} with Kd != 0 needs Tf > 0")
            if method == "tustin":
                self.ad, self.bd = (2 * Tf - T) / (2 * Tf + T), 2 * self.Kd / (2 * Tf + T)
            elif method == "backward":
                self.ad, self.bd = Tf / (Tf + T), self.Kd / (Tf + T)
            else:
                self.ad, self.bd = (Tf - T) / Tf, self.Kd / Tf
        else:
            self.ad, self.bd = 0.0, 0.0
        self.reset()

    def reset(self) -> None:
        self.I = 0.0
        self.D = 0.0
        self._e_prev = 0.0
        self._x_prev = 0.0

    def _integral_increment(self, e: float) -> float:
        if self.method == "tustin":
            return self.Ki * self.Ts * 0.5 * (e + self._e_prev)
        if self.method == "backward":
            return self.Ki * self.Ts * e
        return self.Ki * self.Ts * self._e_prev

    def update(self, r: float, y: float) -> float:
        e = r - y
        x = e if self.derivative_on == "error" else -y

        P = self.Kp * e
        self.D = self.ad * self.D + self.bd * (x - self._x_prev)
        I_new = self.I + self._integral_increment(e)

        u_unsat = P + I_new + self.D
        u = self.saturate(u_unsat)

        if self.anti_windup == "clamp" and u != u_unsat and np.sign(e) == np.sign(u_unsat - u):
            pass  # saturated and error would drive further into saturation: freeze I
        elif self.anti_windup == "backcalc":
            self.I = I_new + self.Kb * self.Ts * (u - u_unsat)
        else:
            self.I = I_new

        self._e_prev, self._x_prev = e, x
        return u

    def linear_model(self) -> LinearModel:
        T = self.Ts
        z = ct.tf([1, 0], [1], T)
        P = ct.tf([self.Kp], [1], T)
        if self.method == "tustin":
            I = self.Ki * T / 2 * (z + 1) / (z - 1)
        elif self.method == "backward":
            I = self.Ki * T * z / (z - 1)
        else:
            I = self.Ki * T / (z - 1)
        D = self.bd * (z - 1) / (z - self.ad)
        PI = P + I if self.Ki else P
        PID = PI + D if self.Kd else PI
        Cy = _clean(PID)
        Cr = Cy if self.derivative_on == "error" else _clean(PI)
        return Cr, Cy

    def describe(self) -> str:
        aw = f", anti-windup={self.anti_windup}" if self.has_limits else ""
        sat = f", u∈[{self.u_min:g}, {self.u_max:g}]" if self.has_limits else ""
        return (f"PIDDifferenceEquation(Kp={self.Kp:g}, Ki={self.Ki:g}, Kd={self.Kd:g}, "
                f"Tf={self.Tf:g}, method={self.method}, D on {self.derivative_on}{sat}{aw})\n"
                f"    I[k] = I[k-1] + {self._integral_text()}\n"
                f"    D[k] = {self.ad:.6g}·D[k-1] + {self.bd:.6g}·(x[k] - x[k-1]),  "
                f"x = {'e' if self.derivative_on == 'error' else '-y'}\n"
                f"    u[k] = {self.Kp:g}·e[k] + I[k] + D[k]")

    def _integral_text(self) -> str:
        k = self.Ki * self.Ts
        return {"tustin": f"{k / 2:.6g}·(e[k] + e[k-1])",
                "backward": f"{k:.6g}·e[k]",
                "forward": f"{k:.6g}·e[k-1]"}[self.method]


def _clean(sys: ct.TransferFunction) -> ct.TransferFunction:
    """Cancel exactly-common factors produced by TF arithmetic."""
    try:
        return ct.minreal(sys, tol=1e-9, verbose=False)
    except Exception:  # pragma: no cover
        return sys
