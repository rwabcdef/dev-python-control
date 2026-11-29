"""Example bespoke difference-equation controllers.

A custom controller subclasses DifferenceEquationController and implements
update(r, y) -> u. It is constructed by dpcontrol as

    cls(Ts=..., plant_c=G(s), plant_z=G(z), u_min=..., u_max=..., **params)

so it can design itself from the plant model if it wants to.
Optionally implement linear_model() -> (Cr(z), Cy(z)) to enable z-domain
linear analysis (poles, margins, Bode, linear step response).
"""
import control as ct
import numpy as np

from dpcontrol import DifferenceEquationController


class DahlinController(DifferenceEquationController):
    """Dahlin controller for a first-order plant G(z) = g/(z - p).

    Desired closed loop  T(z) = (1-q) z^-1 / (1 - q z^-1),  q = exp(-Ts/lam)
    =>  C(z) = T / (G (1 - T)) = (1-q)/g * (1 - p z^-1)/(1 - z^-1)
    =>  u[k] = u[k-1] + (1-q)/g * (e[k] - p e[k-1])
    """

    def __init__(self, Ts, plant_z, lam=1.0, **kw):
        super().__init__(Ts, **kw)
        num = np.trim_zeros(np.asarray(plant_z.num[0][0], float), "f")
        den = np.asarray(plant_z.den[0][0], float)
        if len(den) != 2 or len(num) != 1:
            raise ValueError("DahlinController (this simple version) needs a first-order plant")
        self.p = -den[1] / den[0]
        self.g = num[0] / den[0]
        self.q = np.exp(-Ts / lam)
        self.k = (1 - self.q) / self.g
        self.reset()

    def reset(self):
        self.u_prev = 0.0
        self.e_prev = 0.0

    def update(self, r, y):
        e = r - y
        u = self.saturate(self.u_prev + self.k * (e - self.p * self.e_prev))
        self.u_prev, self.e_prev = u, e
        return u

    def linear_model(self):
        C = ct.tf([self.k, -self.k * self.p], [1, -1], self.Ts)
        return C, C

    def describe(self):
        return (f"DahlinController(q={self.q:.4g}, plant g={self.g:.4g}, p={self.p:.4g})\n"
                f"    u[k] = u[k-1] + {self.k:.6g}·(e[k] - {self.p:.6g}·e[k-1])")


class SlewRateLimitedPI(DifferenceEquationController):
    """PI (backward-Euler) with a slew-rate limit on u: |u[k]-u[k-1]| <= max_rate*Ts.

    Velocity form, so limiting the increment also gives anti-windup for free:
        du[k] = Kp (e[k] - e[k-1]) + Ki Ts e[k]
        u[k]  = sat(u[k-1] + clip(du[k], ±max_rate·Ts))
    linear_model() returns the unlimited PI so the z-domain analysis still runs.
    """

    def __init__(self, Ts, Kp=1.0, Ki=0.0, max_rate=np.inf, **kw):
        kw.pop("plant_c", None)
        kw.pop("plant_z", None)
        super().__init__(Ts, **kw)
        self.Kp, self.Ki, self.max_du = float(Kp), float(Ki), float(max_rate) * Ts
        self.reset()

    def reset(self):
        self.u_prev = 0.0
        self.e_prev = 0.0

    def update(self, r, y):
        e = r - y
        du = self.Kp * (e - self.e_prev) + self.Ki * self.Ts * e
        du = float(np.clip(du, -self.max_du, self.max_du))
        u = self.saturate(self.u_prev + du)
        self.u_prev, self.e_prev = u, e
        return u

    def linear_model(self):
        b0 = self.Kp + self.Ki * self.Ts
        C = ct.tf([b0, -self.Kp], [1, -1], self.Ts)
        return C, C
