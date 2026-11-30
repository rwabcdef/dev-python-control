"""Linear analysis in the s-domain and z-domain."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import control as ct
import numpy as np

from .diffeq import DifferenceEquationController
from .signals import Signal

_trapz = getattr(np, "trapezoid", None) or np.trapz


@dataclass
class LoopAnalysis:
    """Closed-loop analysis of  u = Cr r - Cy y,  y = G (u + d)."""

    domain: str                       # "s" or "z"
    G: ct.TransferFunction            # plant (incl. computation delay in z)
    Cr: ct.TransferFunction
    Cy: ct.TransferFunction
    L: ct.TransferFunction            # loop gain Cy*G
    T: ct.TransferFunction            # r -> y
    Tu: ct.TransferFunction           # r -> u
    Td: ct.TransferFunction           # input disturbance d -> y
    Tdu: ct.TransferFunction          # input disturbance d -> controller output u
    poles: np.ndarray                 # closed-loop poles (roots of 1 + L)
    stable: bool
    margins: dict = field(default_factory=dict)
    step_info: dict = field(default_factory=dict)

    @property
    def Ts(self) -> Optional[float]:
        return None if self.domain == "s" else float(self.G.dt)


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _np(sys):
    return (np.atleast_1d(np.asarray(sys.num[0][0], float)),
            np.atleast_1d(np.asarray(sys.den[0][0], float)))


def _divides(a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    """Return b/a if polynomial a divides b (numerically), else None."""
    q, r = np.polydiv(b, a)
    return q if np.allclose(r, 0, atol=1e-9 * max(1.0, np.max(np.abs(b)))) else None


def analyse_loop(G: ct.TransferFunction, Cr: ct.TransferFunction,
                 Cy: Optional[ct.TransferFunction] = None,
                 actuator: Optional[ct.TransferFunction] = None) -> LoopAnalysis:
    """Loop  u = Cr r - Cy y,  y = G (A u + d),  with A an optional actuator path
    (e.g. a z^-n computation delay). The input disturbance d bypasses A.

    Closed loops are formed with polynomial arithmetic over a common controller
    denominator, so shared controller modes (e.g. the integrator of a 2-DOF PID)
    are not duplicated as near-cancelling pole/zero pairs."""
    Cy = Cr if Cy is None else Cy
    domain = "z" if G.isdtime(strict=True) else "s"
    dt = G.dt
    GA = G if actuator is None else G * actuator

    Nr, Dr = _np(Cr)
    Ny, Dy = _np(Cy)
    Ng, Dg = _np(G)
    Na, Da = _np(actuator) if actuator is not None else (np.ones(1), np.ones(1))

    if (q := _divides(Dr, Dy)) is not None:          # Dr | Dy  -> Dc = Dy
        Dc, Nr = Dy, np.polymul(Nr, q)
    elif (q := _divides(Dy, Dr)) is not None:        # Dy | Dr  -> Dc = Dr
        Dc, Ny = Dr, np.polymul(Ny, q)
    else:
        Dc, Nr, Ny = np.polymul(Dr, Dy), np.polymul(Nr, Dy), np.polymul(Ny, Dr)

    mul = lambda *ps: np.polymul(ps[0], mul(*ps[1:])) if len(ps) > 1 else ps[0]
    char = np.polyadd(mul(Dc, Dg, Da), mul(Ny, Ng, Na))          # 1 + L = 0
    tf = lambda n: ct.tf(n, char, dt) if dt else ct.tf(n, char)

    L = ct.tf(mul(Ny, Ng, Na), mul(Dc, Dg, Da), *( [dt] if dt else []))
    T = tf(mul(Nr, Ng, Na))       # r -> y
    Tu = tf(mul(Nr, Dg, Da))      # r -> u
    Td = tf(mul(Ng, Dc, Da))      # d -> y
    Tdu = tf(-mul(Ny, Ng, Da))    # d -> u  (controller output)

    poles = np.roots(char)
    stable = bool(np.all(np.abs(poles) < 1 - 1e-12)) if domain == "z" \
        else bool(np.all(poles.real < -1e-12))

    margins = {}
    try:
        gm, pm, sm, wpc, wgc, wms = _quiet(ct.stability_margins, L)
        margins = {"gain_margin": gm, "gain_margin_db": 20 * np.log10(gm) if gm and np.isfinite(gm) and gm > 0 else np.inf,
                   "phase_margin_deg": pm, "stability_margin": sm,
                   "w_phase_crossover": wpc, "w_gain_crossover": wgc}
    except Exception as exc:  # pragma: no cover
        margins = {"error": str(exc)}

    info = {}
    if stable:
        try:
            info = dict(_quiet(ct.step_info, T))
        except Exception as exc:  # pragma: no cover
            info = {"error": str(exc)}

    return LoopAnalysis(domain, GA, Cr, Cy, L, T, Tu, Td, Tdu, poles, stable, margins, info)


def discretise_plant(G: ct.TransferFunction, Ts: float, method: str = "zoh") -> ct.TransferFunction:
    return ct.c2d(G, Ts, method=method)


def delay_tf(n: int, Ts: float) -> Optional[ct.TransferFunction]:
    return ct.tf([1], [1] + [0] * n, Ts) if n else None


def analyse_discrete(G: ct.TransferFunction, controller: DifferenceEquationController,
                     plant_method: str = "zoh", delay_samples: int = 0) -> Optional[LoopAnalysis]:
    model = controller.linear_model()
    if model is None:
        return None
    Cr, Cy = model
    Gz = discretise_plant(G, controller.Ts, plant_method)
    return analyse_loop(Gz, Cr, None if Cr is Cy else Cy,
                        actuator=delay_tf(delay_samples, controller.Ts))


@dataclass
class LinearResponse:
    t: np.ndarray
    y: np.ndarray
    u: np.ndarray


def linear_response(an: LoopAnalysis, t_end: float, reference: Signal,
                    disturbance: Optional[Signal] = None, n_points: int = 2000) -> LinearResponse:
    """Superposition y = T r + Td d,  u = Tu r + Tdu d  on the analysis' own time grid."""
    if an.domain == "z":
        t = np.arange(int(round(t_end / an.Ts)) + 1) * an.Ts
    else:
        t = np.linspace(0.0, t_end, n_points)
    r = np.asarray(reference(t), float)
    y = np.squeeze(_quiet(ct.forced_response, an.T, t, r).outputs)
    u = np.squeeze(_quiet(ct.forced_response, an.Tu, t, r).outputs)
    if disturbance is not None:
        d = np.asarray(disturbance(t), float)
        if np.any(d):
            y = y + np.squeeze(_quiet(ct.forced_response, an.Td, t, d).outputs)
            u = u + np.squeeze(_quiet(ct.forced_response, an.Tdu, t, d).outputs)
    return LinearResponse(t, np.asarray(y, float), np.asarray(u, float))


def open_loop_response(G: ct.TransferFunction, t_end: float, u_input: Signal,
                       disturbance: Optional[Signal] = None, n_points: int = 2000) -> LinearResponse:
    """Plant alone, no controller:  y = G (u + d).  u is the applied input only (d is
    reported separately, as for the closed-loop responses)."""
    t = np.linspace(0.0, t_end, n_points)
    u = np.asarray(u_input(t), float)
    d = np.asarray(disturbance(t), float) if disturbance is not None else np.zeros_like(t)
    y = np.squeeze(_quiet(ct.forced_response, G, t, u + d).outputs)
    return LinearResponse(t, np.asarray(y, float), u)


def response_metrics(t: np.ndarray, y: np.ndarray, r_final: float, u: Optional[np.ndarray] = None,
                     settle_tol: float = 0.02) -> dict:
    """Step-style metrics from a time series (works for any simulated response)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    out = {"final_value": float(y[-1]),
           "steady_state_error": float(r_final - y[-1]),
           "IAE": float(_trapz(np.abs(r_final - y), t)),
           "ISE": float(_trapz((r_final - y) ** 2, t))}
    if r_final != 0:
        yn = y / r_final
        out["overshoot_pct"] = float(max(0.0, (yn.max() - 1.0) * 100))
        try:
            t10 = t[np.argmax(yn >= 0.1)] if np.any(yn >= 0.1) else np.nan
            t90 = t[np.argmax(yn >= 0.9)] if np.any(yn >= 0.9) else np.nan
            out["rise_time"] = float(t90 - t10)
        except Exception:
            out["rise_time"] = np.nan
        outside = np.nonzero(np.abs(yn - 1.0) > settle_tol)[0]
        out["settling_time"] = float(t[outside[-1] + 1]) if outside.size and outside[-1] + 1 < len(t) \
            else (np.nan if outside.size else float(t[0]))
    if u is not None:
        out["u_peak"] = float(np.max(np.abs(u)))
    return out
