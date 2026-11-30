"""Matplotlib figures for s-domain, z-domain and sampled-data results."""
from __future__ import annotations

import warnings
from typing import Iterable, Optional, Sequence, Tuple

import control as ct
import matplotlib.pyplot as plt
import numpy as np

from .analysis import LinearResponse, LoopAnalysis
from .simulate import SimResult

S_COLOR, Z_COLOR, H_COLOR, R_COLOR = "#1f77b4", "#d62728", "#2ca02c", "#555555"
OL_COLOR = "#ff7f0e"


def _freq_range(systems: Sequence[ct.TransferFunction]) -> np.ndarray:
    feats = []
    for sys in systems:
        for p in list(sys.poles()) + list(sys.zeros()):
            if sys.isdtime(strict=True):
                if abs(p) > 1e-12:
                    w = abs(np.log(complex(p))) / sys.dt
                    if w > 0:
                        feats.append(w)
            elif abs(p) > 1e-12:
                feats.append(abs(p))
    feats = [w for w in feats if w > 1e-6]   # integrators (s=0, z=1) carry no scale
    if not feats:
        feats = [1.0]
    lo = 10 ** np.floor(np.log10(min(feats)) - 1.5)
    hi = 10 ** np.ceil(np.log10(max(feats)) + 1.5)
    return np.logspace(np.log10(lo), np.log10(hi), 2000)


def plot_bode(items: Iterable[Tuple[ct.TransferFunction, str, str]], title: str = "Bode"):
    items = list(items)
    omega = _freq_range([s for s, *_ in items])
    fig, (axm, axp) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    for sys, label, color in items:
        w = omega
        if sys.isdtime(strict=True):
            w = omega[omega < np.pi / sys.dt]
            axm.axvline(np.pi / sys.dt, color=color, ls=":", lw=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resp = ct.frequency_response(sys, w)
        mag = np.squeeze(resp.magnitude)
        ph = np.unwrap(np.squeeze(resp.phase)) * 180 / np.pi
        axm.semilogx(w, 20 * np.log10(np.maximum(mag, 1e-300)), color=color, label=label)
        axp.semilogx(w, ph, color=color, label=label)
    axm.set_ylabel("Magnitude [dB]")
    axp.set_ylabel("Phase [deg]")
    axp.set_xlabel("ω [rad/s]  (dotted: Nyquist π/Ts)")
    axm.axhline(0, color="k", lw=0.5)
    axp.axhline(-180, color="k", lw=0.5)
    for a in (axm, axp):
        a.grid(True, which="both", alpha=0.3)
    axm.legend(fontsize=8)
    axm.set_title(title)
    fig.tight_layout()
    return fig


def plot_pzmap(systems: Iterable[Tuple[ct.TransferFunction, str, str]], title: str):
    fig, ax = plt.subplots(figsize=(6, 6))
    discrete = False
    for sys, label, color in systems:
        p, z = sys.poles(), sys.zeros()
        discrete |= sys.isdtime(strict=True)
        ax.plot(p.real, p.imag, "x", color=color, ms=9, mew=2, label=f"{label} poles")
        if len(z):
            ax.plot(z.real, z.imag, "o", mfc="none", color=color, ms=8, mew=1.5, label=f"{label} zeros")
    if discrete:
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(th), np.sin(th), "k--", lw=0.8)
        ax.set_aspect("equal")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Re")
    ax.set_ylabel("Im")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def root_locus_points(L: ct.TransferFunction, gains: Optional[np.ndarray] = None):
    """Roots of den(s) + k*num(s) for each k (k=1 is the nominal design)."""
    gains = np.logspace(-3, 3, 600) if gains is None else gains
    num = np.atleast_1d(np.asarray(L.num[0][0], float))
    den = np.atleast_1d(np.asarray(L.den[0][0], float))
    n = max(len(num), len(den))
    num = np.concatenate([np.zeros(n - len(num)), num])
    den = np.concatenate([np.zeros(n - len(den)), den])
    return gains, [np.roots(den + k * num) for k in gains]


def plot_root_locus(an: LoopAnalysis, title: str):
    gains, roots = root_locus_points(an.L)
    fig, ax = plt.subplots(figsize=(6, 6))
    pts = np.concatenate(roots)
    ax.plot(pts.real, pts.imag, ".", ms=1.5, color="#999999", label="locus, k·L, k∈[1e-3,1e3]")
    ol_p, ol_z = an.L.poles(), an.L.zeros()
    ax.plot(ol_p.real, ol_p.imag, "kx", ms=9, mew=2, label="open-loop poles")
    if len(ol_z):
        ax.plot(ol_z.real, ol_z.imag, "ko", mfc="none", ms=8, label="open-loop zeros")
    ax.plot(an.poles.real, an.poles.imag, "s", color=Z_COLOR if an.domain == "z" else S_COLOR,
            ms=7, label="closed-loop poles (k=1)")
    if an.domain == "z":
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(th), np.sin(th), "k--", lw=0.8)
        lim = max(1.5, np.max(np.abs(np.concatenate([ol_p, an.poles]))) * 1.2)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
    else:
        key = np.concatenate([ol_p, ol_z, an.poles]) if len(ol_z) else np.concatenate([ol_p, an.poles])
        span = max(np.max(np.abs(key)) * 1.5, 1.0)
        ax.set_xlim(-span, max(span * 0.3, 1.0))
        ax.set_ylim(-span, span)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Re")
    ax.set_ylabel("Im")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def plot_comparison(title: str, ref_t: np.ndarray, ref_r: np.ndarray,
                    s_resp: Optional[LinearResponse], z_resp: Optional[LinearResponse],
                    sim: Optional[SimResult], u_limits: Tuple[float, float] = (-np.inf, np.inf),
                    ol_resp: Optional[LinearResponse] = None):
    fig, (ay, au) = plt.subplots(2, 1, sharex=True, figsize=(10, 7),
                                 gridspec_kw={"height_ratios": [3, 2]})
    ay.plot(ref_t, ref_r, "--", color=R_COLOR, lw=1, label="reference r")
    if ol_resp is not None:
        ay.plot(ol_resp.t, ol_resp.y, color=OL_COLOR, lw=1.8, label="open loop (plant only)  y(t)")
        au.plot(ol_resp.t, ol_resp.u, color=OL_COLOR, lw=1.4, label="open loop  u(t)")
    if s_resp is not None:
        ay.plot(s_resp.t, s_resp.y, color=S_COLOR, lw=1.6, label="s-domain linear  y(t)")
        au.plot(s_resp.t, s_resp.u, color=S_COLOR, lw=1.2, label="s-domain  u(t)")
    if sim is not None:
        ay.plot(sim.t, sim.y, color=H_COLOR, lw=1.2, label="difference eq. + continuous plant  y(t)")
        ay.plot(sim.tk, sim.yk, ".", color=H_COLOR, ms=4, label="  measured samples y[k]")
        au.step(sim.tk, sim.uk, where="post", color=H_COLOR, lw=1.2, label="difference eq.  u[k] (ZOH)")
    if z_resp is not None:
        ay.plot(z_resp.t, z_resp.y, "o", mfc="none", color=Z_COLOR, ms=5,
                label="z-domain linear  y[k]")
        au.plot(z_resp.t, z_resp.u, "o", mfc="none", color=Z_COLOR, ms=4, label="z-domain  u[k]")
    for lim in u_limits:
        if np.isfinite(lim):
            au.axhline(lim, color="k", ls=":", lw=1)
    # keep the sampled u readable if the unsaturated s-domain u is huge (derivative kick etc.)
    if s_resp is not None and (sim is not None or z_resp is not None):
        u_d = np.concatenate([x for x in (sim.uk if sim is not None else None,
                                          z_resp.u if z_resp is not None else None) if x is not None])
        span = np.max(np.abs(u_d)) if u_d.size else 0
        if span > 0 and np.max(np.abs(s_resp.u)) > 3 * span:
            au.set_ylim(np.min(u_d) - 0.3 * span, np.max(u_d) + 0.3 * span)
            au.text(0.99, 0.02, f"s-domain u clipped in view (peak {np.max(np.abs(s_resp.u)):.3g})",
                    transform=au.transAxes, ha="right", va="bottom", fontsize=7, color=S_COLOR)
    ay.set_ylabel("output y")
    au.set_ylabel("control u")
    au.set_xlabel("time [s]")
    ay.set_title(title)
    for a in (ay, au):
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig
