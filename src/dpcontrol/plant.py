"""Plant construction (continuous-time, s-domain)."""
from __future__ import annotations

import control as ct
import numpy as np


def make_plant(spec: dict) -> ct.TransferFunction:
    """Build a SISO continuous-time plant G(s) from a spec dict.

    Supported forms (exactly one):
        {"tf":  {"num": [...], "den": [...]}}
        {"zpk": {"zeros": [...], "poles": [...], "gain": k}}
        {"ss":  {"A": [[...]], "B": [[...]], "C": [[...]], "D": [[...]]}}

    Optional:
        {"delay": {"time": T, "pade_order": n}}   -> G(s) * pade(T, n)
    """
    forms = [k for k in ("tf", "zpk", "ss") if k in spec]
    if len(forms) != 1:
        raise ValueError(f"plant needs exactly one of tf/zpk/ss, got {forms or 'none'}")
    form = forms[0]
    p = spec[form]

    if form == "tf":
        G = ct.tf(np.atleast_1d(np.asarray(p["num"], float)),
                  np.atleast_1d(np.asarray(p["den"], float)))
    elif form == "zpk":
        G = ct.zpk(np.asarray(p.get("zeros", []), complex),
                   np.asarray(p["poles"], complex), float(p.get("gain", 1.0)))
        G = ct.tf(np.real_if_close(G.num[0][0]).real, np.real_if_close(G.den[0][0]).real)
    else:
        A = np.atleast_2d(np.asarray(p["A"], float))
        B = np.atleast_2d(np.asarray(p["B"], float))
        C = np.atleast_2d(np.asarray(p["C"], float))
        D = np.atleast_2d(np.asarray(p.get("D", [[0.0]]), float))
        G = ct.ss2tf(ct.ss(A, B, C, D))

    if G.ninputs != 1 or G.noutputs != 1:
        raise ValueError("only SISO plants are supported")

    delay = spec.get("delay")
    if delay and float(delay.get("time", 0)) > 0:
        num, den = ct.pade(float(delay["time"]), int(delay.get("pade_order", 3)))
        G = G * ct.tf(num, den)

    return G


def is_strictly_proper(sys: ct.TransferFunction) -> bool:
    num = np.trim_zeros(np.atleast_1d(sys.num[0][0]), "f")
    den = np.trim_zeros(np.atleast_1d(sys.den[0][0]), "f")
    return len(num) < len(den)
