"""Sampled-data (hybrid) simulation: difference-equation controller + continuous plant.

At each sample instant t_k = k*Ts:
    y_meas[k] = y(t_k) + noise
    u[k]      = controller.update(r(t_k), y_meas[k])
and u is held (ZOH, optionally delayed by `delay_samples`) while the
*continuous* plant evolves.  The plant is propagated with the exact
matrix-exponential solution on a fine grid of Ts/oversample, so the
inter-sample behaviour (ripple, hidden oscillation) is visible.
"""
from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass

import control as ct
import numpy as np
from scipy.linalg import expm

from .diffeq import DifferenceEquationController
from .signals import Signal


@dataclass
class SimResult:
    t: np.ndarray          # fine time grid
    y: np.ndarray          # continuous plant output on the fine grid
    u_plant: np.ndarray    # actual plant input (held u + disturbance) on the fine grid
    tk: np.ndarray         # sample instants
    rk: np.ndarray         # reference samples
    yk: np.ndarray         # measured output samples (incl. noise)
    uk: np.ndarray         # controller output samples (before delay)
    ek: np.ndarray         # r - y_meas


def _zoh_matrices(A, B, h):
    n, m = A.shape[0], B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    E = expm(M * h)
    return E[:n, :n], E[:n, n:]


def simulate_sampled(plant: ct.TransferFunction, controller: DifferenceEquationController,
                     t_end: float, reference: Signal, disturbance: Signal | None = None,
                     noise_std: float = 0.0, oversample: int = 20, delay_samples: int = 0,
                     seed: int | None = 0) -> SimResult:
    Ts = controller.Ts
    sys = ct.tf2ss(plant)
    A, B, C, D = (np.asarray(m, float) for m in (sys.A, sys.B, sys.C, sys.D))
    C, D = C[0], float(D[0, 0])
    if D != 0:
        warnings.warn("plant has direct feedthrough (D != 0); y(t_k) is sampled before u[k] "
                      "is applied, so samples will differ slightly from the z-domain model")
    oversample = max(int(oversample), 1)
    h = Ts / oversample
    Ad, Bd = _zoh_matrices(A, B, h)
    disturbance = disturbance or (lambda t: np.zeros_like(np.asarray(t, float)))
    rng = np.random.default_rng(seed)

    N = int(round(t_end / Ts))
    nf = N * oversample + 1
    t = np.arange(nf) * h
    y = np.zeros(nf)
    u_plant = np.zeros(nf)
    tk = np.arange(N + 1) * Ts
    rk = np.asarray(reference(tk), float)
    yk, uk = np.zeros(N + 1), np.zeros(N + 1)
    d_fine = np.asarray(disturbance(t), float)

    x = np.zeros(A.shape[0])
    pipeline = deque([0.0] * delay_samples)
    u_hold = 0.0  # input currently applied to the plant (ZOH output)
    controller.reset()

    for k in range(N + 1):
        i0 = k * oversample
        y_true = float(C @ x + D * (u_hold + d_fine[i0]))
        yk[k] = y_true + (rng.normal(0.0, noise_std) if noise_std > 0 else 0.0)
        uk[k] = controller.update(float(rk[k]), float(yk[k]))
        pipeline.append(uk[k])
        u_hold = pipeline.popleft()
        if k == N:
            y[i0] = y_true
            u_plant[i0] = u_hold + d_fine[i0]
            break
        for j in range(oversample):
            i = i0 + j
            u_in = u_hold + d_fine[i]
            u_plant[i] = u_in
            y[i] = float(C @ x + D * u_in)
            x = Ad @ x + Bd[:, 0] * u_in

    return SimResult(t=t, y=y, u_plant=u_plant, tk=tk, rk=rk, yk=yk, uk=uk, ek=rk - yk)
