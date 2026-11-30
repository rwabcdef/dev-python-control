"""A 'study': one plant, its s-domain design, and its z-domain / difference-equation twin."""
from __future__ import annotations

import copy
import importlib.util
import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import control as ct
import numpy as np
import yaml

from .analysis import (LinearResponse, LoopAnalysis, analyse_discrete, analyse_loop,
                       discretise_plant, linear_response, open_loop_response, response_metrics)
from .diffeq import DifferenceEquationController, LinearDifferenceEquation, PIDDifferenceEquation
from .plant import is_strictly_proper, make_plant
from .scontrol import ContinuousPID, make_continuous_controller
from .signals import make_signal
from .simulate import SimResult, simulate_sampled

DEFAULTS = {
    "name": "study",
    "continuous": {"controller": {"type": "pid", "Kp": 1.0}},
    "discrete": {"Ts": 0.1, "plant_method": "zoh", "delay_samples": 0,
                 "controller": {"type": "pid", "method": "tustin"}},
    "simulation": {"t_end": 10.0, "oversample": 20, "noise_std": 0.0, "seed": 0,
                   "reference": {"type": "step", "amplitude": 1.0}, "disturbance": None},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, cfg)
    cfg["_config_dir"] = str(path.resolve().parent)
    cfg.setdefault("name", path.stem)
    cfg["_stem"] = path.stem
    return cfg


def load_custom_class(path: str, class_name: str, base_dir: str = "."):
    p = Path(path)
    if not p.is_absolute():
        p = Path(base_dir) / p
    spec = importlib.util.spec_from_file_location(f"dpcontrol_user_{p.stem}", p)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load controller module {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    cls = getattr(mod, class_name)
    if not issubclass(cls, DifferenceEquationController):
        raise TypeError(f"{class_name} must subclass dpcontrol.DifferenceEquationController")
    return cls


def make_discrete_controller(spec: dict, Ts: float, G: ct.TransferFunction,
                             Gz: ct.TransferFunction, C_s: ct.TransferFunction,
                             pid_s: Optional[ContinuousPID], base_dir: str = ".") -> DifferenceEquationController:
    kind = spec.get("type", "pid")
    limits = {"u_min": spec.get("u_min"), "u_max": spec.get("u_max")}

    if kind == "pid":
        gains = pid_s.gains() if (pid_s is not None and spec.get("from_continuous", True)) else {}
        gains.update({k: float(spec[k]) for k in ("Kp", "Ki", "Kd", "Tf") if k in spec})
        return PIDDifferenceEquation(Ts, **gains, method=spec.get("method", "tustin"),
                                     derivative_on=spec.get("derivative_on", "error"),
                                     anti_windup=spec.get("anti_windup", "clamp"),
                                     Kb=spec.get("Kb"), **limits)
    if kind == "c2d":
        Cz = ct.c2d(C_s, Ts, method=spec.get("method", "tustin"))
        return LinearDifferenceEquation.from_tf(Cz, **limits)
    if kind == "coefficients":
        return LinearDifferenceEquation(spec["b"], spec["a"], Ts, **limits)
    if kind == "custom":
        cls = load_custom_class(spec["path"], spec["class"], base_dir)
        return cls(Ts=Ts, plant_c=G, plant_z=Gz, **limits, **(spec.get("params") or {}))
    raise ValueError(f"unknown discrete controller type {kind!r} "
                     "(use pid / c2d / coefficients / custom)")


def metrics_window(scfg: dict, t_end: float) -> float:
    """End of the window used for step metrics: before the first disturbance or
    reference change, unless simulation.metrics_window is given explicitly."""
    if scfg.get("metrics_window"):
        return min(float(scfg["metrics_window"]), t_end)
    t_win = t_end
    d = scfg.get("disturbance") or {}
    if d.get("type", "none") != "none" and float(d.get("t0", 0.0)) > 0:
        t_win = min(t_win, float(d["t0"]))
    r = scfg.get("reference") or {}
    if r.get("type") == "square":
        t_win = min(t_win, float(r.get("t0", 0.0)) + float(r["period"]) / 2)
    return t_win


def resolve_open_loop_input(spec, G: ct.TransferFunction, ref_spec: Optional[dict]) -> Optional[dict]:
    """simulation.open_loop -> signal spec for the plant input u, or None.

    Accepts a signal spec ({type: step, amplitude: 2.0, t0: 0}) or `true` (= step, auto).
    amplitude: auto -> the input that brings the plant to the reference's final value in
    steady state, i.e. r / G(0) (step references only)."""
    if not spec:
        return None
    spec = {"type": "step", "amplitude": "auto"} if spec is True else dict(spec)
    spec.setdefault("type", "step")
    spec.pop("disturbance", None)
    if spec.get("amplitude", 1.0) == "auto":
        if spec["type"] != "step" or (ref_spec or {}).get("type", "step") != "step":
            raise ValueError("open_loop amplitude 'auto' needs a step open-loop input and a step reference")
        dc = float(np.real(ct.dcgain(G)))
        if not np.isfinite(dc) or dc == 0:
            raise ValueError(f"open_loop amplitude 'auto' needs a finite, non-zero plant DC gain (G(0) = {dc})")
        spec["amplitude"] = float((ref_spec or {}).get("amplitude", 1.0)) / dc
        spec.setdefault("t0", float((ref_spec or {}).get("t0", 0.0)))
    return spec


TIME_PLOT_KEYS = ("open_loop", "s", "z", "hybrid")


def time_plot_selection(scfg: dict) -> set:
    """simulation.time_plot: which responses go on time_response.png.
    open_loop = plant only, s = s-domain closed loop, z = z-domain closed loop,
    hybrid = difference-equation controller on the continuous plant. Default: all."""
    sel = scfg.get("time_plot")
    if sel is None:
        return set(TIME_PLOT_KEYS)
    sel = [sel] if isinstance(sel, str) else list(sel)
    bad = [k for k in sel if k not in TIME_PLOT_KEYS]
    if bad:
        raise ValueError(f"unknown simulation.time_plot entries {bad} (use {', '.join(TIME_PLOT_KEYS)})")
    return set(sel)


@dataclass
class StudyResult:
    cfg: dict
    G: ct.TransferFunction
    C_s: ct.TransferFunction
    Gz: ct.TransferFunction
    controller: DifferenceEquationController
    s: LoopAnalysis
    z: Optional[LoopAnalysis]
    s_resp: LinearResponse
    z_resp: Optional[LinearResponse]
    sim: SimResult
    metrics: dict
    sample_mismatch: Optional[float]   # max |y_sim[k] - y_z[k]| (linear, noise-free cases)
    ol_input: Optional[dict] = None    # resolved simulation.open_loop input spec
    ol_resp: Optional[LinearResponse] = None   # plant alone, no controller


def run_study(cfg: dict) -> StudyResult:
    base_dir = cfg.get("_config_dir", ".")
    G = make_plant(cfg["plant"])
    C_s, pid_s = make_continuous_controller(cfg["continuous"]["controller"])

    dcfg, scfg = cfg["discrete"], cfg["simulation"]
    Ts = float(dcfg["Ts"])
    delay = int(dcfg.get("delay_samples", 0))
    Gz = discretise_plant(G, Ts, dcfg.get("plant_method", "zoh"))
    controller = make_discrete_controller(dcfg["controller"], Ts, G, Gz, C_s, pid_s, base_dir)

    s_an = analyse_loop(G, C_s)
    z_an = analyse_discrete(G, controller, dcfg.get("plant_method", "zoh"), delay)

    t_end = float(scfg["t_end"])
    ref = make_signal(scfg.get("reference"))
    dist = make_signal(scfg.get("disturbance")) if scfg.get("disturbance") else None

    s_resp = linear_response(s_an, t_end, ref, dist)
    z_resp = linear_response(z_an, t_end, ref, dist) if z_an is not None else None
    sim = simulate_sampled(G, controller, t_end, ref, dist,
                           noise_std=float(scfg.get("noise_std", 0.0)),
                           oversample=int(scfg.get("oversample", 20)),
                           delay_samples=delay, seed=scfg.get("seed", 0))

    ol_input = resolve_open_loop_input(scfg.get("open_loop"), G, scfg.get("reference"))
    ol_resp = None
    if ol_input is not None:
        ol_cfg = scfg["open_loop"] if isinstance(scfg["open_loop"], dict) else {}
        ol_resp = open_loop_response(G, t_end, make_signal(ol_input),
                                     dist if ol_cfg.get("disturbance", True) else None)

    t_win = metrics_window(scfg, t_end)
    r_final = float(ref(np.array([t_win - 1e-9]))[0])

    def m(t, y, u, tu=None):
        tu = t if tu is None else tu
        return response_metrics(t[t <= t_win], y[t <= t_win], r_final, u[tu <= t_win])

    metrics = {}
    if ol_resp is not None:
        metrics["open loop (plant only)"] = m(ol_resp.t, ol_resp.y, ol_resp.u)
    metrics |= {"s-domain linear": m(s_resp.t, s_resp.y, s_resp.u),
               "difference eq. (hybrid)": m(sim.t, sim.y, sim.uk, sim.tk)}
    if z_resp is not None:
        metrics["z-domain linear"] = m(z_resp.t, z_resp.y, z_resp.u)

    mismatch = None
    if z_resp is not None and float(scfg.get("noise_std", 0.0)) == 0 and is_strictly_proper(G):
        n = min(len(z_resp.y), len(sim.yk))
        mismatch = float(np.max(np.abs(z_resp.y[:n] - sim.yk[:n])))

    return StudyResult(cfg, G, C_s, Gz, controller, s_an, z_an, s_resp, z_resp, sim, metrics, mismatch,
                       ol_input, ol_resp)


# ---------------------------------------------------------------------------- reporting
def _fmt_tf(sys) -> str:
    return "\n".join("    " + line for line in str(sys).splitlines()
                     if line.strip() and not line.startswith(("<", "Inputs", "Outputs")))


def _fmt_poles(p) -> str:
    return ", ".join(f"{complex(x).real:.4g}{complex(x).imag:+.4g}j" if abs(complex(x).imag) > 1e-9
                     else f"{complex(x).real:.4g}" for x in p)


def _fmt_margins(m: dict) -> str:
    if "error" in m:
        return f"    (margins unavailable: {m['error']})"
    return (f"    gain margin  {m['gain_margin_db']:.3g} dB (at {m['w_phase_crossover']:.4g} rad/s)\n"
            f"    phase margin {m['phase_margin_deg']:.3g} deg (at {m['w_gain_crossover']:.4g} rad/s)\n"
            f"    stability margin (min |1+L|) {m['stability_margin']:.3g}")


def format_summary(res: StudyResult) -> str:
    cfg, out = res.cfg, io.StringIO()
    w = lambda s="": print(s, file=out)
    Ts = res.controller.Ts
    w(f"=== {cfg['name']} ===")
    w("\n-- Plant G(s)")
    w(_fmt_tf(res.G))
    w(f"    poles: {_fmt_poles(res.G.poles())}")
    if res.ol_resp is not None:
        dc = float(np.real(ct.dcgain(res.G)))
        oi = res.ol_input
        w(f"    open-loop test (no controller): u = {oi['type']} {oi.get('amplitude', 1.0):.4g} "
          f"at t = {float(oi.get('t0', 0.0)):g} s;  DC gain G(0) = {dc:.4g};  "
          f"y(t_end) = {res.ol_resp.y[-1]:.4g}")

    w("\n-- s-domain controller C(s)")
    w(_fmt_tf(res.C_s))
    w(f"    closed-loop poles: {_fmt_poles(res.s.poles)}")
    w(f"    stable: {res.s.stable}")
    w(_fmt_margins(res.s.margins))
    if res.s.margins.get("w_gain_crossover") and np.isfinite(res.s.margins["w_gain_crossover"]):
        wc = res.s.margins["w_gain_crossover"]
        w(f"    sampling guide: Ts={Ts:g} s gives ωs/ωc = {2 * np.pi / Ts / wc:.1f} "
          f"(rule of thumb: ≳ 10-20 for emulation designs)")

    w(f"\n-- Discretised plant G(z), Ts = {Ts:g} s, method = {cfg['discrete'].get('plant_method', 'zoh')}")
    w(_fmt_tf(res.Gz))
    w(f"    poles: {_fmt_poles(res.Gz.poles())}   (|z| = {_fmt_poles(np.abs(res.Gz.poles()))})")
    if int(cfg['discrete'].get('delay_samples', 0)):
        w(f"    + computation delay of {cfg['discrete']['delay_samples']} sample(s)")

    w("\n-- Difference-equation controller")
    w("    " + res.controller.describe().replace("\n", "\n    "))
    if res.z is not None:
        if res.z.Cr is res.z.Cy:
            w("    linear model C(z):")
            w(_fmt_tf(res.z.Cy))
        else:
            w("    linear model (2-DOF)  U = Cr R - Cy Y")
            w("    Cr(z):"); w(_fmt_tf(res.z.Cr))
            w("    Cy(z):"); w(_fmt_tf(res.z.Cy))
        w(f"    closed-loop poles: {_fmt_poles(res.z.poles)}")
        w(f"    |poles|:           {_fmt_poles(np.abs(res.z.poles))}")
        w(f"    stable: {res.z.stable}")
        w(_fmt_margins(res.z.margins))
    else:
        w("    (no linear model -> z-domain linear analysis skipped)")

    t_win = metrics_window(cfg["simulation"], float(cfg["simulation"]["t_end"]))
    w(f"\n-- Response metrics over 0 … {t_win:g} s (2% settling, 10-90% rise)")
    keys = {"overshoot_pct": "overshoot %", "rise_time": "rise [s]", "settling_time": "settle [s]",
            "steady_state_error": "error @end", "IAE": "IAE", "u_peak": "max |u|"}
    w("    " + f"{'':26s}" + "".join(f"{h:>13s}" for h in keys.values()))
    for name, m in res.metrics.items():
        w("    " + f"{name:26s}" + "".join(f"{m.get(k, np.nan):13.4g}" for k in keys))
    if res.sample_mismatch is not None:
        note = ("(saturation / nonlinearity active)" if res.controller.has_limits
                else "(should be ~0: difference eq. reproduces the z-domain model)")
        w(f"\n    max |y_hybrid[k] - y_z[k]| at sample instants = {res.sample_mismatch:.3g}  {note}")
    return out.getvalue()


def save_figures(res: StudyResult, out_dir: str | Path, show: bool = False) -> list[Path]:
    import matplotlib
    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from . import plotting as P

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name, Ts = res.cfg["name"], res.controller.Ts
    figs = {}

    bode_items = [(res.G, "G(s) plant", "#7f7f7f"), (res.s.L, "L(s) = C(s)G(s)", P.S_COLOR)]
    if res.z is not None:
        bode_items.append((res.z.L, f"L(z) = C(z)G(z), Ts={Ts:g}", P.Z_COLOR))
    figs["bode_loop"] = P.plot_bode(bode_items, f"{name}: open-loop frequency response")

    cl_items = [(res.s.T, "T(s) closed loop", P.S_COLOR)]
    if res.z is not None:
        cl_items.append((res.z.T, "T(z) closed loop", P.Z_COLOR))
    figs["bode_closed_loop"] = P.plot_bode(cl_items, f"{name}: closed-loop r→y")

    figs["rlocus_s"] = P.plot_root_locus(res.s, f"{name}: s-plane root locus of C(s)G(s)")
    if res.z is not None:
        figs["rlocus_z"] = P.plot_root_locus(res.z, f"{name}: z-plane root locus of C(z)G(z)")
    figs["pzmap_s"] = P.plot_pzmap([(res.G, "G(s)", "#7f7f7f"), (res.s.T, "T(s)", P.S_COLOR)],
                                   f"{name}: s-plane poles/zeros")
    z_items = [(res.Gz, "G(z)", "#7f7f7f")]
    if res.z is not None:
        z_items.append((res.z.T, "T(z)", P.Z_COLOR))
    figs["pzmap_z"] = P.plot_pzmap(z_items, f"{name}: z-plane poles/zeros (Ts={Ts:g})")

    shown = time_plot_selection(res.cfg["simulation"])
    ol = res.ol_resp if "open_loop" in shown else None
    s_r = res.s_resp if "s" in shown else None
    z_r = res.z_resp if "z" in shown else None
    sim = res.sim if "hybrid" in shown else None
    parts = [label for obj, label in ((ol, "open loop (plant only)"), (s_r, "s-domain design"),
                                      (z_r, "z-domain model"), (sim, "difference-equation controller"))
             if obj is not None]
    title = f"{name}\n" + " vs ".join(parts) + (f" (Ts={Ts:g} s)" if (z_r is not None or sim is not None) else "")
    t_ref = res.sim.t
    figs["time_response"] = P.plot_comparison(
        title,
        t_ref, make_signal(res.cfg["simulation"].get("reference"))(t_ref),
        s_r, z_r, sim, (res.controller.u_min, res.controller.u_max) if sim is not None else (-np.inf, np.inf),
        ol_resp=ol)

    paths = []
    for key, fig in figs.items():
        p = out / f"{key}.png"
        fig.savefig(p, dpi=130)
        paths.append(p)
    (out / "summary.txt").write_text(format_summary(res), encoding="utf-8")
    paths.append(out / "summary.txt")
    _save_csv(res, out)
    paths.append(out / "simulation_samples.csv")

    if show:
        plt.show()
    plt.close("all")
    return paths


def _save_csv(res: StudyResult, out: Path) -> None:
    s = res.sim
    cols = [s.tk, s.rk, s.yk, s.uk, s.ek]
    header = "t,r,y_meas,u,e"
    if res.z_resp is not None:
        n = len(s.tk)
        cols += [res.z_resp.y[:n], res.z_resp.u[:n]]
        header += ",y_zlinear,u_zlinear"
    np.savetxt(out / "simulation_samples.csv", np.column_stack(cols), delimiter=",",
               header=header, comments="")
