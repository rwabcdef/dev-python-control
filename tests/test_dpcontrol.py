from pathlib import Path

import control as ct
import numpy as np
import pytest
import yaml

from dpcontrol import (ContinuousPID, LinearDifferenceEquation, PIDDifferenceEquation,
                       analyse_discrete, linear_response, load_config, make_plant, make_signal,
                       run_study, simulate_sampled)
from dpcontrol.cli import TEMPLATE

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
G = ct.tf([0.01], [0.005, 0.06, 0.1001])
STEP = make_signal({"type": "step", "amplitude": 1.0})


def _freq_match(A, B, Ts):
    w = np.logspace(-2, np.log10(0.99 * np.pi / Ts), 200)
    a = np.squeeze(ct.frequency_response(A, w).complex)
    b = np.squeeze(ct.frequency_response(B, w).complex)
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)


def test_pid_tustin_equals_c2d():
    Ts = 0.01
    pid = ContinuousPID(100, 200, 10, 0.01)
    ctrl = PIDDifferenceEquation(Ts, **pid.gains(), method="tustin")
    Cr, Cy = ctrl.linear_model()
    assert Cr is Cy
    _freq_match(Cy, ct.c2d(pid.tf(), Ts, method="tustin"), Ts)


@pytest.mark.parametrize("method", ["tustin", "backward", "forward"])
def test_pid_update_matches_its_linear_model(method):
    Ts = 0.01
    ctrl = PIDDifferenceEquation(Ts, Kp=2, Ki=5, Kd=0.3, Tf=0.05, method=method)
    e = np.random.default_rng(0).normal(size=200)
    u = np.array([ctrl.update(ek, 0.0) for ek in e])
    t = np.arange(len(e)) * Ts
    u_ref = np.squeeze(ct.forced_response(ctrl.linear_model()[1], t, e).outputs)
    np.testing.assert_allclose(u, u_ref, atol=1e-9)


def test_linear_difference_equation_round_trip():
    Ts = 0.1
    Cz = ct.tf([3.0, -2.5, 0.4], [1.0, -1.2, 0.2], Ts)
    de = LinearDifferenceEquation.from_tf(Cz)
    _freq_match(de.transfer_function(), Cz, Ts)
    e = np.sin(np.arange(100) * 0.3)
    u = np.array([de.update(ek, 0.0) for ek in e])
    u_ref = np.squeeze(ct.forced_response(Cz, np.arange(100) * Ts, e).outputs)
    np.testing.assert_allclose(u, u_ref, atol=1e-9)


def test_noncausal_controller_rejected():
    with pytest.raises(ValueError):
        LinearDifferenceEquation.from_tf(ct.tf([1, 0, 0], [1, 0.5], 0.1))


@pytest.mark.parametrize("derivative_on,delay", [("error", 0), ("measurement", 0), ("error", 2)])
def test_hybrid_sim_matches_z_domain_at_samples(derivative_on, delay):
    Ts = 0.01
    ctrl = PIDDifferenceEquation(Ts, Kp=100, Ki=200, Kd=10, Tf=0.01, derivative_on=derivative_on)
    an = analyse_discrete(G, ctrl, "zoh", delay)
    dist = make_signal({"type": "step", "amplitude": -2.0, "t0": 1.0})
    zr = linear_response(an, 2.0, STEP, dist)
    sim = simulate_sampled(G, ctrl, 2.0, STEP, dist, oversample=7, delay_samples=delay)
    np.testing.assert_allclose(sim.yk, zr.y, atol=1e-8)
    np.testing.assert_allclose(sim.uk, zr.u, atol=1e-6)


def test_saturation_and_anti_windup():
    Ts = 0.01
    kw = dict(Kp=100, Ki=400, Kd=0, u_min=-20, u_max=20)
    res = {}
    for aw in ("none", "clamp", "backcalc"):
        ctrl = PIDDifferenceEquation(Ts, anti_windup=aw, **kw)
        sim = simulate_sampled(G, ctrl, 4.0, STEP)
        assert sim.uk.max() <= 20 + 1e-12 and sim.uk.min() >= -20 - 1e-12
        res[aw] = sim.y.max()
    assert res["clamp"] < res["none"]
    assert res["backcalc"] < res["none"]


def test_plant_forms_agree():
    a = make_plant({"tf": {"num": [2], "den": [1, 3, 2]}})
    b = make_plant({"zpk": {"zeros": [], "poles": [-1, -2], "gain": 2}})
    c = make_plant({"ss": {"A": [[0, 1], [-2, -3]], "B": [[0], [1]], "C": [[2, 0]]}})
    for other in (b, c):
        _freq_match(ct.c2d(a, 0.1), ct.c2d(other, 0.1), 0.1)


@pytest.mark.parametrize("cfg_file", sorted(EXAMPLES.glob("*.yaml")), ids=lambda p: p.stem)
def test_examples_run(cfg_file):
    res = run_study(load_config(cfg_file))
    assert res.s.stable
    if res.z is not None:
        assert res.z.stable
    if not res.controller.has_limits and res.sample_mismatch is not None:
        assert res.sample_mismatch < 1e-8


def test_template_is_valid(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text(TEMPLATE, encoding="utf-8")
    yaml.safe_load(TEMPLATE)
    res = run_study(load_config(p))
    assert res.z is not None and res.z.stable


def test_open_loop_response():
    cfg = load_config(Path(__file__).parent.parent / "examples" / "rw" / "dc_motor_single_pole.yaml")
    cfg["simulation"]["disturbance"] = None
    res = run_study(cfg)
    assert res.ol_input["amplitude"] == pytest.approx(2.0)          # auto: 100 / G(0) = 100 / 50
    t, y = res.ol_resp.t, res.ol_resp.y
    np.testing.assert_allclose(y, 100.0 * (1 - np.exp(-t / 2.0)), atol=1e-6)   # tm = 2 s
    assert "open loop (plant only)" in res.metrics
