"""Using dpcontrol as a library instead of via YAML.

    python examples/api_demo.py

Designs a PI controller for G(s) = 1/(s+1)^3 in the s-domain, then writes a
bespoke difference equation for it, and compares several sample periods.
"""
import control as ct
import matplotlib.pyplot as plt
import numpy as np

import dpcontrol as dp

# ---- s-domain design --------------------------------------------------------
G = dp.make_plant({"zpk": {"poles": [-1, -1, -1], "gain": 1}})
pid = dp.ContinuousPID(Kp=1.0, Ki=0.5)
s = dp.analyse_loop(G, pid.tf())
print(f"s-domain: PM = {s.margins['phase_margin_deg']:.1f} deg, "
      f"overshoot = {s.step_info['Overshoot']:.1f} %")

ref = dp.make_signal({"type": "step"})
dist = dp.make_signal({"type": "step", "amplitude": -0.5, "t0": 20})
s_resp = dp.linear_response(s, 40, ref, dist)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(s_resp.t, s_resp.y, "k", lw=2, label="s-domain PI")

# ---- the same plant, discrete, with a hand-written difference equation --------
for Ts in (0.2, 1.0, 2.0):
    # PI in velocity form:  u[k] = u[k-1] + Kp (e[k] - e[k-1]) + Ki Ts e[k]
    b = [pid.Kp + pid.Ki * Ts, -pid.Kp]
    a = [1.0, -1.0]
    ctrl = dp.LinearDifferenceEquation(b, a, Ts, u_min=-2, u_max=2)

    z = dp.analyse_discrete(G, ctrl)
    sim = dp.simulate_sampled(G, ctrl, 40, ref, dist, oversample=20)
    print(f"Ts={Ts:<4}: |z-poles|max = {np.max(np.abs(z.poles)):.4f}, "
          f"PM = {z.margins['phase_margin_deg']:.1f} deg")
    line, = ax.plot(sim.t, sim.y, label=f"difference eq., Ts={Ts}")
    ax.plot(sim.tk, sim.yk, ".", color=line.get_color(), ms=4)

ax.set_xlabel("t [s]")
ax.set_ylabel("y")
ax.grid(alpha=0.3)
ax.legend()
ax.set_title("Same plant: s-domain PI vs bespoke difference equations at different Ts")
fig.tight_layout()
plt.show()
