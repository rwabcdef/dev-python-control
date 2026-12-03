# dev-python-control (`dpcontrol`)

Design a controller for a plant in the **s-domain** with
[python-control](https://python-control.readthedocs.io/). Then control the **same plant** in
the **z-domain** with a **bespoke difference-equation controller** that you write
sample by sample, the way it would run on a microcontroller. The tool compares all three
views side by side.

```
              s-domain design                 z-domain twin
          ┌──────────────────────┐    ┌───────────────────────────────┐
 plant    │ G(s)                 │ →  │ G(z) = ZOH c2d(G(s), Ts)      │
 control  │ C(s): PID / any TF   │    │ u[k] = f(e[k], e[k-1], u[k-1]…)│  ← your code
 analysis │ margins, root locus, │    │ |z| poles, margins, root      │
          │ Bode, step info      │    │ locus, Bode up to Nyquist     │
          └──────────────────────┘    └───────────────────────────────┘
                           ↘                 ↙
           sampled-data simulation: the difference equation drives the
           *continuous* plant through a ZOH (inter-sample output visible),
           with saturation, computation delay, disturbances and sensor noise
```

## Install


## linux
```bash
git clone https://github.com/rwabcdef/dev-python-control.git
cd dev-python-control
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## windows:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
## ----------------

## Quick start

```bash
dpcontrol run examples/dc_motor_speed.yaml          # summary to terminal, plots to results/dc_motor_speed/
dpcontrol run examples/mass_spring_damper.yaml --show
dpcontrol template -o my_plant.yaml                 # commented starting point
pytest                                              # verification suite
```
```bash
dpcontrol run examples/rw/dc_motor_single_pole.yaml
dpcontrol run examples/rw/dc_motor_single_pole2.yaml
```

Each run writes:

| file | contents |
|---|---|
| `time_response.png` | y and u: s-domain linear response, z-domain linear response (samples), difference-equation controller on the continuous plant (fine line + samples) |
| `bode_loop.png` | G(s), L(s)=C(s)G(s) and L(z)=C(z)G(z) (up to the Nyquist frequency) |
| `bode_closed_loop.png` | T(s) and T(z) |
| `rlocus_s.png`, `rlocus_z.png` | root loci with the unit circle in z, and the design's closed-loop poles marked |
| `pzmap_s.png`, `pzmap_z.png` | poles and zeros of the plant and the closed loop |
| `summary.txt` | transfer functions, the difference equation itself, poles, margins, metrics table |
| `simulation_samples.csv` | t, r, y, u, e per sample, plus the linear z-domain prediction |

The summary ends with `max |y_hybrid[k] - y_z[k]|`. When the controller is linear and
unsaturated, this is ~1e-12: the hand-written difference equation reproduces the z-domain
transfer-function model exactly at the sample instants.

## Study file

```yaml
name: DC motor speed
plant:
  tf: {num: [0.01], den: [0.005, 0.06, 0.1001]}   # or zpk: / ss: ; optional delay: {time, pade_order}
continuous:
  controller: {type: pid, Kp: 100, Ki: 200, Kd: 10, Tf: 0.01}   # or {type: tf, num, den}
discrete:
  Ts: 0.01
  plant_method: zoh       # G(s) -> G(z) used for z analysis
  delay_samples: 0        # computation delay
  controller: {type: pid, method: tustin}
simulation:
  t_end: 3.0
  oversample: 20          # plant sub-steps per sample
  reference:   {type: step, amplitude: 1.0}     # step | ramp | square | sine
  disturbance: {type: step, amplitude: -2, t0: 1.5}   # added at the plant input
  noise_std: 0.0
  open_loop: {type: step, amplitude: auto}   # optional: plant alone, no controller (see below)
```

`simulation.open_loop` adds the open-loop (plant-only) response to `time_response.png` and the
metrics table, so the uncontrolled plant and the effect of the controller appear on one plot.
It is a step applied directly at the plant input; `amplitude: auto` uses r / G(0), the input that
reaches the reference in steady state. The plant-input disturbance is applied too, unless
`disturbance: false` is given inside `open_loop`.

`simulation.time_plot` picks which responses `time_response.png` shows (default: all):
`open_loop` (plant only), `s` (s-domain closed loop), `z` (z-domain closed loop) and
`hybrid` (difference-equation controller on the continuous plant). For example,
`time_plot: [open_loop, s]` compares the uncontrolled plant with the s-domain design only.

### Discrete controller types

| `type` | what runs every sample |
|---|---|
| `pid` | `PIDDifferenceEquation`: positional PID with separate I and D states. `method: tustin \| backward \| forward`, `derivative_on: error \| measurement`, `anti_windup: clamp \| backcalc \| none`, `u_min/u_max`. Gains come from the s-domain PID unless overridden (`Kp:` etc. or `from_continuous: false`). |
| `c2d` | the s-domain controller discretised with `method` (tustin, zoh, matched, euler, backward_diff, foh), run as a general difference equation |
| `coefficients` | your own `a0 u[k] + a1 u[k-1] + … = b0 e[k] + b1 e[k-1] + …` given as `b:` and `a:` |
| `custom` | your own Python class (see below) |

### Writing your own difference-equation controller

```python
# my_controllers.py
import control as ct
from dpcontrol import DifferenceEquationController

class MyPI(DifferenceEquationController):
    def __init__(self, Ts, Kp=1.0, Ki=0.1, **kw):     # kw has plant_c, plant_z, u_min, u_max
        super().__init__(Ts, **kw)
        self.Kp, self.Ki = Kp, Ki
        self.reset()

    def reset(self):
        self.u1 = self.e1 = 0.0

    def update(self, r, y):                            # called once per sample
        e = r - y
        u = self.saturate(self.u1 + self.Kp * (e - self.e1) + self.Ki * self.Ts * e)
        self.u1, self.e1 = u, e
        return u

    def linear_model(self):                            # optional: enables z-domain analysis
        C = ct.tf([self.Kp + self.Ki * self.Ts, -self.Kp], [1, -1], self.Ts)
        return C, C                                    # (Cr, Cy):  U = Cr R - Cy Y
```

```yaml
discrete:
  Ts: 0.1
  controller: {type: custom, path: my_controllers.py, class: MyPI, params: {Kp: 2, Ki: 0.5}}
```

The constructor also receives `plant_c` (G(s)) and `plant_z` (G(z)), so a controller can
design itself from the plant. `examples/custom_controllers.py` has a **Dahlin controller**
designed directly from G(z), and a **slew-rate-limited PI**.

## Examples

| file | shows |
|---|---|
| `dc_motor_speed.yaml` | emulation design: continuous PID → Tustin PID difference equation; exact match with the z model |
| `mass_spring_damper.yaml` | what the s-domain model leaves out: actuator saturation with back-calculation anti-windup, derivative on measurement, 1-sample computation delay, sensor noise |
| `servo_coefficients.yaml` | a lead compensator designed in s, plus a hand-designed lead given as raw difference-equation coefficients |
| `thermal_dahlin.yaml` | a custom controller (Dahlin) designed directly in z, compared with a λ-tuned PI in s |
| `api_demo.py` | using the library from Python; the same PI at several sample periods |

## Library use

```python
import dpcontrol as dp
cfg = dp.load_config("examples/dc_motor_speed.yaml")
res = dp.run_study(cfg)          # res.s / res.z: LoopAnalysis (L, T, Tu, Td, poles, margins …)
print(dp.format_summary(res))    # res.sim: SimResult (t, y fine grid; tk, yk, uk samples)
dp.save_figures(res, "out/")
```

Lower-level building blocks: `make_plant`, `ContinuousPID`, `analyse_loop`,
`analyse_discrete`, `PIDDifferenceEquation`, `LinearDifferenceEquation(.from_tf)`,
`simulate_sampled`, `linear_response`.

## How the simulation works

At each `t_k = k·Ts` the plant output is sampled (plus noise), `controller.update(r, y)` returns
`u[k]`, and `u[k]` is held (after `delay_samples`) while the **continuous** plant is advanced
`oversample` times per period. Each sub-step uses the exact matrix-exponential solution for a
constant input. The z-domain closed loops are built with exact polynomial arithmetic, so
2-DOF controllers and delays add no spurious modes. The test suite checks that the
sampled-data simulation agrees with the z-domain model to 1e-8.
