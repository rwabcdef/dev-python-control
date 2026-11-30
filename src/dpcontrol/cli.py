"""Command line interface:  dpcontrol run <study.yaml>  |  dpcontrol template"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

TEMPLATE = """\
# dpcontrol study file
name: My plant

plant:                       # continuous-time G(s): one of tf / zpk / ss
  tf: {num: [1.0], den: [1.0, 3.0, 2.0]}
  # zpk: {zeros: [], poles: [-1, -2], gain: 1}
  # ss:  {A: [[0, 1], [-2, -3]], B: [[0], [1]], C: [[1, 0]], D: [[0]]}
  # delay: {time: 0.1, pade_order: 3}

continuous:                  # s-domain design
  controller: {type: pid, Kp: 5.0, Ki: 4.0, Kd: 0.5, Tf: 0.02}
  # controller: {type: tf, num: [...], den: [...]}

discrete:                    # z-domain / difference-equation twin
  Ts: 0.05
  plant_method: zoh          # how G(s) -> G(z) for analysis (zoh is exact for a DAC)
  delay_samples: 0           # computation delay, in samples
  controller:
    type: pid                # pid | c2d | coefficients | custom
    method: tustin           # pid: tustin|backward|forward ; c2d: tustin|zoh|euler|backward_diff|matched|foh
    derivative_on: error     # pid: error | measurement
    anti_windup: clamp       # pid: clamp | backcalc | none
    # u_min: -10
    # u_max: 10
    # --- coefficients:  a0 u[k] + a1 u[k-1] + ... = b0 e[k] + b1 e[k-1] + ...
    # type: coefficients
    # b: [b0, b1, b2]
    # a: [1, a1, a2]
    # --- custom: your own DifferenceEquationController subclass
    # type: custom
    # path: custom_controllers.py
    # class: DahlinController
    # params: {lam: 0.5}

simulation:
  t_end: 6.0
  oversample: 20             # plant sub-steps per sample (shows inter-sample behaviour)
  reference: {type: step, amplitude: 1.0, t0: 0.0}
  disturbance: {type: step, amplitude: -0.5, t0: 3.0}   # added at the plant input
  noise_std: 0.0             # measurement noise
  seed: 0
  # open_loop: {type: step, amplitude: auto}   # also plot the plant alone (no controller); auto = r / G(0)
  # time_plot: [open_loop, s, z, hybrid]           # which responses time_response.png shows
"""


def main(argv=None) -> int:
    # The summary contains non-ASCII (ω, ≳, …). On Windows, redirected or piped output
    # defaults to the ANSI code page and cannot encode it, so force UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="dpcontrol", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a study file")
    r.add_argument("config", type=Path)
    r.add_argument("-o", "--out", type=Path, help="output directory (default results/<config name>)")
    r.add_argument("--show", action="store_true", help="also open interactive plot windows")
    r.add_argument("--no-plots", action="store_true", help="only print the summary")

    t = sub.add_parser("template", help="print a commented study template")
    t.add_argument("-o", "--out", type=Path, help="write to file instead of stdout")

    args = ap.parse_args(argv)

    if args.cmd == "template":
        if args.out:
            args.out.write_text(TEMPLATE, encoding="utf-8")
            print(f"wrote {args.out}")
        else:
            sys.stdout.write(TEMPLATE)
        return 0

    from .study import format_summary, load_config, run_study, save_figures

    cfg = load_config(args.config)
    res = run_study(cfg)
    print(format_summary(res))
    if not args.no_plots:
        out = args.out or Path("results") / cfg["_stem"]
        paths = save_figures(res, out, show=args.show)
        print(f"wrote {len(paths)} files to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
