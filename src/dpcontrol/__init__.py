"""dpcontrol: s-domain design -> z-domain discretisation -> bespoke difference-equation control."""
from .analysis import (LoopAnalysis, analyse_discrete, analyse_loop, discretise_plant,
                       linear_response, response_metrics)
from .diffeq import DifferenceEquationController, LinearDifferenceEquation, PIDDifferenceEquation
from .plant import make_plant
from .scontrol import ContinuousPID, make_continuous_controller
from .signals import make_signal
from .simulate import SimResult, simulate_sampled
from .study import format_summary, load_config, run_study, save_figures

__version__ = "0.1.0"

__all__ = [
    "ContinuousPID", "DifferenceEquationController", "LinearDifferenceEquation", "LoopAnalysis",
    "PIDDifferenceEquation", "SimResult", "analyse_discrete", "analyse_loop", "discretise_plant",
    "format_summary", "linear_response", "load_config", "make_continuous_controller",
    "make_plant", "make_signal", "response_metrics", "run_study", "save_figures",
    "simulate_sampled",
]
