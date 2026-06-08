from .constructive_number import ConstructiveNumber
from .black_box import make_quadratic_good, make_quadratic_bad, make_rosenbrock, BlackBox
from .optimizers import nelder_mead, gradient_descent, gradient_descent_armijo
from .utils import (
    run_with_constructive,
    track_eps_along_path,
    compute_condition_number,
    plot_convergence,
    plot_level_curves,
    plot_eps_dynamics,
    plot_func_calls,
    summary_table,
)

__all__ = [
    "ConstructiveNumber",
    "make_quadratic_good",
    "make_quadratic_bad",
    "make_rosenbrock",
    "BlackBox",
    "nelder_mead",
    "gradient_descent",
    "gradient_descent_armijo",
    "run_with_constructive",
    "track_eps_along_path",
    "compute_condition_number",
    "plot_convergence",
    "plot_level_curves",
    "plot_eps_dynamics",
    "plot_func_calls",
    "summary_table",
]
