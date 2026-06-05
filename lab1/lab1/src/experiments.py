from typing import Sequence

import numpy as np

from .constructive_number import ConstructiveNumber
from .objectives import ObjectiveFunction, build_objectives
from .optimization import gradient_descent, nelder_mead, newton_method

DEFAULT_STARTS = {
    "quadratic_good_6d": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    "quadratic_bad_4d": np.array([0.0, 0.0, 0.0, 0.0]),
    "rosenbrock_3d": np.array([-1.2, 1.0, 0.5]),
}

DEFAULT_LR = {
    "quadratic_good_6d": 0.9,
    "quadratic_bad_4d": 0.018,
    "rosenbrock_3d": 0.001,
}


def run_all_methods(name: str):
    x0 = DEFAULT_STARTS[name]
    lr = DEFAULT_LR[name]
    max_gd = 50_000 if name == "rosenbrock_3d" else 10_000
    nm_iter = 4_000 if name == "rosenbrock_3d" else 3_000
    results = []

    obj = build_objectives()[name]
    results.append(gradient_descent(obj, x0, learning_rate=lr, max_iter=max_gd))

    obj = build_objectives()[name]
    results.append(nelder_mead(obj, x0, step=1.0, max_iter=nm_iter, tol=1e-8))

    obj = build_objectives()[name]
    results.append(newton_method(obj, x0, max_iter=100))
    return results


def interval_output_width(objective: ObjectiveFunction, point: Sequence[float], eps: float) -> float:
    cn_point = [ConstructiveNumber.from_real(round(float(v), 8), eps) for v in point]
    value = objective(cn_point)
    if isinstance(value, ConstructiveNumber):
        return float(value.width)
    return 0.0


def epsilon_dynamics(name: str, path: np.ndarray, eps: float, max_points: int = 300) -> tuple[np.ndarray, np.ndarray]:
    if len(path) > max_points:
        indices = np.unique(np.linspace(0, len(path) - 1, max_points).astype(int))
    else:
        indices = np.arange(len(path))
    objective = build_objectives()[name]
    widths = np.array([interval_output_width(objective, path[i], eps) for i in indices], dtype=float)
    return indices, widths
