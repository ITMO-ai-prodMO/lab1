
from __future__ import annotations

import time
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from constructive_number import ConstructiveNumber
from functions import BlackBoxFunction, is_constructive, to_real_scalar, to_real_vector, vector_epsilons


def make_constructive_vector(x: Sequence[float], epsilon: float) -> List[ConstructiveNumber]:
    return [ConstructiveNumber.from_real(float(v), float(epsilon)) for v in x]


def clone_point(x: Sequence):
    result = []
    for value in x:
        if is_constructive(value):
            result.append(ConstructiveNumber.from_bounds(value.a, value.b))
        else:
            result.append(float(value))
    return result


def point_to_midpoint(x: Sequence) -> np.ndarray:
    return to_real_vector(x, alpha=0.5)


def point_eps_stats(x: Sequence) -> Dict[str, float]:
    eps = vector_epsilons(x)
    if len(eps) == 0:
        return {"max": 0.0, "mean": 0.0}
    return {"max": float(eps.max()), "mean": float(eps.mean())}


def scalar_eps(value) -> float:
    if is_constructive(value):
        return float(value.epsilon)
    return 0.0


@dataclass
class OptimizationResult:
    method_name: str
    function_name: str
    initial_point: np.ndarray
    final_point: np.ndarray
    final_value: float
    distance_to_optimum: float
    iterations: int
    elapsed_time: float
    value_calls: int
    gradient_calls: int
    hessian_calls: int
    history_points: List[np.ndarray] = field(default_factory=list)
    history_values: List[float] = field(default_factory=list)
    history_value_eps: List[float] = field(default_factory=list)
    history_point_eps: List[float] = field(default_factory=list)
    learning_rate: Optional[float] = None


def _record_history(history_points, history_values, history_value_eps, history_point_eps, point, value):
    history_points.append(point_to_midpoint(point))
    history_values.append(to_real_scalar(value))
    history_value_eps.append(scalar_eps(value))
    history_point_eps.append(point_eps_stats(point)["max"])


def gradient_norm(grad: Sequence) -> float:
    vals = [to_real_scalar(g) for g in grad]
    return float(np.linalg.norm(vals))


def gradient_descent(
    func: BlackBoxFunction,
    x0: Sequence[float],
    learning_rate: float,
    epsilon: float = 0.0,
    max_iter: int = 300,
    tol: float = 1e-8,
) -> OptimizationResult:
    func.reset_counters()
    x = make_constructive_vector(x0, epsilon) if epsilon > 0 else [float(v) for v in x0]
    history_points, history_values, history_value_eps, history_point_eps = [], [], [], []
    start = time.perf_counter()

    value = func.value(x)
    _record_history(history_points, history_values, history_value_eps, history_point_eps, x, value)

    for iteration in range(1, max_iter + 1):
        grad = func.gradient(x)
        gnorm = gradient_norm(grad)
        if not math.isfinite(gnorm) or gnorm < tol:
            break
        x = [xi - learning_rate * gi for xi, gi in zip(x, grad)]
        value = func.value(x)
        _record_history(history_points, history_values, history_value_eps, history_point_eps, x, value)

        current_point = point_to_midpoint(x)
        if not np.all(np.isfinite(current_point)) or np.linalg.norm(current_point) > 1e6:
            break
        if abs(to_real_scalar(value)) > 1e12:
            break
        if np.linalg.norm(current_point - func.optimum) < tol:
            break
    else:
        iteration = max_iter

    elapsed = time.perf_counter() - start
    final_point = point_to_midpoint(x)
    return OptimizationResult(
        method_name="Gradient descent",
        function_name=func.name,
        initial_point=np.array(x0, dtype=float),
        final_point=final_point,
        final_value=to_real_scalar(value),
        distance_to_optimum=float(np.linalg.norm(final_point - func.optimum)),
        iterations=iteration,
        elapsed_time=elapsed,
        value_calls=func.counters.value_calls,
        gradient_calls=func.counters.gradient_calls,
        hessian_calls=func.counters.hessian_calls,
        history_points=history_points,
        history_values=history_values,
        history_value_eps=history_value_eps,
        history_point_eps=history_point_eps,
        learning_rate=learning_rate,
    )


def nelder_mead(
    func: BlackBoxFunction,
    x0: Sequence[float],
    epsilon: float = 0.0,
    step: float = 0.5,
    alpha: float = 1.0,
    gamma: float = 2.0,
    rho: float = 0.5,
    sigma: float = 0.5,
    max_iter: int = 250,
    tol: float = 1e-8,
) -> OptimizationResult:
    func.reset_counters()
    dim = len(x0)
    simplex = [np.array(x0, dtype=float)]
    for i in range(dim):
        point = np.array(x0, dtype=float)
        point[i] += step
        simplex.append(point)

    if epsilon > 0:
        simplex = [make_constructive_vector(p, epsilon) for p in simplex]
    else:
        simplex = [[float(v) for v in p] for p in simplex]

    history_points, history_values, history_value_eps, history_point_eps = [], [], [], []
    start = time.perf_counter()

    def f_val(point):
        return func.value(point)

    values = [f_val(p) for p in simplex]
    best_index = int(np.argmin([to_real_scalar(v) for v in values]))
    _record_history(history_points, history_values, history_value_eps, history_point_eps, simplex[best_index], values[best_index])

    for iteration in range(1, max_iter + 1):
        order = np.argsort([to_real_scalar(v) for v in values])
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]

        current_values = np.array([to_real_scalar(v) for v in values], dtype=float)
        if np.std(current_values) < tol:
            break

        centroid = []
        for j in range(dim):
            total = simplex[0][j]
            for i in range(1, dim):
                total = total + simplex[i][j]
            centroid.append(total / dim)

        worst = simplex[-1]
        reflected = [c + alpha * (c - w) for c, w in zip(centroid, worst)]
        reflected_value = f_val(reflected)

        if to_real_scalar(values[0]) <= to_real_scalar(reflected_value) < to_real_scalar(values[-2]):
            simplex[-1], values[-1] = reflected, reflected_value
        elif to_real_scalar(reflected_value) < to_real_scalar(values[0]):
            expanded = [c + gamma * (r - c) for c, r in zip(centroid, reflected)]
            expanded_value = f_val(expanded)
            if to_real_scalar(expanded_value) < to_real_scalar(reflected_value):
                simplex[-1], values[-1] = expanded, expanded_value
            else:
                simplex[-1], values[-1] = reflected, reflected_value
        else:
            contracted = [c + rho * (w - c) for c, w in zip(centroid, worst)]
            contracted_value = f_val(contracted)
            if to_real_scalar(contracted_value) < to_real_scalar(values[-1]):
                simplex[-1], values[-1] = contracted, contracted_value
            else:
                best = simplex[0]
                new_simplex = [best]
                for i in range(1, len(simplex)):
                    shrunk = [best[j] + sigma * (simplex[i][j] - best[j]) for j in range(dim)]
                    new_simplex.append(shrunk)
                simplex = new_simplex
                values = [f_val(p) for p in simplex]

        best_index = int(np.argmin([to_real_scalar(v) for v in values]))
        _record_history(history_points, history_values, history_value_eps, history_point_eps, simplex[best_index], values[best_index])

    else:
        iteration = max_iter

    elapsed = time.perf_counter() - start
    best_index = int(np.argmin([to_real_scalar(v) for v in values]))
    best_point = simplex[best_index]
    best_value = values[best_index]
    final_point = point_to_midpoint(best_point)

    return OptimizationResult(
        method_name="Nelder-Mead",
        function_name=func.name,
        initial_point=np.array(x0, dtype=float),
        final_point=final_point,
        final_value=to_real_scalar(best_value),
        distance_to_optimum=float(np.linalg.norm(final_point - func.optimum)),
        iterations=iteration,
        elapsed_time=elapsed,
        value_calls=func.counters.value_calls,
        gradient_calls=func.counters.gradient_calls,
        hessian_calls=func.counters.hessian_calls,
        history_points=history_points,
        history_values=history_values,
        history_value_eps=history_value_eps,
        history_point_eps=history_point_eps,
    )


def newton_method(
    func: BlackBoxFunction,
    x0: Sequence[float],
    epsilon: float = 0.0,
    damping: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> OptimizationResult:
    func.reset_counters()
    x = make_constructive_vector(x0, epsilon) if epsilon > 0 else [float(v) for v in x0]
    history_points, history_values, history_value_eps, history_point_eps = [], [], [], []
    start = time.perf_counter()

    value = func.value(x)
    _record_history(history_points, history_values, history_value_eps, history_point_eps, x, value)

    for iteration in range(1, max_iter + 1):
        grad = func.gradient(x)
        grad_real = np.array([to_real_scalar(g) for g in grad], dtype=float)
        if np.linalg.norm(grad_real) < tol:
            break
        hess = func.hessian(x)
        try:
            step = np.linalg.solve(hess, grad_real)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad_real, rcond=None)[0]

        current_value = to_real_scalar(value)
        step_scale = damping
        accepted = False
        while step_scale > 1e-6:
            candidate = [xi - step_scale * si for xi, si in zip(x, step)]
            candidate_value = func.value(candidate)
            if to_real_scalar(candidate_value) < current_value:
                x = candidate
                value = candidate_value
                accepted = True
                break
            step_scale *= 0.5

        if not accepted:
            x = [xi - 1e-3 * gi for xi, gi in zip(x, grad)]
            value = func.value(x)

        _record_history(history_points, history_values, history_value_eps, history_point_eps, x, value)
        current_point = point_to_midpoint(x)
        if not np.all(np.isfinite(current_point)) or np.linalg.norm(current_point) > 1e6:
            break
        if abs(to_real_scalar(value)) > 1e12:
            break
        if np.linalg.norm(current_point - func.optimum) < tol:
            break
    else:
        iteration = max_iter

    elapsed = time.perf_counter() - start
    final_point = point_to_midpoint(x)
    return OptimizationResult(
        method_name="Newton",
        function_name=func.name,
        initial_point=np.array(x0, dtype=float),
        final_point=final_point,
        final_value=to_real_scalar(value),
        distance_to_optimum=float(np.linalg.norm(final_point - func.optimum)),
        iterations=iteration,
        elapsed_time=elapsed,
        value_calls=func.counters.value_calls,
        gradient_calls=func.counters.gradient_calls,
        hessian_calls=func.counters.hessian_calls,
        history_points=history_points,
        history_values=history_values,
        history_value_eps=history_value_eps,
        history_point_eps=history_point_eps,
    )


def tune_learning_rate(
    func: BlackBoxFunction,
    x0: Sequence[float],
    epsilon: float,
    candidates: Sequence[float],
    max_iter: int = 120,
) -> float:
    best_lr = None
    best_score = None
    for lr in candidates:
        result = gradient_descent(
            func=func,
            x0=x0,
            learning_rate=lr,
            epsilon=epsilon,
            max_iter=max_iter,
        )
        final_value = result.final_value if math.isfinite(result.final_value) else float("inf")
        final_dist = result.distance_to_optimum if math.isfinite(result.distance_to_optimum) else float("inf")
        score = (final_value, final_dist, result.iterations)
        if best_score is None or score < best_score:
            best_score = score
            best_lr = lr
    return float(best_lr)
