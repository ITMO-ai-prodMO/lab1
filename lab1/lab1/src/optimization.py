from dataclasses import dataclass
from time import perf_counter
from typing import Sequence

import numpy as np

from .objectives import ObjectiveFunction


def _to_float(value) -> float:
    return float(value)


@dataclass
class OptimizationResult:
    method: str
    x: np.ndarray
    f_value: float
    iterations: int
    elapsed: float
    f_calls: int
    grad_calls: int
    hess_calls: int
    path: np.ndarray
    converged: bool

    def as_dict(self, objective: ObjectiveFunction) -> dict:
        return {
            "function": objective.name,
            "method": self.method,
            "iterations": self.iterations,
            "time_sec": self.elapsed,
            "f_calls": self.f_calls,
            "grad_calls": self.grad_calls,
            "hess_calls": self.hess_calls,
            "f_value": self.f_value,
            "distance_to_min": float(np.linalg.norm(self.x - objective.optimum)),
            "converged": self.converged,
        }


def gradient_descent(
    objective: ObjectiveFunction,
    x0: Sequence[float],
    learning_rate: float,
    max_iter: int = 10_000,
    grad_tol: float = 1e-7,
) -> OptimizationResult:
    objective.reset_counts()
    start = perf_counter()
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    converged = False

    for iteration in range(1, max_iter + 1):
        grad = np.array(objective.gradient(x), dtype=float)
        if np.linalg.norm(grad) < grad_tol:
            converged = True
            break
        x = x - learning_rate * grad
        path.append(x.copy())
    else:
        iteration = max_iter

    f_value = _to_float(objective(x))
    elapsed = perf_counter() - start
    return OptimizationResult(
        method=f"gradient_descent(lr={learning_rate:g})",
        x=x,
        f_value=f_value,
        iterations=iteration,
        elapsed=elapsed,
        f_calls=objective.f_calls,
        grad_calls=objective.grad_calls,
        hess_calls=objective.hess_calls,
        path=np.array(path),
        converged=converged,
    )


def nelder_mead(
    objective: ObjectiveFunction,
    x0: Sequence[float],
    step: float = 1.0,
    max_iter: int = 3_000,
    tol: float = 1e-8,
    alpha: float = 1.0,
    gamma: float = 2.0,
    rho: float = 0.5,
    sigma: float = 0.5,
) -> OptimizationResult:
    objective.reset_counts()
    start = perf_counter()
    x0 = np.array(x0, dtype=float)
    n = len(x0)
    simplex = [x0]
    for i in range(n):
        point = x0.copy()
        point[i] += step
        simplex.append(point)
    simplex = np.array(simplex)
    values = np.array([_to_float(objective(point)) for point in simplex])
    best_path = [simplex[int(np.argmin(values))].copy()]
    converged = False

    for iteration in range(1, max_iter + 1):
        order = np.argsort(values)
        simplex = simplex[order]
        values = values[order]

        if np.std(values) < tol and np.max(np.linalg.norm(simplex - simplex[0], axis=1)) < tol:
            converged = True
            break

        centroid = np.mean(simplex[:-1], axis=0)
        worst = simplex[-1]
        reflected = centroid + alpha * (centroid - worst)
        f_reflected = _to_float(objective(reflected))

        if values[0] <= f_reflected < values[-2]:
            simplex[-1] = reflected
            values[-1] = f_reflected
        elif f_reflected < values[0]:
            expanded = centroid + gamma * (reflected - centroid)
            f_expanded = _to_float(objective(expanded))
            if f_expanded < f_reflected:
                simplex[-1] = expanded
                values[-1] = f_expanded
            else:
                simplex[-1] = reflected
                values[-1] = f_reflected
        else:
            contracted = centroid + rho * (worst - centroid)
            f_contracted = _to_float(objective(contracted))
            if f_contracted < values[-1]:
                simplex[-1] = contracted
                values[-1] = f_contracted
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + sigma * (simplex[i] - simplex[0])
                    values[i] = _to_float(objective(simplex[i]))

        best_path.append(simplex[int(np.argmin(values))].copy())
    else:
        iteration = max_iter

    order = np.argsort(values)
    simplex = simplex[order]
    values = values[order]
    x = simplex[0]
    f_value = _to_float(objective(x))
    elapsed = perf_counter() - start
    return OptimizationResult(
        method=f"nelder_mead(step={step:g})",
        x=x,
        f_value=f_value,
        iterations=iteration,
        elapsed=elapsed,
        f_calls=objective.f_calls,
        grad_calls=objective.grad_calls,
        hess_calls=objective.hess_calls,
        path=np.array(best_path),
        converged=converged,
    )


def newton_method(
    objective: ObjectiveFunction,
    x0: Sequence[float],
    max_iter: int = 100,
    grad_tol: float = 1e-9,
    regularization: float = 1e-8,
) -> OptimizationResult:
    objective.reset_counts()
    start = perf_counter()
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    converged = False

    for iteration in range(1, max_iter + 1):
        grad = np.array(objective.gradient(x), dtype=float)
        if np.linalg.norm(grad) < grad_tol:
            converged = True
            break
        hessian = np.array(objective.hessian(x), dtype=float)
        hessian = hessian + regularization * np.eye(len(x))
        direction = np.linalg.solve(hessian, grad)

        current_value = _to_float(objective(x))
        damping = 1.0
        while damping > 1e-6:
            candidate = x - damping * direction
            candidate_value = _to_float(objective(candidate))
            if candidate_value <= current_value:
                x = candidate
                break
            damping *= 0.5
        else:
            x = x - 1e-4 * grad
        path.append(x.copy())
    else:
        iteration = max_iter

    f_value = _to_float(objective(x))
    elapsed = perf_counter() - start
    return OptimizationResult(
        method="newton",
        x=x,
        f_value=f_value,
        iterations=iteration,
        elapsed=elapsed,
        f_calls=objective.f_calls,
        grad_calls=objective.grad_calls,
        hess_calls=objective.hess_calls,
        path=np.array(path),
        converged=converged,
    )
