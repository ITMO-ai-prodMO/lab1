from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, List, Sequence

import numpy as np

from .constructive_number import ConstructiveNumber


def _has_constructive(x: Sequence[object]) -> bool:
    return any(isinstance(v, ConstructiveNumber) for v in x)


def _zero_like(x: Sequence[object]):
    return ConstructiveNumber.exact(0) if _has_constructive(x) else 0.0


@dataclass
class ObjectiveFunction:
    name: str
    dimension: int
    optimum: np.ndarray
    value_impl: Callable[[Sequence[object]], object]
    grad_impl: Callable[[Sequence[object]], Sequence[object]]
    hess_impl: Callable[[Sequence[object]], Sequence[Sequence[object]]]
    f_calls: int = 0
    grad_calls: int = 0
    hess_calls: int = 0

    def __call__(self, x: Sequence[object]):
        self.f_calls += 1
        return self.value_impl(x)

    def gradient(self, x: Sequence[object]):
        self.grad_calls += 1
        return self.grad_impl(x)

    def hessian(self, x: Sequence[object]):
        self.hess_calls += 1
        return self.hess_impl(x)

    def reset_counts(self) -> None:
        self.f_calls = 0
        self.grad_calls = 0
        self.hess_calls = 0

    def counts(self) -> dict:
        return {"f_calls": self.f_calls, "grad_calls": self.grad_calls, "hess_calls": self.hess_calls}


def make_quadratic(name: str, diagonal: Sequence[float], shift: Sequence[float]) -> ObjectiveFunction:
    diag = [Fraction(str(v)) for v in diagonal]
    center = [Fraction(str(v)) for v in shift]
    dimension = len(diag)
    optimum = np.array(shift, dtype=float)

    def value(x: Sequence[object]):
        result = _zero_like(x)
        for d_i, s_i, x_i in zip(diag, center, x):
            delta = x_i - s_i
            result = result + Fraction(1, 2) * d_i * delta * delta
        return result

    def gradient(x: Sequence[object]):
        return [d_i * (x_i - s_i) for d_i, s_i, x_i in zip(diag, center, x)]

    def hessian(x: Sequence[object]):
        matrix: List[List[object]] = []
        use_cn = _has_constructive(x)
        for i in range(dimension):
            row = []
            for j in range(dimension):
                value_ij = diag[i] if i == j else Fraction(0)
                row.append(ConstructiveNumber.exact(value_ij) if use_cn else float(value_ij))
            matrix.append(row)
        return matrix

    return ObjectiveFunction(name, dimension, optimum, value, gradient, hessian)


def make_rosenbrock_3() -> ObjectiveFunction:
    dimension = 3
    optimum = np.ones(dimension, dtype=float)

    def value(x: Sequence[object]):
        result = _zero_like(x)
        for i in range(dimension - 1):
            result = result + 100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
        return result

    def gradient(x: Sequence[object]):
        x0, x1, x2 = x
        g0 = -400 * x0 * (x1 - x0 ** 2) - 2 * (1 - x0)
        g1 = 200 * (x1 - x0 ** 2) - 400 * x1 * (x2 - x1 ** 2) - 2 * (1 - x1)
        g2 = 200 * (x2 - x1 ** 2)
        return [g0, g1, g2]

    def hessian(x: Sequence[object]):
        x0, x1, x2 = x
        return [
            [1200 * x0 ** 2 - 400 * x1 + 2, -400 * x0, 0],
            [-400 * x0, 202 + 1200 * x1 ** 2 - 400 * x2, -400 * x1],
            [0, -400 * x1, 200],
        ]

    return ObjectiveFunction("rosenbrock_3d", dimension, optimum, value, gradient, hessian)


def build_objectives() -> dict[str, ObjectiveFunction]:
    return {
        "quadratic_good_6d": make_quadratic(
            "quadratic_good_6d",
            diagonal=[1.0, 1.1, 0.9, 1.2, 0.95, 1.05],
            shift=[1.0, -2.0, 0.5, 3.0, -1.5, 2.0],
        ),
        "quadratic_bad_4d": make_quadratic(
            "quadratic_bad_4d",
            diagonal=[1.0, 10.0, 50.0, 100.0],
            shift=[2.0, -1.0, 1.5, -2.5],
        ),
        "rosenbrock_3d": make_rosenbrock_3(),
    }


def condition_number(obj: ObjectiveFunction) -> float:
    hessian = np.array(obj.hess_impl(obj.optimum), dtype=float)
    values = np.linalg.eigvalsh(hessian)
    return float(np.max(values) / np.min(values))
