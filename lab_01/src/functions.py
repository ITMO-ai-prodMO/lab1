
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np

from constructive_number import ConstructiveNumber


def is_constructive(x) -> bool:
    return isinstance(x, ConstructiveNumber)


def ensure_scalar(x):
    return x if is_constructive(x) else float(x)


def zero_like(example):
    return ConstructiveNumber.from_real(0.0, 0.0) if is_constructive(example) else 0.0


def one_like(example):
    return ConstructiveNumber.from_real(1.0, 0.0) if is_constructive(example) else 1.0


def to_real_scalar(x, alpha: float = 0.5) -> float:
    return x.value(alpha) if is_constructive(x) else float(x)


def to_real_vector(x: Sequence, alpha: float = 0.5) -> np.ndarray:
    return np.array([to_real_scalar(v, alpha=alpha) for v in x], dtype=float)


def vector_epsilons(x: Sequence) -> np.ndarray:
    result = []
    for value in x:
        if is_constructive(value):
            result.append(float(value.epsilon))
        else:
            result.append(0.0)
    return np.array(result, dtype=float)


def dot_generic(v1: Sequence, v2: Sequence):
    if len(v1) != len(v2):
        raise ValueError("Vector lengths must match")
    if len(v1) == 0:
        return 0.0
    total = zero_like(v1[0])
    for a, b in zip(v1, v2):
        total = total + a * b
    return total


@dataclass
class EvaluationCounters:
    value_calls: int = 0
    gradient_calls: int = 0
    hessian_calls: int = 0

    def reset(self) -> None:
        self.value_calls = 0
        self.gradient_calls = 0
        self.hessian_calls = 0


class BlackBoxFunction:
    def __init__(self, name: str, dimension: int, optimum: Sequence[float]):
        self.name = name
        self.dimension = dimension
        self.optimum = np.array(optimum, dtype=float)
        self.counters = EvaluationCounters()

    def reset_counters(self) -> None:
        self.counters.reset()

    def __call__(self, x: Sequence):
        return self.value(x)

    def value(self, x: Sequence):
        raise NotImplementedError

    def gradient(self, x: Sequence):
        raise NotImplementedError

    def hessian(self, x: Sequence):
        raise NotImplementedError

    def optimum_value(self) -> float:
        return 0.0

    def section_value(self, x1: float, x2: float) -> float:
        point = self.optimum.copy()
        point[0] = x1
        point[1] = x2
        return float(self.value(point))


class QuadraticFunction(BlackBoxFunction):
    def __init__(self, name: str, diagonal: Sequence[float], center: Sequence[float]):
        diagonal = np.array(diagonal, dtype=float)
        center = np.array(center, dtype=float)
        super().__init__(name=name, dimension=len(diagonal), optimum=center)
        self.diagonal = diagonal
        self.center = center

    @property
    def condition_number(self) -> float:
        return float(self.diagonal.max() / self.diagonal.min())

    def value(self, x: Sequence):
        self.counters.value_calls += 1
        diffs = [xi - ci for xi, ci in zip(x, self.center)]
        total = zero_like(diffs[0])
        for coeff, d in zip(self.diagonal, diffs):
            total = total + 0.5 * coeff * d * d
        return total

    def gradient(self, x: Sequence):
        self.counters.gradient_calls += 1
        return [coeff * (xi - ci) for coeff, xi, ci in zip(self.diagonal, x, self.center)]

    def hessian(self, x: Sequence):
        self.counters.hessian_calls += 1
        return np.diag(self.diagonal)


class Rosenbrock3D(BlackBoxFunction):
    def __init__(self):
        super().__init__(name="Rosenbrock-3D", dimension=3, optimum=[1.0, 1.0, 1.0])

    def value(self, x: Sequence):
        self.counters.value_calls += 1
        total = zero_like(x[0])
        for i in range(2):
            term1 = x[i + 1] - x[i] * x[i]
            term2 = 1 - x[i]
            total = total + 100 * term1 * term1 + term2 * term2
        return total

    def gradient(self, x: Sequence):
        self.counters.gradient_calls += 1
        x1, x2, x3 = x
        g1 = -400 * x1 * (x2 - x1 * x1) - 2 * (1 - x1)
        g2 = 200 * (x2 - x1 * x1) - 400 * x2 * (x3 - x2 * x2) - 2 * (1 - x2)
        g3 = 200 * (x3 - x2 * x2)
        return [g1, g2, g3]

    def hessian(self, x: Sequence):
        self.counters.hessian_calls += 1
        x1, x2, x3 = [to_real_scalar(v) for v in x]
        h = np.zeros((3, 3), dtype=float)
        h[0, 0] = 1200 * x1**2 - 400 * x2 + 2
        h[0, 1] = -400 * x1
        h[1, 0] = -400 * x1
        h[1, 1] = 1200 * x2**2 - 400 * x3 + 202
        h[1, 2] = -400 * x2
        h[2, 1] = -400 * x2
        h[2, 2] = 200
        return h


def get_default_functions() -> List[BlackBoxFunction]:
    quadratic_good = QuadraticFunction(
        name="Quadratic-6D-good",
        diagonal=[0.92, 0.97, 1.00, 1.05, 1.08, 1.12],
        center=[1.0, -2.0, 0.5, 3.0, -1.5, 2.0],
    )
    quadratic_bad = QuadraticFunction(
        name="Quadratic-4D-bad",
        diagonal=[1.0, 10.0, 50.0, 100.0],
        center=[-1.0, 2.0, -3.0, 0.5],
    )
    rosenbrock = Rosenbrock3D()
    return [quadratic_good, quadratic_bad, rosenbrock]
