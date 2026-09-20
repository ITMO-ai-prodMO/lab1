from __future__ import annotations
import numpy as np
from typing import Sequence
from constructive_number import ConstructiveNumber, Number


class Objective:
    name = "Objective"
    dimension = 0
    optimum = None

    def __call__(self, x: Sequence[Number]) -> Number:
        raise NotImplementedError

    def gradient(self, x: Sequence[Number]) -> Sequence[Number]:
        raise NotImplementedError

    def hessian(self, x: Sequence[Number]) -> np.ndarray:
        raise NotImplementedError

    def value(self, x):
        v = self(x)
        return float(v.midpoint if isinstance(v, ConstructiveNumber) else v)


class Quadratic(Objective):
    def __init__(self, A, name):
        self.A = np.asarray(A, dtype=float)
        self.dimension = self.A.shape[0]
        self.name = name
        self.optimum = np.zeros(self.dimension)

    def __call__(self, x):
        y = list(x)
        result = 0
        for i in range(self.dimension):
            for j in range(self.dimension):
                result = result + self.A[i, j] * y[i] * y[j]
        return result

    def gradient(self, x):
        y = list(x)
        return [2 * sum(self.A[i, j] * y[j] for j in range(self.dimension))
                for i in range(self.dimension)]

    def hessian(self, x):
        return 2 * self.A


class Rosenbrock3(Objective):
    name = "Rosenbrock-3"
    dimension = 3
    optimum = np.ones(3)

    def __call__(self, x):
        x0, x1, x2 = x
        return (100 * (x1 - x0 * x0) * (x1 - x0 * x0)
                + (1 - x0) * (1 - x0)
                + 100 * (x2 - x1 * x1) * (x2 - x1 * x1)
                + (1 - x1) * (1 - x1))

    def gradient(self, x):
        x0, x1, x2 = x
        return [
            -400 * x0 * (x1 - x0 * x0) - 2 * (1 - x0),
            200 * (x1 - x0 * x0) - 400 * x1 * (x2 - x1 * x1) - 2 * (1 - x1),
            200 * (x2 - x1 * x1),
        ]

    def hessian(self, x):
        x0, x1, x2 = map(float, x)
        return np.array([
            [1200 * x0 * x0 - 400 * x1 + 2, -400 * x0, 0],
            [-400 * x0, 200 + 1200 * x1 * x1 - 400 * x2 + 2, -400 * x1],
            [0, -400 * x1, 200],
        ], dtype=float)


quad_good = Quadratic(
    np.diag([1, 1.05, 0.98, 1.02, 1.08, 0.95]),
    "Quadratic-6 (cond≈1.14)",
)
quad_bad = Quadratic(
    np.diag([1, 100, 1, 1]),
    "Quadratic-4 (cond=100)",
)
rosen = Rosenbrock3()

OBJECTIVES = [quad_good, quad_bad, rosen]
STARTS = {
    quad_good.name: np.array([4, -3, 2, 1, -2, 3.0]),
    quad_bad.name: np.array([4, -3, 2, 1.0]),
    rosen.name: np.array([-1.5, 1.5, -1.0]),
}
LEARNING_RATES = {quad_good.name: 0.5, quad_bad.name: 0.0098, rosen.name: 0.00142}
