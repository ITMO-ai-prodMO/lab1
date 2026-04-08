from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence


Vector = Sequence[object]


def _ensure_vector(values: Iterable[object]) -> list[object]:
    return list(values)


@dataclass
class ObjectiveFunction:
    name: str
    dimension: int
    optimum_point: list[float]
    optimal_value: float = 0.0
    value_calls: int = 0
    gradient_calls: int = 0
    hessian_calls: int = 0
    metadata: dict[str, object] = field(default_factory=dict)

    def value(self, x: Vector) -> object:
        self.value_calls += 1
        return self._value(_ensure_vector(x))

    def gradient(self, x: Vector) -> list[object]:
        self.gradient_calls += 1
        return self._gradient(_ensure_vector(x))

    def hessian(self, x: Vector) -> list[list[object]]:
        self.hessian_calls += 1
        return self._hessian(_ensure_vector(x))

    def reset_counters(self) -> None:
        self.value_calls = 0
        self.gradient_calls = 0
        self.hessian_calls = 0

    def counters(self) -> dict[str, int]:
        return {
            "value_calls": self.value_calls,
            "gradient_calls": self.gradient_calls,
            "hessian_calls": self.hessian_calls,
        }

    def _value(self, x: list[object]) -> object:
        raise NotImplementedError

    def _gradient(self, x: list[object]) -> list[object]:
        raise NotImplementedError

    def _hessian(self, x: list[object]) -> list[list[object]]:
        raise NotImplementedError


class QuadraticFunction(ObjectiveFunction):
    def __init__(self, name: str, diagonal: Sequence[float], center: Sequence[float]):
        diagonal_list = list(diagonal)
        center_list = list(center)
        condition_number = max(diagonal_list) / min(diagonal_list)
        super().__init__(
            name=name,
            dimension=len(diagonal_list),
            optimum_point=center_list,
            optimal_value=0.0,
            metadata={"condition_number": condition_number},
        )
        self.diagonal = diagonal_list
        self.center = center_list

    def _value(self, x: list[object]) -> object:
        total = 0
        for coef, xi, ci in zip(self.diagonal, x, self.center):
            diff = xi - ci
            total = total + 0.5 * coef * diff * diff
        return total

    def _gradient(self, x: list[object]) -> list[object]:
        return [coef * (xi - ci) for coef, xi, ci in zip(self.diagonal, x, self.center)]

    def _hessian(self, x: list[object]) -> list[list[object]]:
        _ = x
        return [
            [self.diagonal[i] if i == j else 0.0 for j in range(self.dimension)]
            for i in range(self.dimension)
        ]


class GoodConditionedQuadratic(QuadraticFunction):
    def __init__(self) -> None:
        super().__init__(
            name="good_quadratic_6d",
            diagonal=[1.0, 1.1, 0.95, 1.05, 0.9, 1.2],
            center=[1.5, -2.0, 0.5, 3.0, -1.0, 2.5],
        )


class PoorConditionedQuadratic(QuadraticFunction):
    def __init__(self) -> None:
        super().__init__(
            name="poor_quadratic_4d",
            diagonal=[1.0, 10.0, 50.0, 100.0],
            center=[-1.0, 2.5, -3.0, 0.75],
        )


class Rosenbrock3D(ObjectiveFunction):
    def __init__(self) -> None:
        super().__init__(
            name="rosenbrock_3d",
            dimension=3,
            optimum_point=[1.0, 1.0, 1.0],
            optimal_value=0.0,
            metadata={"condition_number": "nonlinear"},
        )

    def _value(self, x: list[object]) -> object:
        total = 0
        for i in range(self.dimension - 1):
            left = x[i]
            right = x[i + 1]
            total = total + 100.0 * (right - left * left) * (right - left * left) + (1.0 - left) * (1.0 - left)
        return total

    def _gradient(self, x: list[object]) -> list[object]:
        x0, x1, x2 = x
        return [
            -400.0 * x0 * (x1 - x0 * x0) + 2.0 * (x0 - 1.0),
            200.0 * (x1 - x0 * x0) - 400.0 * x1 * (x2 - x1 * x1) + 2.0 * (x1 - 1.0),
            200.0 * (x2 - x1 * x1),
        ]

    def _hessian(self, x: list[object]) -> list[list[object]]:
        x0, x1, x2 = [float(v) for v in x]
        return [
            [1200.0 * x0 * x0 - 400.0 * x1 + 2.0, -400.0 * x0, 0.0],
            [-400.0 * x0, 1200.0 * x1 * x1 - 400.0 * x2 + 202.0, -400.0 * x1],
            [0.0, -400.0 * x1, 200.0],
        ]
