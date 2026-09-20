from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Union

Number = Union[int, float, Fraction, "ConstructiveNumber"]


def _q(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("value must be finite")
        return Fraction(str(x))
    return Fraction(x)


@dataclass(frozen=True)
class ConstructiveNumber:
    """Конструктивное число в виде рационального интервала [a, b]."""

    a: Fraction
    b: Fraction

    def __post_init__(self):
        if self.a > self.b:
            raise ValueError("need a <= b")

    @classmethod
    def from_x_eps(cls, x: float, eps: float) -> "ConstructiveNumber":
        if eps < 0:
            raise ValueError("epsilon must be non-negative")
        return cls(_q(x - eps), _q(x + eps))

    @classmethod
    def from_pair(cls, a, b) -> "ConstructiveNumber":
        return cls(_q(a), _q(b))

    @property
    def epsilon(self) -> float:
        return float((self.b - self.a) / 2)

    @property
    def midpoint(self) -> float:
        return float((self.a + self.b) / 2)

    def value(self, alpha: float = 0.5) -> float:
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        return float(self.a + (self.b - self.a) * _q(alpha))

    def __repr__(self):
        return f"CN([{float(self.a):.6g}, {float(self.b):.6g}], eps={self.epsilon:.3e})"

    @staticmethod
    def _coerce(x) -> "ConstructiveNumber":
        if isinstance(x, ConstructiveNumber):
            return x
        q = _q(x)
        return ConstructiveNumber(q, q)

    def __add__(self, other):
        o = self._coerce(other)
        return ConstructiveNumber(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return ConstructiveNumber(-self.b, -self.a)

    def __sub__(self, other):
        return self + (-self._coerce(other))

    def __rsub__(self, other):
        return self._coerce(other) - self

    def __mul__(self, other):
        o = self._coerce(other)
        values = (self.a * o.a, self.a * o.b, self.b * o.a, self.b * o.b)
        return ConstructiveNumber(min(values), max(values))

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self._coerce(other)
        if o.a <= 0 <= o.b:
            raise ZeroDivisionError("divisor interval contains zero")
        values = (self.a / o.a, self.a / o.b, self.b / o.a, self.b / o.b)
        return ConstructiveNumber(min(values), max(values))

    def __rtruediv__(self, other):
        return self._coerce(other) / self

    def __lt__(self, other):
        o = self._coerce(other)
        return self.b < o.a

    def __le__(self, other):
        o = self._coerce(other)
        return self.b <= o.a

    def __gt__(self, other):
        o = self._coerce(other)
        return self.a > o.b

    def __ge__(self, other):
        o = self._coerce(other)
        return self.a >= o.b

    def __eq__(self, other):
        return isinstance(other, ConstructiveNumber) and self.a == other.a and self.b == other.b

    def __float__(self):
        return self.midpoint


def cn_sqrt(x):
    x = ConstructiveNumber._coerce(x)
    if x.a < 0:
        raise ValueError("sqrt interval contains negative values")
    return ConstructiveNumber(_q(math.sqrt(float(x.a))), _q(math.sqrt(float(x.b))))
