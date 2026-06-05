from fractions import Fraction


def _to_fraction(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, float):
        return Fraction(str(value))
    return Fraction(value)


class ConstructiveNumber:
    def __init__(self, a, b):
        left = _to_fraction(a)
        right = _to_fraction(b)
        self.a = min(left, right)
        self.b = max(left, right)

    @classmethod
    def from_real(cls, x, eps):
        center = _to_fraction(x)
        eps = abs(_to_fraction(eps))
        return cls(center - eps, center + eps)

    @classmethod
    def exact(cls, x):
        return cls(x, x)

    @staticmethod
    def coerce(value):
        if isinstance(value, ConstructiveNumber):
            return value
        return ConstructiveNumber.exact(value)

    @property
    def width(self):
        return self.b - self.a

    def value(self, alpha=0.5):
        alpha = _to_fraction(alpha)
        return float((1 - alpha) * self.a + alpha * self.b)

    def __float__(self):
        return self.value()

    def __add__(self, other):
        other = ConstructiveNumber.coerce(other)
        return ConstructiveNumber(self.a + other.a, self.b + other.b)

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        other = ConstructiveNumber.coerce(other)
        return ConstructiveNumber(self.a - other.b, self.b - other.a)

    def __rsub__(self, other):
        other = ConstructiveNumber.coerce(other)
        return other - self

    def __neg__(self):
        return ConstructiveNumber(-self.b, -self.a)

    def __mul__(self, other):
        other = ConstructiveNumber.coerce(other)
        values = [self.a * other.a, self.a * other.b, self.b * other.a, self.b * other.b]
        return ConstructiveNumber(min(values), max(values))

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = ConstructiveNumber.coerce(other)
        if other.a <= 0 <= other.b:
            raise ZeroDivisionError
        values = [self.a / other.a, self.a / other.b, self.b / other.a, self.b / other.b]
        return ConstructiveNumber(min(values), max(values))

    def __rtruediv__(self, other):
        other = ConstructiveNumber.coerce(other)
        return other / self

    def __pow__(self, power):
        if power == 0:
            return ConstructiveNumber.exact(1)
        result = self
        for _ in range(power - 1):
            result = result * self
        return result

    def __eq__(self, other):
        other = ConstructiveNumber.coerce(other)
        return self.a == other.a and self.b == other.b

    def __lt__(self, other):
        other = ConstructiveNumber.coerce(other)
        return self.b < other.a

    def __le__(self, other):
        other = ConstructiveNumber.coerce(other)
        return self.b <= other.a or self == other

    def __gt__(self, other):
        other = ConstructiveNumber.coerce(other)
        return self.a > other.b

    def __ge__(self, other):
        other = ConstructiveNumber.coerce(other)
        return self.a >= other.b or self == other
