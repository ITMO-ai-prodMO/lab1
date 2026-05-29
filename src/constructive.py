from fractions import Fraction


class ConstructiveNumber:
    def __init__(self, a, b):
        self.a = Fraction(a).limit_denominator(10**9)
        self.b = Fraction(b).limit_denominator(10**9)

    @classmethod
    def from_real(cls, x, eps):
        a = x - eps
        b = x + eps
        return cls(a, b)

    def get(self, alpha=0.5):
        return float(self.a + alpha * (self.b - self.a))

    def eps(self):
        return float((self.b - self.a) / 2)

    def __add__(self, other):
        if isinstance(other, ConstructiveNumber):
            return ConstructiveNumber(self.a + other.a, self.b + other.b)
        other = Fraction(other).limit_denominator(10**9)
        return ConstructiveNumber(self.a + other, self.b + other)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, ConstructiveNumber):
            return ConstructiveNumber(self.a - other.b, self.b - other.a)
        other = Fraction(other).limit_denominator(10**9)
        return ConstructiveNumber(self.a - other, self.b - other)

    def __rsub__(self, other):
        other = Fraction(other).limit_denominator(10**9)
        return ConstructiveNumber(other - self.b, other - self.a)

    def __mul__(self, other):
        if isinstance(other, ConstructiveNumber):
            # берём min/max всех четырёх произведений концов
            ps = [self.a * other.a, self.a * other.b,
                  self.b * other.a, self.b * other.b]
            return ConstructiveNumber(min(ps), max(ps))
        other = Fraction(other).limit_denominator(10**9)
        if other >= 0:
            return ConstructiveNumber(self.a * other, self.b * other)
        return ConstructiveNumber(self.b * other, self.a * other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, ConstructiveNumber):
            if other.a <= 0 <= other.b:
                raise ValueError("division by interval containing zero")
            quotients = [self.a / other.a, self.a / other.b,
                         self.b / other.a, self.b / other.b]
            return ConstructiveNumber(min(quotients), max(quotients))
        other = Fraction(other).limit_denominator(10**9)
        if other == 0:
            raise ValueError("division by zero")
        if other > 0:
            return ConstructiveNumber(self.a / other, self.b / other)
        return ConstructiveNumber(self.b / other, self.a / other)

    def __rtruediv__(self, other):
        if self.a <= 0 <= self.b:
            raise ValueError("division by interval containing zero")
        other = Fraction(other).limit_denominator(10**9)
        return ConstructiveNumber(other / self.b, other / self.a)

    def __eq__(self, other):
        if isinstance(other, ConstructiveNumber):
            return self.a == other.a and self.b == other.b
        return False

    def __lt__(self, other):
        if isinstance(other, ConstructiveNumber):
            return self.b < other.a
        return self.b < other

    def __le__(self, other):
        if isinstance(other, ConstructiveNumber):
            return self.b <= other.a
        return self.b <= other

    def __gt__(self, other):
        if isinstance(other, ConstructiveNumber):
            return self.a > other.b
        return self.a > other

    def __ge__(self, other):
        if isinstance(other, ConstructiveNumber):
            return self.a >= other.b
        return self.a >= other

    def __neg__(self):
        return ConstructiveNumber(-self.b, -self.a)

    def __abs__(self):
        if self.a >= 0:
            return ConstructiveNumber(self.a, self.b)
        if self.b <= 0:
            return ConstructiveNumber(-self.b, -self.a)
        return ConstructiveNumber(Fraction(0), max(-self.a, self.b))

    def __repr__(self):
        return f"CN([{float(self.a):.6g}, {float(self.b):.6g}], eps={self.eps():.3e})"

    def __float__(self):
        return self.get(0.5)

    def __pow__(self, n):
        if n == 2:
            return self * self
        result = ConstructiveNumber(1, 1)
        for _ in range(n):
            result = result * self
        return result
