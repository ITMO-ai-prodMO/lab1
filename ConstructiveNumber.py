class ConstructiveNumber:
    """
    Конструктивное число в виде интервала [a, b].
    Истинное значение находится внутри интервала.
    """

    def __init__(self, a, b=None):

        if b is not None:

            self.a = float(a)
            self.b = float(b)

        else:

            x, eps = a

            self.a = float(x - eps)
            self.b = float(x + eps)

        if self.a > self.b:
            self.a, self.b = self.b, self.a

    @property
    def center(self):
        return (self.a + self.b) / 2

    @property
    def radius(self):
        return (self.b - self.a) / 2

    def value(self, alpha=0.5):
        return self.a + alpha * (self.b - self.a)

    def epsilon(self):
        return self.b - self.a


    def __add__(self, other):

        if isinstance(other, ConstructiveNumber):

            return ConstructiveNumber(
                self.a + other.a,
                self.b + other.b
            )

        return ConstructiveNumber(
            self.a + other,
            self.b + other
        )

    def __sub__(self, other):

        if isinstance(other, ConstructiveNumber):

            return ConstructiveNumber(
                self.a - other.b,
                self.b - other.a
            )

        return ConstructiveNumber(
            self.a - other,
            self.b - other
        )

    def __mul__(self, other):

        if isinstance(other, ConstructiveNumber):

            values = [
                self.a * other.a,
                self.a * other.b,
                self.b * other.a,
                self.b * other.b
            ]

            return ConstructiveNumber(
                min(values),
                max(values)
            )

        values = [
            self.a * other,
            self.b * other
        ]

        return ConstructiveNumber(
            min(values),
            max(values)
        )

    def __truediv__(self, other):

        if isinstance(other, ConstructiveNumber):

            if other.a <= 0 <= other.b:
                raise ZeroDivisionError(
                    "Интервал содержит ноль"
                )

            values = [
                self.a / other.a,
                self.a / other.b,
                self.b / other.a,
                self.b / other.b
            ]

            return ConstructiveNumber(
                min(values),
                max(values)
            )

        if other == 0:
            raise ZeroDivisionError()

        values = [
            self.a / other,
            self.b / other
        ]

        return ConstructiveNumber(
            min(values),
            max(values)
        )


    def __lt__(self, other):

        if isinstance(other, ConstructiveNumber):
            return self.center < other.center

        return self.center < other

    def __gt__(self, other):

        if isinstance(other, ConstructiveNumber):
            return self.center > other.center

        return self.center > other

    def __eq__(self, other):

        if not isinstance(other, ConstructiveNumber):
            return False

        return (
            self.a == other.a
            and
            self.b == other.b
        )


    def __str__(self):
        return f"[{self.a}, {self.b}]"

    def __repr__(self):
        return self.__str__()