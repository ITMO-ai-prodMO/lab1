from ConstructiveNumber import ConstructiveNumber


class QuadraticGood:
    """
    Хорошо обусловленная квадратичная функция.
    Минимум в точке (0,0,0,0,0,0).
    """

    @staticmethod
    def func(x):
        result = ConstructiveNumber(0, 0)

        for xi in x:
            result = result + xi * xi

        return result

    @staticmethod
    def name():
        return "Quadratic Good"


class QuadraticBad:
    """
    Плохо обусловленная квадратичная функция.
    Число обусловленности примерно 100.
    """

    @staticmethod
    def func(x):

        return (
            ConstructiveNumber(100, 100) * x[0] * x[0]
            + x[1] * x[1]
            + x[2] * x[2]
            + x[3] * x[3]
        )

    @staticmethod
    def name():
        return "Quadratic Bad"


class Rosenbrock:
    """
    Трёхмерная функция Розенброка.
    Минимум в точке (1,1,1).
    """

    @staticmethod
    def func(x):

        term1 = (
            ConstructiveNumber(100, 100)
            * (x[1] - x[0] * x[0])
            * (x[1] - x[0] * x[0])
        )

        term2 = (
            ConstructiveNumber(1, 1) - x[0]
        ) * (
            ConstructiveNumber(1, 1) - x[0]
        )

        term3 = (
            ConstructiveNumber(100, 100)
            * (x[2] - x[1] * x[1])
            * (x[2] - x[1] * x[1])
        )

        term4 = (
            ConstructiveNumber(1, 1) - x[1]
        ) * (
            ConstructiveNumber(1, 1) - x[1]
        )

        return term1 + term2 + term3 + term4

    @staticmethod
    def name():
        return "Rosenbrock"