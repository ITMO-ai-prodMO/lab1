from ConstructiveNumber import ConstructiveNumber
from BlackBoxes import (
    QuadraticGood,
    QuadraticBad,
    Rosenbrock
)

x_good = [
    ConstructiveNumber(1, 1),
    ConstructiveNumber(2, 2),
    ConstructiveNumber(3, 3),
    ConstructiveNumber(4, 4),
    ConstructiveNumber(5, 5),
    ConstructiveNumber(6, 6)
]

x_bad = [
    ConstructiveNumber(1, 1),
    ConstructiveNumber(2, 2),
    ConstructiveNumber(3, 3),
    ConstructiveNumber(4, 4)
]

x_rosen = [
    ConstructiveNumber(1, 1),
    ConstructiveNumber(1, 1),
    ConstructiveNumber(1, 1)
]

print(
    QuadraticGood.func(x_good)
)

print(
    QuadraticBad.func(x_bad)
)

print(
    Rosenbrock.func(x_rosen)
)