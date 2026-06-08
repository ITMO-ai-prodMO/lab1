from BlackBoxes import QuadraticGood
from Optimization import (
    GradientDescent,
    RandomSearch
)

start = [5, 5, 5, 5, 5, 5]

gd = GradientDescent.optimize(
    QuadraticGood.func,
    start,
    lr=0.05,
    iterations=200
)

rs = RandomSearch.optimize(
    QuadraticGood.func,
    start,
    step=1,
    iterations=2000
)

print()

print("Gradient Descent")
print(gd["point"])
print(gd["value"])

print()

print("Random Search")
print(rs["point"])
print(rs["value"])