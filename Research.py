import numpy as np

from ConstructiveNumber import ConstructiveNumber
from BlackBoxes import QuadraticGood
from Optimization import GradientDescent


def run_epsilon_experiment(
        eps,
        iterations=100):

    start = [5, 5, 5, 5, 5, 5]

    epsilon_history = []

    x = np.array(start, dtype=float)

    lr = 0.05

    for _ in range(iterations):

        grad = GradientDescent.numerical_gradient(
            QuadraticGood.func,
            x,
            eps
        )

        x = x - lr * grad

        interval_points = [
            ConstructiveNumber(
                value - eps,
                value + eps
            )
            for value in x
        ]


        result = QuadraticGood.func(
            interval_points
        )

        epsilon_history.append(
            result.radius
        )

    return epsilon_history