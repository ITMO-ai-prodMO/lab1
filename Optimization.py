import numpy as np

from ConstructiveNumber import ConstructiveNumber


class GradientDescent:

    @staticmethod
    def make_constructive_vector(x, eps):

        return [
            ConstructiveNumber(
                value - eps,
                value + eps
            )
            for value in x
        ]

    @staticmethod
    def numerical_gradient(
            func,
            x,
            eps,
            h=1e-6):

        grad = np.zeros(len(x))

        for i in range(len(x)):

            x_plus = x.copy()
            x_minus = x.copy()

            x_plus[i] += h
            x_minus[i] -= h

            f_plus = func(
                GradientDescent.make_constructive_vector(
                    x_plus,
                    eps
                )
            ).center

            f_minus = func(
                GradientDescent.make_constructive_vector(
                    x_minus,
                    eps
                )
            ).center

            grad[i] = (
                f_plus - f_minus
            ) / (2 * h)

        return grad

    @staticmethod
    def optimize(
            func,
            start,
            lr=0.01,
            iterations=500,
            tolerance=1e-8,
            eps=1e-4):

        x = np.array(start, dtype=float)

        history = [x.copy()]
        values = []
        epsilon_history = []

        calls = 0

        result = func(
            GradientDescent.make_constructive_vector(
                x,
                eps
            )
        )

        current_value = result.center

        epsilon_history.append(
            result.radius
        )

        for _ in range(iterations):

            grad = GradientDescent.numerical_gradient(
                func,
                x,
                eps
            )

            calls += 2 * len(x)

            grad_norm = np.linalg.norm(grad)

            if grad_norm < tolerance:
                break

            x_new = x - lr * grad

            result = func(
                GradientDescent.make_constructive_vector(
                    x_new,
                    eps
                )
            )

            new_value = result.center

            calls += 1

            x = x_new
            current_value = new_value

            history.append(
                x.copy()
            )

            values.append(
                current_value
            )

            epsilon_history.append(
                result.radius
            )

        return {
            "point": x,
            "value": current_value,
            "history": np.array(history),
            "values": values,
            "calls": calls,
            "epsilon_history": epsilon_history
        }


class RandomSearch:

    @staticmethod
    def make_constructive_vector(
            x,
            eps):

        return [
            ConstructiveNumber(
                value - eps,
                value + eps
            )
            for value in x
        ]

    @staticmethod
    def optimize(
            func,
            start,
            step=0.5,
            iterations=1000,
            eps=1e-4):

        x = np.array(start, dtype=float)

        result = func(
            RandomSearch.make_constructive_vector(
                x,
                eps
            )
        )

        best_value = result.center

        history = [x.copy()]
        values = [best_value]

        epsilon_history = [
            result.radius
        ]

        calls = 1

        for _ in range(iterations):

            candidate = (
                x +
                np.random.uniform(
                    -step,
                    step,
                    len(x)
                )
            )

            result = func(
                RandomSearch.make_constructive_vector(
                    candidate,
                    eps
                )
            )

            candidate_value = result.center

            calls += 1

            if candidate_value < best_value:

                x = candidate
                best_value = candidate_value

            history.append(
                x.copy()
            )

            values.append(
                best_value
            )

            epsilon_history.append(
                result.radius
            )

        return {
            "point": x,
            "value": best_value,
            "history": np.array(history),
            "values": values,
            "calls": calls,
            "epsilon_history": epsilon_history
        }