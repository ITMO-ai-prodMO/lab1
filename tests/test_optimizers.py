import unittest

from src.constructive_number import ConstructiveNumber
from src.objectives import GoodConditionedQuadratic, Rosenbrock3D
from src.optimizers import gradient_descent, nelder_mead, newton_method


class OptimizerTest(unittest.TestCase):
    def test_gradient_descent_converges_on_quadratic(self) -> None:
        objective = GoodConditionedQuadratic()
        start = [ConstructiveNumber.from_real(value, 1e-6) for value in [-3.0, 3.5, -2.5, 5.0, 1.0, -4.0]]
        result = gradient_descent(objective, start, learning_rate=0.5, max_iter=200)
        self.assertLess(result.resolved_value, 1e-8)

    def test_nelder_mead_reduces_value(self) -> None:
        objective = GoodConditionedQuadratic()
        start = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        baseline = float(objective.value(start))
        objective.reset_counters()
        result = nelder_mead(objective, start, initial_step=0.5, max_iter=150)
        self.assertLess(result.resolved_value, baseline)

    def test_newton_converges_on_rosenbrock(self) -> None:
        objective = Rosenbrock3D()
        result = newton_method(objective, [-1.2, 1.0, 0.8], max_iter=40, damping=1.0)
        self.assertLess(result.resolved_value, 1e-6)


if __name__ == "__main__":
    unittest.main()
