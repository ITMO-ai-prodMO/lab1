
import sys
from pathlib import Path
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / 'src'
sys.path.insert(0, str(SRC_DIR))

from constructive_number import ConstructiveNumber
from functions import get_default_functions
from optimizers import gradient_descent, nelder_mead, newton_method


class ConstructiveNumberTests(unittest.TestCase):
    def test_create_from_real_and_alpha_value(self):
        x = ConstructiveNumber.from_real(2.0, 0.5)
        self.assertAlmostEqual(x.value(0.0), 1.5)
        self.assertAlmostEqual(x.value(1.0), 2.5)
        self.assertAlmostEqual(x.value(0.5), 2.0)

    def test_arithmetic(self):
        x = ConstructiveNumber.from_bounds(1, 2)
        y = ConstructiveNumber.from_bounds(3, 4)

        self.assertEqual((x + y).a, 4)
        self.assertEqual((x + y).b, 6)

        diff = y - x
        self.assertEqual(diff.a, 1)
        self.assertEqual(diff.b, 3)

        prod = x * y
        self.assertEqual(prod.a, 3)
        self.assertEqual(prod.b, 8)

        quot = y / x
        self.assertAlmostEqual(float(quot.a), 1.5)
        self.assertAlmostEqual(float(quot.b), 4.0)


class OptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        functions = {f.name: f for f in get_default_functions()}
        cls.quad_good = functions["Quadratic-6D-good"]
        cls.quad_bad = functions["Quadratic-4D-bad"]
        cls.rosen = functions["Rosenbrock-3D"]

    def test_gradient_descent_good_quadratic(self):
        x0 = np.array([4.0, -4.0, 2.0, 0.0, 0.0, 5.0])
        result = gradient_descent(self.quad_good, x0, learning_rate=1.0, epsilon=0.0, max_iter=50)
        self.assertLess(result.distance_to_optimum, 1e-6)
        self.assertLess(result.final_value, 1e-8)

    def test_newton_solves_quadratic_in_one_step(self):
        x0 = np.array([3.0, -3.0, 1.0, 4.0])
        result = newton_method(self.quad_bad, x0, epsilon=0.0, max_iter=5)
        self.assertEqual(result.iterations, 1)
        self.assertLess(result.distance_to_optimum, 1e-10)

    def test_newton_rosenbrock(self):
        x0 = np.array([-1.2, 1.0, 0.8])
        result = newton_method(self.rosen, x0, epsilon=0.0, max_iter=80)
        self.assertLess(result.distance_to_optimum, 1e-6)

    def test_nelder_mead_reduces_rosenbrock_value(self):
        x0 = np.array([-1.2, 1.0, 0.8])
        initial_value = float(self.rosen.value(x0))
        result = nelder_mead(self.rosen, x0, epsilon=0.0, step=0.5, max_iter=100)
        self.assertLess(result.final_value, initial_value)


if __name__ == "__main__":
    unittest.main()
