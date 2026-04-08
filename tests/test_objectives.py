import unittest

from src.objectives import GoodConditionedQuadratic, PoorConditionedQuadratic, Rosenbrock3D


class ObjectiveTest(unittest.TestCase):
    def test_good_quadratic_has_zero_gradient_at_optimum(self) -> None:
        objective = GoodConditionedQuadratic()
        gradient = objective.gradient(objective.optimum_point)
        self.assertTrue(all(abs(float(value)) < 1e-12 for value in gradient))

    def test_poor_quadratic_condition_number(self) -> None:
        objective = PoorConditionedQuadratic()
        self.assertEqual(objective.metadata["condition_number"], 100.0)

    def test_rosenbrock_zero_at_optimum(self) -> None:
        objective = Rosenbrock3D()
        self.assertAlmostEqual(float(objective.value([1.0, 1.0, 1.0])), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
