import unittest
from fractions import Fraction

from src.constructive_number import ConstructiveNumber


class ConstructiveNumberTest(unittest.TestCase):
    def test_from_real_and_resolve(self) -> None:
        number = ConstructiveNumber.from_real(1.5, 0.25)
        self.assertEqual(number.a, Fraction(5, 4))
        self.assertEqual(number.b, Fraction(7, 4))
        self.assertAlmostEqual(number.resolve(0.5), 1.5)

    def test_arithmetic(self) -> None:
        left = ConstructiveNumber.from_bounds(1, 2)
        right = ConstructiveNumber.from_bounds(3, 4)
        self.assertEqual(left + right, ConstructiveNumber.from_bounds(4, 6))
        self.assertEqual(right - left, ConstructiveNumber.from_bounds(1, 3))
        self.assertEqual(left * right, ConstructiveNumber.from_bounds(3, 8))
        self.assertEqual(right / 2, ConstructiveNumber.from_bounds(Fraction(3, 2), 2))

    def test_comparison_uses_midpoint(self) -> None:
        left = ConstructiveNumber.from_bounds(0, 2)
        right = ConstructiveNumber.from_bounds(3, 5)
        self.assertLess(left, right)


if __name__ == "__main__":
    unittest.main()
