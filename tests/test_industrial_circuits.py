import unittest
from collections import Counter
from fractions import Fraction

from electronics_ai.factory.examples import Example, numerical
from electronics_ai.factory.industrial_circuits import Branch, candidates, solve


class IndustrialCircuitsTests(unittest.TestCase):
    def test_voltage_division_exact(self):
        volts, flows, _, heat = solve(
            [Branch("R1", "s", "a", 1000), Branch("R2", "a", "g", 2000)],
            {"s": 9, "g": 0},
        )
        self.assertEqual(volts["a"], 6)
        self.assertEqual(flows["R1"], Fraction(3, 1000))
        self.assertEqual(heat, Fraction(27, 1000))

    def test_tier_validates_every_formula_and_topology(self):
        counts = Counter()
        for raw in candidates(1):
            row = raw if "messages" in raw else numerical(raw)
            example = Example.model_validate(row)
            counts[example.domain] += 1
        self.assertGreaterEqual(sum(counts.values()), 350)
        self.assertGreaterEqual(counts["potencia"], 50)

    def test_more_unique_circuits_in_tier_two(self):
        first = {row["id"] for row in candidates(1)}
        second = {row["id"] for row in candidates(2)}
        self.assertGreater(len(second), len(first))
        self.assertTrue(first.issubset(second))


if __name__ == "__main__":
    unittest.main()
