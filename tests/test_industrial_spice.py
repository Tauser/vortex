import unittest

from electronics_ai.factory.industrial_spice import Check, compare, divider, rlc, rl


class IndustrialSpiceTests(unittest.TestCase):
    def test_fixture_families_and_scope(self):
        runs = divider() + rlc() + rl()
        self.assertEqual(len(runs), 40)
        self.assertEqual(len({fixture.id for fixture in runs}), len(runs))
        self.assertEqual(sum(len(fixture.checks) for fixture in runs), 80)
        self.assertEqual({fixture.analysis for fixture in runs}, {"DC_OP", "AC", "TRAN"})
        for fixture in runs:
            self.assertTrue(fixture.netlist.endswith(".end\n"))
            self.assertNotIn(".include", fixture.netlist.casefold())

    def test_fault_directions_in_independent_reference(self):
        operating_points = {fixture.scenario: fixture.checks[0].expected for fixture in divider()}
        self.assertLess(operating_points["load-nearly-shorted"], operating_points["nominal"])
        self.assertGreater(operating_points["load-disconnected"], operating_points["nominal"])
        self.assertGreater(operating_points["lower-resistor-open"], operating_points["nominal"])

    def test_absent_and_invalid_metrics_fail(self):
        check = Check("test_metric", 1e-6, "A", 1e-4, 1e-12)
        self.assertTrue(compare("test_metric = 1.00001e-6", check)["passed"])
        self.assertFalse(compare("unexpected = 1e-6", check)["passed"])
        self.assertFalse(compare("test_metric = 9e999", check)["passed"])
        self.assertIsNone(compare("test_metric = 9e999", check)["simulated"])


if __name__ == "__main__":
    unittest.main()

