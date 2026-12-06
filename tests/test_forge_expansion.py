import json
import random
import unittest
from pathlib import Path

from electronics_ai.factory import forge, forge_expansion as fx
from electronics_ai.factory.forge_solvers import ngspice_command

NGSPICE = Path(ngspice_command()[-1]).is_file()
OFFLINE = ("logic", "fsm", "regmap", "bitops", "route", "toolreg", "toolroute")


class ExpansionTests(unittest.TestCase):
    def rows(self, kind, n=6):
        out = []
        for i in range(n * 8):
            row, _ = fx.attempt((kind, 7, i))
            if row:
                out.append(row)
            if len(out) == n:
                break
        return out

    def test_offline_families_validate(self):
        for kind in OFFLINE:
            rows = self.rows(kind)
            self.assertTrue(rows, kind)
            for row in rows:
                self.assertIsNone(forge.validate_candidate(json.loads(json.dumps(row)))[-1], kind)

    def test_deterministic(self):
        self.assertEqual(fx.attempt(("regmap", 1, 3)), fx.attempt(("regmap", 1, 3)))

    def test_register_encoders_and_range(self):
        fields = [("EN", 0, 1), ("MODE", 2, 3), ("PRESC", 8, 4)]
        values = {"EN": 1, "MODE": 5, "PRESC": 9}
        self.assertEqual(fx.encode_shift(fields, values), 0x915)
        self.assertEqual(fx.encode_bits(fields, values), 0x915)
        with self.assertRaises(ValueError):
            fx.encode_shift(fields, {**values, "MODE": 8})

    def test_routers_agree(self):
        grid = [[list("ooo"), list("xxo"), list("ooo")], [list("ooo"), list("ooo"), list("ooo")]]
        self.assertEqual(fx.route_dijkstra(grid, (0, 0), (2, 0), 3), tuple(fx.route_relax(grid, (0, 0), (2, 0), 3)))
        self.assertEqual(fx.route_dijkstra(grid, (0, 0), (2, 0), 3), (5, 1))  # via (3) + 2 steps beats 6-step detour

    def test_tool_failure_is_reported(self):
        rows = [r for r in self.rows("toolreg", 30) if '"error"' in r["messages"][2]["content"]]
        self.assertTrue(rows)
        self.assertTrue(any(w in rows[0]["expected_answer"] for w in ("Nothing was written", "Nada foi escrito")))

    @unittest.skipUnless(NGSPICE, "ngspice not available")
    def test_simulated_families(self):
        for kind in ("pdn", "pdnd", "toolspice"):
            for row in self.rows(kind, 3):
                self.assertIsNone(forge.validate_candidate(json.loads(json.dumps(row)))[-1], kind)


if __name__ == "__main__":
    unittest.main()
