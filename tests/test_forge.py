import json
import math
import tempfile
import unittest
from pathlib import Path

from electronics_ai.factory import forge, forge_oshw, forge_procedural as fp
from electronics_ai.factory.forge_solvers import (GROUND, Element, ac_solve, bjt_currents, dc_solve, ngspice_command,
                                                  rc_transient, VT_27C)

NGSPICE = Path(ngspice_command()[-1]).is_file()


class SolverTests(unittest.TestCase):
    def test_divider_with_current_source(self):
        el = [Element("V1", "V", ("a", GROUND), 10.0), Element("R1", "R", ("a", "b"), 1000.0),
              Element("R2", "R", ("b", GROUND), 1000.0), Element("I1", "I", (GROUND, "b"), 1e-3)]
        self.assertAlmostEqual(dc_solve(el)["b"], 5.5, places=9)

    def test_diode_matches_shockley(self):
        el = [Element("V1", "V", ("a", GROUND), 5.0), Element("R1", "R", ("a", "d"), 1000.0),
              Element("D1", "D", ("d", GROUND), 0.0, (("IS", 1e-14), ("N", 1.0)))]
        vd = dc_solve(el)["d"]
        diode = 1e-14 * math.expm1(vd / VT_27C) + 1e-12 * vd
        self.assertAlmostEqual((5.0 - vd) / 1000.0, diode, delta=1e-12)

    def test_bjt_kcl(self):
        el = [Element("VCC", "V", ("vcc", GROUND), 12.0), Element("Q1", "Q", ("c", "b", "e"), 0.0, (("IS", 1e-15), ("BF", 100.0))),
              Element("RC", "R", ("vcc", "c"), 2200.0), Element("R1", "R", ("vcc", "b"), 47e3),
              Element("R2", "R", ("b", GROUND), 10e3), Element("RE", "R", ("e", GROUND), 470.0)]
        v = dc_solve(el)
        ic, ib = bjt_currents(v["b"] - v["e"], v["b"] - v["c"], 1e-15, 100.0)
        self.assertAlmostEqual((12 - v["c"]) / 2200, ic, delta=1e-9)
        self.assertAlmostEqual(v["e"] / 470, ic + ib, delta=1e-9)

    def test_rc_lowpass_corner(self):
        r, c = 1e3, 1e-7
        el = [Element("V1", "V", ("a", GROUND), 0.0, (("AC", 1.0),)), Element("R1", "R", ("a", "b"), r),
              Element("C1", "C", ("b", GROUND), c)]
        h = ac_solve(el, 1 / (2 * math.pi * r * c))["b"]
        self.assertAlmostEqual(20 * math.log10(abs(h)), -3.0103, places=4)

    def test_rc_step(self):
        el = [Element("V1", "V", ("a", GROUND), 1.0), Element("R1", "R", ("a", "b"), 1e3),
              Element("C1", "C", ("b", GROUND), 1e-6)]
        v, tau, final = rc_transient(el, 1e-3)
        self.assertAlmostEqual(tau, 1e-3)
        self.assertAlmostEqual(v["b"], 1 - math.exp(-1), places=12)


class ProceduralTests(unittest.TestCase):
    def test_generation_is_deterministic_and_unique(self):
        for kind in ("dc", "fault", "ac", "rc", "thermal"):
            first, _ = fp.generate(kind, 12)
            second, _ = fp.generate(kind, 12)
            self.assertEqual([c.prompt for c, _ in first], [c.prompt for c, _ in second])
            self.assertEqual(len({c.signature for c, _ in first}), len(first))

    def test_format(self):
        self.assertEqual(fp.fmt(4700, "Ω", "pt"), "4,7 kΩ")
        self.assertEqual(fp.fmt(2.5e-6, "A"), "2.5 µA")
        self.assertEqual(fp.fmt(25, "°C"), "25 °C")

    @unittest.skipUnless(NGSPICE, "ngspice not available")
    def test_realize_against_ngspice(self):
        cases, _ = fp.generate("dc", 3)
        for case, identifier in cases:
            row, reason = fp.realize((case, identifier))
            self.assertIsNone(reason)
            self.assertTrue(all(m["passed"] for m in row["evidence"][0]["metrics"]))


class ValidatorTests(unittest.TestCase):
    def row(self):
        case, identifier = fp.generate("dc", 1)[0][0]
        metrics = [{"metric": k, "python": v, "ngspice": v, "rel_tol": r, "abs_tol": a, "passed": True}
                   for k, v, r, a in case.checks]
        netlist = fp.build_deck(case)
        import hashlib
        from electronics_ai.factory.examples import ORIGINAL, kickoff
        row = kickoff(identifier, case.domain, case.lang, case.level, "calculation", case.prompt, case.answer, [ORIGINAL], "f")
        row.update(subdomain="x", assumptions=["a"], license=fp.LICENSE, validation_method="forge-python-solver-vs-ngspice",
                   evidence=[{"netlist": netlist, "netlist_sha256": hashlib.sha256(netlist.encode()).hexdigest(), "metrics": metrics}])
        return row

    def test_accepts_consistent_evidence(self):
        record, *_, error = forge.validate_candidate(self.row())
        self.assertIsNone(error)
        self.assertIsNotNone(record)

    def test_rejects_disagreement_and_unapproved_source(self):
        bad = self.row()
        bad["evidence"][0]["metrics"][0]["ngspice"] += 1.0
        self.assertIsNotNone(forge.validate_candidate(bad)[-1])
        foreign = self.row()
        foreign["sources"] = ["oshw-unknown"]
        forge.init_validator([])
        self.assertIn("Provenance", forge.validate_candidate(foreign)[-1])


class OshwTests(unittest.TestCase):
    NET = """(export (version "E") (components (comp (ref "U1") (value "LDO") (footprint "SOT-23-5")
      (libsource (lib "x") (part "LDO") (description "d"))) (comp (ref "C1") (value "1u") (footprint "0402")))
      (nets (net (code "1") (name "/VBUS") (node (ref "U1") (pin "1") (pinfunction "VIN") (pintype "power_in"))
      (node (ref "C1") (pin "1") (pintype "passive"))) (net (code "2") (name "GND") (node (ref "U1") (pin "2"))
      (node (ref "C1") (pin "2"))) (net (code "3") (name "Net-(U1-EN)") (node (ref "U1") (pin "3")))))"""

    def test_netlist_and_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "x.net").write_text(self.NET)
            (root / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n")
            comps, nets = forge_oshw.parse_netlist(root / "x.net")
            self.assertEqual(comps["U1"]["footprint"], "SOT-23-5")
            self.assertEqual(forge_oshw.detect_license(root)[0], "Apache-2.0")
            source = {"id": "oshw-test", "repo": "https://example.invalid/o/r"}
            receipt = {"spdx": "Apache-2.0", "commit": "a" * 40, "crosscheck_ref_value_agreement": 1.0}
            rows, _ = forge_oshw.candidates_for(source, "a" * 40, "Apache-2.0", root / "board.kicad_sch", comps, nets, receipt, 0)
            texts = [r["messages"][1]["content"] for r in rows]
            self.assertTrue(any("U1" in t and "C1" in t and "Apache-2.0" in t for t in texts))
            self.assertFalse(any("Net-(" in r["messages"][0]["content"] for r in rows))
            forge.init_validator(["oshw-test"])
            self.assertIsNone(forge.validate_candidate(json.loads(json.dumps(rows[0])))[-1])
            forge.init_validator([])


if __name__ == "__main__":
    unittest.main()
