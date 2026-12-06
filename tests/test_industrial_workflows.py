import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from electronics_ai.factory.industrial_workflows import BENCHES, VirtualBench, candidates, measure_flow


class WorkflowGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(candidates(1))

    def test_coverage(self):
        self.assertEqual(len(self.rows), 384)
        self.assertEqual(len({row["id"] for row in self.rows}), len(self.rows))
        self.assertEqual(len({row["industrial_signature"] for row in self.rows}), len(self.rows))
        self.assertSetEqual({row["language"] for row in self.rows}, {"en", "pt"})
        self.assertGreaterEqual(len({row["subdomain"] for row in self.rows if row["domain"] == "pcb"}), 15)

    def test_tool_evidence_and_sequence(self):
        row = measure_flow(BENCHES[0], "backup", "pt")
        self.assertEqual([entry["result"]["status"] for entry in row["evidence"]], ["NOT_FOUND", "OK", "OK"])
        self.assertEqual([turn["role"] for turn in row["messages"]],
                         ["user", "assistant", "tool", "assistant", "tool", "assistant", "tool", "assistant"])
        row = measure_flow(BENCHES[0], "invalid-retry", "en")
        self.assertEqual(row["evidence"][0]["result"]["status"], "INVALID_ARGUMENT")
        self.assertEqual(row["evidence"][1]["result"]["status"], "OK")

    def test_write_permission(self):
        with TemporaryDirectory() as work:
            directory = Path(work)
            self.assertEqual(VirtualBench({}, False, directory).dispatch(
                "write_review", {"decision": "REVIEW"}), {"status": "DENIED"})
            self.assertFalse((directory / "review.json").exists())
            bench = VirtualBench({}, True, directory)
            self.assertEqual(bench.dispatch("write_review", {"decision": "REVIEW", "path": "../test"}),
                             {"status": "INVALID_ARGUMENT"})
            self.assertEqual(bench.dispatch("write_review", {"decision": "REVIEW"})["status"], "OK")
            self.assertEqual(bench.dispatch("write_review", {"decision": "FAIL"})["status"], "ALREADY_EXISTS")
            self.assertEqual(bench.dispatch("read_review", {}), {"status": "OK", "decision": "REVIEW"})

    def test_bound_is_one_sided(self):
        bench = VirtualBench({})
        minimum = {"value": 1.73, "limit": 1.71, "mode": "minimum", "allowance": 0.03}
        self.assertEqual(bench.dispatch("compare_limit", minimum),
                         {"status": "OK", "decision": "FAIL", "margin": -0.01})
        maximum = {"value": 8, "limit": 10, "mode": "maximum", "allowance": 2}
        self.assertEqual(bench.dispatch("compare_limit", maximum),
                         {"status": "OK", "decision": "PASS", "margin": 0.0})
