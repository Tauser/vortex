import json
import tempfile
import unittest
from pathlib import Path

from electronics_ai.benchmark_grade import grade
from electronics_ai.phase4 import status
from electronics_ai.phase4_data import stratified, summarize
from electronics_ai.phase4_structural import question
from electronics_ai.phase4_train import step_groups


class Phase4Tests(unittest.TestCase):
    def test_nested_deterministic_strata_are_proportional(self):
        rows = [(str(i), "pcb" if i < 80 else "digital", "advanced", "pt",
                 "calculation", str(i // 2), 100, 10) for i in range(100)]
        order = stratified(rows, 3407)
        self.assertEqual(order, stratified(reversed(rows), 3407))
        self.assertEqual(len(set(order)), 100)
        self.assertEqual(sum(int(i) < 80 for i in order[:10]), 8)
        summary = summarize(rows)
        self.assertEqual((summary["families"], summary["tokens"], summary["supervised_tokens"]), (50, 10000, 1000))

    def test_epoch_visits_each_example_once_with_short_last_step(self):
        rows = list(range(10))
        self.assertEqual(step_groups(rows, 4), [rows[:4], rows[4:8], rows[8:]])

    def test_stale_status_is_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "status.json").write_text(json.dumps({"pid": 42, "stage": "training"}))
            self.assertEqual(status(root), {"pid": 42, "stage": "interrupted", "active": False})

    def test_structural_gold_uses_simulation_and_grade_checks_units(self):
        row = {"id": "nv", "subdomain": "forge-dc", "domain": "circuitos", "difficulty": "intermediate",
               "language": "en", "messages": [{"content": "What is the voltage of node h with respect to GND?"}],
               "evidence": [{"metrics": [{"metric": "v(h)", "ngspice": 0.025}]}]}
        item = question(row)
        self.assertEqual(grade(item, "25 mV")["status"], "correct")
        self.assertEqual(grade(item, "25 mA")["reason"], "unit")
        row["messages"][0]["content"] = "What current flows through R1?"
        self.assertIsNone(question(row))


if __name__ == "__main__":
    unittest.main()
