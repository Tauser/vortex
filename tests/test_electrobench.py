import json
import tempfile
import unittest
from pathlib import Path

from electronics_ai.benchmark_data import DEFAULT, audit_overlap, verified
from electronics_ai.benchmark_grade import grade
from electronics_ai.benchmark_report import compare, metrics
from electronics_ai.benchmark_run import RunStore


def score(evaluator, reference, raw, critical_errors=None):
    return grade({
        "evaluator": evaluator, "reference": reference, "critical_errors": critical_errors or [],
        "tolerance": {"absolute": 1e-10, "relative": 0.005},
    }, raw)


class DatasetTests(unittest.TestCase):
    def test_pilot_manifest_and_splits(self):
        questions, sha = verified(DEFAULT)
        self.assertEqual(len(sha), 64)
        self.assertEqual(sum(q["split"] == "development" for q in questions), 20)
        self.assertEqual(sum(q["split"] == "evaluation" for q in questions), 80)
        self.assertEqual(len({q["domain"] for q in questions}), 10)
        self.assertEqual(audit_overlap(questions, Path("datasets/smoke/train.jsonl")), [])

    def test_overlap_across_splits(self):
        duplicate = {"id": "a", "split": "evaluation", "prompt": "the same question"}
        other = {**duplicate, "id": "b", "split": "development", "prompt": "The same question!"}
        matches = audit_overlap([duplicate, other], Path("datasets/smoke/train.jsonl"))
        self.assertEqual(matches[0]["ids"], ["a", "b"])


class EvaluatorTests(unittest.TestCase):
    def test_units_scientific_notation_and_decimal_comma(self):
        self.assertEqual(score("numeric", "7.5 uF", "7,5e-6 F")["status"], "correct")
        self.assertEqual(score("numeric", "3.14 V/us", "3.14e6 V/s")["status"], "correct")
        self.assertEqual(score("numeric", "4 kΩ", "4000 Ω")["status"], "correct")
        self.assertEqual(score("numeric", "4 kΩ", "4")["reason"], "unit")
        self.assertEqual(score("numeric", "4096", "4095")["status"], "incorrect")

    def test_choice_errors_and_rubric(self):
        self.assertEqual(score("choice", "A", "Resposta: (A)")["status"], "correct")
        self.assertTrue(score("choice", "A", "B", ["unsafe option"])["critical"])
        self.assertEqual(score("rubric", "manual check", "plausible answer")["status"], "review")

    def test_symbolic_and_netlist(self):
        self.assertEqual(score("symbolic", "1/(1+s*R*C)", "(s*C*R+1)**0")["status"], "incorrect")
        self.assertEqual(score("symbolic", "1/(1+s*R*C)", "1/(s*C*R+1)")["status"], "correct")
        self.assertEqual(score("netlist", "R1 out 0 1k", "r1 0 OUT 1000")["status"], "correct")
        self.assertEqual(score("netlist", "R1 out 0 1k", "R1 out 0 1m")["status"], "incorrect")

    def test_supported_expression_and_reference(self):
        self.assertEqual(score("restricted_python", "min(255,max(0,x))", "max(0,min(x,255))")["status"], "correct")
        self.assertEqual(score("restricted_python", "min(255,max(0,x))", "x + 1")["reason"], "code_syntax")
        self.assertEqual(score("reference", "https://www.ti.com/product/SN74HC00",
                               "https://www.ti.com/product/SN74HC00#docs")["status"], "correct")
        self.assertEqual(score("reference", "https://www.ti.com/product/SN74HC00",
                               "https://www.ti.com/product/SN74HC04")["status"], "incorrect")


class RunTests(unittest.TestCase):
    def test_resume_and_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.sqlite"
            first = RunStore(path, {"revision": "A"})
            first.put({"id": "one", "score": {"status": "correct"}})
            first.close()
            second = RunStore(path, {"revision": "A"})
            self.assertIn("one", second.rows())
            second.put({"id": "two", "score": {"status": "review"}})
            self.assertEqual(set(second.rows()), {"one", "two"})
            second.close()
            with self.assertRaisesRegex(ValueError, "Identidade"):
                RunStore(path, {"revision": "B"})

    def test_metric_coverage(self):
        result = metrics([{"status": state, "insufficient": False} for state in ("correct", "review", "error", "missing")])
        self.assertEqual((result["scored"], result["attempted"], result["total"]), (1, 3, 4))
        self.assertEqual((result["pending_review"], result["failed"], result["missing"]), (1, 1, 1))
        self.assertEqual(result["accuracy"], 1)
        self.assertIsNone(result["unsupported_rate"])

    def test_paired_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = []
            metadata = dict.fromkeys(("benchmark_sha256", "split", "mode", "scorer_sha256",
                                      "protocol_sha256", "generation", "precision", "quantized"), "shared")
            for name, status in (("base", "incorrect"), ("post", "correct")):
                file = root / f"{name}.json"
                file.write_text(json.dumps({"metadata": {**metadata, "model": {"id": name}},
                                           "rows": [{"id": "q1", "status": status, "domain": "pcb"},
                                                    {"id": "q2", "status": "review", "domain": "pcb"}]}))
                files.append(file)
            result = compare(*files, root / "comparison")
            self.assertEqual((result["matched_count"], result["correct"]), (1, [0, 1]))
