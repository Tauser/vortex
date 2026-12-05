import tempfile
import unittest
from pathlib import Path

from electronics_ai.vision import regression
from electronics_ai.vision_data import DEFAULT, load_samples, materialize, visual_grade
from electronics_ai.vision_gguf import gguf_hash, visual_payload


class VisualFixturesTests(unittest.TestCase):
    def test_paired_fixtures_and_schema(self):
        samples = load_samples(DEFAULT)
        self.assertEqual(len(samples), 8)
        for category in {row.category for row in samples}:
            pair = [row for row in samples if row.category == category]
            self.assertEqual(pair[0].prompt, pair[1].prompt)
            self.assertNotEqual(pair[0].reference, pair[1].reference)
            self.assertNotEqual(pair[0].media[0].sha256, pair[1].media[0].sha256)

    def test_modified_image_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            materialize(root)
            (root / "images" / "pcb-1.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed visual fixture"):
                load_samples(root)

    def test_visual_answer_with_matching_option_text(self):
        sample = next(item for item in load_samples(DEFAULT) if item.id == "pcb-2")
        self.assertEqual(visual_grade(sample, "C) Four.")["status"], "correct")
        self.assertEqual(visual_grade(sample, "C) Two.")["status"], "incorrect")

    def test_gguf_payload_uses_actual_image_bytes(self):
        sample = load_samples(DEFAULT)[0]
        request = visual_payload(sample, DEFAULT, 16)
        parts = request["messages"][0]["content"]
        self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,iVBORw0"))
        self.assertIn(sample.prompt, parts[1]["text"])

    def test_gguf_magic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file.gguf"
            path.write_bytes(b"GGUF\x03")
            self.assertEqual(len(gguf_hash(path)), 64)
            path.write_bytes(b"text")
            with self.assertRaisesRegex(ValueError, "Not a GGUF"):
                gguf_hash(path)


class RegressionTests(unittest.TestCase):
    def test_detects_lost_case_even_with_equal_total(self):
        common = dict.fromkeys(("checkpoint", "dataset_sha256", "visual_sha256", "grader_sha256", "generation",
                                "visual_placement", "template_source"), "shared")
        baseline = {**common, "status": "passed", "correct": 1,
                    "rows": [{"id": "a", "score": {"status": "correct"}}, {"id": "b", "score": {"status": "incorrect"}}]}
        candidate = {**common, "status": "passed", "correct": 1, "rows": list(reversed([
            {"id": "a", "score": {"status": "incorrect"}}, {"id": "b", "score": {"status": "correct"}},
        ]))}
        self.assertTrue(regression(baseline, baseline)["passed"])
        self.assertEqual(regression(baseline, candidate)["lost_case_ids"], ["a"])
        self.assertFalse(regression(baseline, candidate)["passed"])
        with self.assertRaisesRegex(ValueError, "different source vision weights"):
            regression(baseline, {**candidate, "visual_sha256": "changed"})
