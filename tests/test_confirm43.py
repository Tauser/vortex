import json
import unittest

from electronics_ai import confirm43
from electronics_ai.benchmark_grade import grade


class ConfirmSetTest(unittest.TestCase):
    def test_frozen_files_match_code_and_references_self_grade(self):
        manifest = json.loads((confirm43.ROOT / "manifest.json").read_text())
        self.assertEqual(confirm43.freeze(), manifest)  # raises if the code drifted from the frozen files
        questions = confirm43.questions()
        self.assertEqual(len(questions), 48)
        self.assertEqual(sum(q["insufficient"] for q in questions), 6)
        for question in questions:
            self.assertEqual(grade(question, question["reference"])["status"], "correct", question["id"])

    def test_agent_cases_cover_every_category(self):
        cases = confirm43.agent_cases()
        self.assertEqual(len(cases), 22)
        self.assertEqual({c["category"] for c in cases},
                         {"selection", "arguments", "results", "sequence", "permissions"})


    def test_confirm_v2_is_frozen_and_self_grades(self):
        root, questions, cases = confirm43.dataset("v2")
        manifest = json.loads((root / "manifest.json").read_text())
        self.assertEqual(confirm43.freeze("v2"), manifest)
        self.assertEqual((len(questions), len(cases)), (103, 40))
        for question in questions:
            self.assertEqual(grade(question, question["reference"])["status"], "correct", question["id"])


    def test_confirm_v3_is_frozen_unique_and_self_grades(self):
        root, questions, cases = confirm43.dataset("v3")
        self.assertEqual(confirm43.freeze("v3"), json.loads((root / "manifest.json").read_text()))
        self.assertEqual((len(questions), len(cases)), (419, 100))
        self.assertEqual(len({q["prompt"] for q in questions}), 419)
        self.assertEqual(len({c["prompt"] for c in cases}), 100)
        for question in questions:
            self.assertEqual(grade(question, question["reference"])["status"], "correct", question["id"])

    def test_confirm_v4_is_frozen_tool_only_and_unique(self):
        root, questions, cases = confirm43.dataset("v4")
        self.assertEqual(confirm43.freeze("v4"), json.loads((root / "manifest.json").read_text()))
        self.assertEqual((len(questions), len(cases)), (0, 72))
        self.assertEqual(len({c["prompt"] for c in cases}), 72)
        self.assertEqual(sum(c["category"] == "sequence" for c in cases), 40)

    def test_confirm_v5_is_frozen_tool_only_and_unique(self):
        root, questions, cases = confirm43.dataset("v5")
        self.assertEqual(confirm43.freeze("v5"), json.loads((root / "manifest.json").read_text()))
        self.assertEqual((len(questions), len(cases)), (0, 80))
        self.assertEqual(len({c["prompt"] for c in cases}), 80)
        self.assertEqual(sum(c["category"] == "sequence" for c in cases), 32)


if __name__ == "__main__":
    unittest.main()
