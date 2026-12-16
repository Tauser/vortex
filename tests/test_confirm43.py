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


if __name__ == "__main__":
    unittest.main()
