import unittest

from electronics_ai.benchmark_grade import grade
from electronics_ai.phase43_think import agent_tasks, text_tasks


class ThinkTasksTest(unittest.TestCase):
    def test_agent_tasks_are_valid_and_fit_the_window(self):
        tasks = agent_tasks(200)
        self.assertEqual(len(tasks), 200)
        self.assertTrue(all(len(t.allowed) <= 3 for t in tasks))
        self.assertTrue(all(c.name in t.allowed for t in tasks for c in t.expected_calls))

    def test_text_references_self_grade(self):
        for task in text_tasks(80):
            self.assertEqual(grade(task, task["reference"])["status"], "correct", task["id"])


if __name__ == "__main__":
    unittest.main()
