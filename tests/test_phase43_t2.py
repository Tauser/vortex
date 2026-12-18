import json
import unittest
from pathlib import Path

from electronics_ai.phase43_t2 import agent_tasks, first_call_only


class T2TasksTest(unittest.TestCase):
    def test_tasks_are_valid_with_three_call_sequences(self):
        tasks = agent_tasks(300)
        self.assertEqual(len(tasks), 300)
        self.assertEqual(len({t.prompt for t in tasks}), 300)
        self.assertGreater(sum(len(t.expected_calls) == 3 for t in tasks), 60)
        self.assertTrue(all(len(t.allowed) <= 3 for t in tasks))
        self.assertTrue(all(c.name in t.allowed for t in tasks for c in t.expected_calls))

    def test_prompts_are_disjoint_from_confirmation_sets(self):
        frozen = {json.loads(line)["prompt"] for v in ("v1", "v2", "v3", "v4")
                  for line in Path(f"benchmarks/electrobench/confirm-{v}/agent.jsonl").read_text().splitlines()}
        self.assertFalse(frozen & {t.prompt for t in agent_tasks(300)})

    def test_first_call_only(self):
        two = "<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n</function>\n</tool_call>"
        self.assertEqual(first_call_only(two), ("<tool_call>\n<function=a>\n</function>\n</tool_call>", True))
        self.assertEqual(first_call_only("Final: 3"), ("Final: 3", False))


if __name__ == "__main__":
    unittest.main()
