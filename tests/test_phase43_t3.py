import json
import unittest
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from electronics_ai.phase43_t3 import agent_tasks, bare_final


class T3TasksTest(unittest.TestCase):
    def test_tasks_are_valid_and_mixed(self):
        tasks = agent_tasks(300)
        self.assertEqual(len({t.prompt for t in tasks}), 300)
        self.assertTrue(all(len(t.allowed) <= 3 for t in tasks))
        self.assertTrue(all(c.name in t.allowed for t in tasks for c in t.expected_calls))
        categories = Counter(t.category for t in tasks)
        self.assertGreater(categories["results"], 40)
        self.assertGreater(categories["sequence"], 100)

    def test_prompts_are_far_from_confirmation_sets(self):
        frozen = [json.loads(line)["prompt"] for v in ("v1", "v2", "v3", "v4", "v5")
                  for line in Path(f"benchmarks/electrobench/confirm-{v}/agent.jsonl").read_text().splitlines()]
        for task in agent_tasks(120):
            self.assertNotIn(task.prompt, frozen)
            close = max(SequenceMatcher(None, task.prompt, p).ratio() for p in frozen)
            self.assertLess(close, 0.8, task.prompt)

    def test_bare_final(self):
        self.assertEqual(bare_final("Final: 0.725 V"), ("Final: 0.725", True))
        self.assertEqual(bare_final("Final: 23.6 degC"), ("Final: 23.6", True))
        self.assertEqual(bare_final("Final: 5.87e-03 V"), ("Final: 5.87e-03", True))
        self.assertEqual(bare_final("Final: 0.725"), ("Final: 0.725", False))
        self.assertEqual(bare_final("Final: OK"), ("Final: OK", False))
        self.assertEqual(bare_final("Final: SENSOR_FAULT"), ("Final: SENSOR_FAULT", False))


if __name__ == "__main__":
    unittest.main()
