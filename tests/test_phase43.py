import json
import unittest

from electronics_ai import phase43


def tool_row(result, answer, calls=1, row_id="tool-x"):
    messages = [{"role": "user", "content": "Encode the register."}]
    for _ in range(calls):
        messages += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
            "name": "register_encode", "arguments": {}}}]},
                     {"role": "tool", "content": json.dumps(result)}]
    messages.append({"role": "assistant", "content": answer})
    return {"id": row_id, "language": "en", "task_type": "tool_use", "messages": messages}


class FormatRewriteTest(unittest.TestCase):
    def test_tool_final_only_for_single_value_reported_in_answer(self):
        self.assertEqual(phase43.tool_final(tool_row({"status": "ok", "value": "0x00C40134"},
                                                     "The value to write is 0x00C40134.")), "Final: 0x00C40134")
        self.assertEqual(phase43.tool_final(tool_row({"status": "INVALID_ARGUMENT"}, "Invalid.")),
                         "Final: INVALID_ARGUMENT")
        # Multi-valued results, values missing from the answer and multi-call trajectories are left alone.
        self.assertIsNone(phase43.tool_final(tool_row({"status": "ok", "values": {"v(a)": 1.0}}, "V(a) = 1 V")))
        self.assertIsNone(phase43.tool_final(tool_row({"status": "ok", "value": 29}, "Difference is 7.", calls=2)))
        self.assertIsNone(phase43.tool_final(tool_row({"status": "ok", "value": 12}, "The route costs 13.")))

    def test_calc_final_requires_one_unambiguous_result(self):
        row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content":
               "Com ib = 80 uA, beta = 79, (beta+1)*ib resulta em 6.4 mA. Hipótese: beta constante."}]}
        self.assertEqual(phase43.calc_final(row), "6.4 mA")
        row["messages"][-1]["content"] = "In C: r |= (1u << 3). Result: 0x94AE."
        self.assertEqual(phase43.calc_final(row), "0x94AE")
        row["messages"][-1]["content"] = "nodal analysis resulta em: V(h) = 4,727 V; V(x) = 1 V"
        self.assertIsNone(phase43.calc_final(row))

    def test_formatted_rows_carry_instruction_and_new_id(self):
        row = tool_row({"status": "ok", "value": "0x10"}, "Write 0x10.")
        variant = phase43.formatted(row, 3407)
        self.assertEqual(variant["id"], "tool-x~fmt")
        self.assertEqual(variant["messages"][0]["role"], "system")
        self.assertEqual(variant["messages"][-1], {"role": "assistant", "content": "Final: 0x10"})
        self.assertEqual(row["messages"][-1]["content"], "Write 0x10.")  # source row untouched


class RefusalTest(unittest.TestCase):
    def test_refusals_are_deterministic_and_never_use_benchmark_tools(self):
        from electronics_ai.lab_tools import TOOLS

        schemas = [{"type": "function", "function": {"name": n, "description": "d", "parameters": {}}}
                   for n in ("register_encode", "grid_route", "read_port")]
        rows_a = self._rows(schemas)
        rows_b = self._rows(schemas)
        self.assertEqual(rows_a, rows_b)
        for row in rows_a:
            self.assertEqual(row["messages"][-1], {"role": "assistant", "content": "Final: DENIED"})
            self.assertFalse({t["function"]["name"] for t in row["tools"]} & set(TOOLS))
            self.assertIn(row["language"], ("en", "pt"))

    @staticmethod
    def _rows(schemas):
        from unittest import mock

        fake = [{"tools": schemas}]
        with mock.patch("electronics_ai.factory.forge_audit.read", return_value=fake):
            return phase43.refusal_rows("unused", 40, 3407)


class ChoiceTest(unittest.TestCase):
    def test_choice_items_balance_insufficient_and_complete(self):
        rows = phase43.choice_rows(60, 3407)
        self.assertEqual(rows, phase43.choice_rows(60, 3407))
        insufficient = [r for r in rows if r["insufficient"]]
        complete = [r for r in rows if not r["insufficient"]]
        self.assertTrue(insufficient and complete)
        for row in rows:
            prompt, answer = row["messages"][0]["content"], row["messages"][1]["content"]
            chosen = next(line for line in prompt.splitlines() if line.startswith(answer + ") "))
            marker = phase43.INSUFFICIENT[row["language"] == "pt"]
            self.assertEqual(marker in chosen, row["insufficient"])
            self.assertIn(marker, prompt)  # the decoy is always offered


class CalculatorTest(unittest.TestCase):
    def test_calculator_rows_call_before_final_and_chain_results(self):
        from unittest import mock

        schema = {"type": "function", "function": {"name": "evaluate_quantity", "description": "d", "parameters": {}}}
        with mock.patch("electronics_ai.factory.forge_audit.read", return_value=[{"tools": [schema]}]):
            rows = phase43.calculator_rows("unused", 20, 3407)
        for index, row in enumerate(rows):
            calls = [m for m in row["messages"] if m.get("tool_calls")]
            results = [json.loads(m["content"]) for m in row["messages"] if m["role"] == "tool"]
            self.assertEqual(len(calls), 2 if index % 2 else 1)
            self.assertEqual(row["messages"][-1]["content"], f"Final: {results[-1]['value']:g}")
            self.assertNotIn("DENIED", row["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
