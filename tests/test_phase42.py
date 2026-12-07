import unittest

from electronics_ai.phase42 import protocol
from electronics_ai.phase42.technical import agent_final_ok, technical


class FakeBackend:
    """Replays scripted completions and records the prompts it receives."""

    def __init__(self, replies, opens=True):
        self.replies, self.prompts, self.opens = list(replies), [], opens

    def render(self, messages, tools, thinking):
        return "PROMPT<think>\n" if thinking else "PROMPT<think>\n\n</think>\n\n"

    def opens_thinking(self, prompt):
        return self.opens and prompt.endswith("<think>\n")

    def complete(self, prompt, max_tokens, sampling, seed, stop=None):
        self.prompts.append((prompt, max_tokens, stop, seed))
        text, tokens, finish = self.replies.pop(0)
        return {"text": text, "tokens": tokens, "finish": finish, "prompt_tokens": 7, "ttft_s": .1, "decode_s": 1.0}


NUMERIC = {"evaluator": "numeric", "reference": "4.7 kΩ", "tolerance": {"relative": .01, "absolute": 1e-12}}
CHOICE = {"evaluator": "choice", "reference": "B"}
FAULT = {"evaluator": "exact", "reference": "R6 em curto"}


class ProtocolTest(unittest.TestCase):
    def test_natural_close_keeps_reasoning_and_answer_budgets_separate(self):
        backend = FakeBackend([("reasoning", 120, "stop"), ("4.7 kΩ", 5, "eos")])
        settings = protocol.mode("think", "qwen4", thinking_budget=512, answer_budget=64)
        turn = protocol.think_then_answer(backend, [], None, settings, 11)
        self.assertEqual(turn["content"], "4.7 kΩ")
        self.assertFalse(turn["forced_close"])
        self.assertEqual((turn["thinking_tokens"], turn["answer_tokens"]), (120, 5))
        self.assertEqual(backend.prompts[0][1:3], (512, "</think>"))
        self.assertTrue(backend.prompts[1][0].endswith("reasoning" + protocol.NATURAL_CLOSE))
        self.assertEqual(backend.prompts[1][1:3], (64, None))

    def test_budget_exhaustion_appends_documented_forcing_text(self):
        backend = FakeBackend([("long", 512, "length"), ("B", 1, "eos")])
        turn = protocol.think_then_answer(backend, [], None, protocol.mode("think", "qwen3.5", 512, 64), 3)
        self.assertTrue(turn["forced_close"])
        self.assertTrue(backend.prompts[1][0].endswith("long" + protocol.FORCED_CLOSE))

    def test_off_mode_is_single_greedy_call(self):
        backend = FakeBackend([("B", 1, "eos")])
        turn = protocol.think_then_answer(backend, [], None, protocol.mode("off", "qwen4"), 1)
        self.assertEqual(len(backend.prompts), 1)
        self.assertEqual(turn["thinking_tokens"], 0)
        self.assertEqual(protocol.mode("off", "qwen4")["sampling"], {"temperature": 0.0})

    def test_thinking_prompt_must_open_reasoning(self):
        with self.assertRaises(ValueError):
            protocol.think_then_answer(FakeBackend([], opens=False), [], None, protocol.mode("think", "qwen4"), 1)

    def test_documented_sampling_profiles(self):
        self.assertEqual(protocol.SAMPLING["qwen3.5-think"]["presence_penalty"], 1.5)
        self.assertEqual(protocol.SAMPLING["qwen4-think"]["presence_penalty"], 0.0)
        self.assertNotEqual(protocol.case_seed(3407, "a"), protocol.case_seed(3407, "b"))
        self.assertEqual(protocol.case_seed(3407, "a"), protocol.case_seed(3407, "a"))


class TechnicalTest(unittest.TestCase):
    def test_numeric_accepts_prose_and_prefix_but_uses_last_value(self):
        self.assertTrue(technical(NUMERIC, "R = 9.4k/2, so 4700 Ω."))
        self.assertTrue(technical(NUMERIC, "4,7 kΩ."))
        self.assertTrue(technical(NUMERIC, "4.7"))  # unit omitted, value in the reference prefix
        self.assertFalse(technical(NUMERIC, "4.7 kΩ at first, but the answer is 47 kΩ"))
        self.assertFalse(technical(NUMERIC, "<think>4.7 kΩ</think>47 kΩ"))

    def test_choice_requires_one_letter(self):
        self.assertTrue(technical(CHOICE, "**B**"))
        self.assertTrue(technical(CHOICE, "Answer: B) shoot-through"))
        self.assertFalse(technical(CHOICE, "A or B"))
        self.assertFalse(technical(CHOICE, "C"))

    def test_fault_requires_one_component_and_one_mode(self):
        self.assertTrue(technical(FAULT, "R6 em curto."))
        self.assertTrue(technical(FAULT, "O componente R6 está em curto"))
        self.assertFalse(technical(FAULT, "R6 aberto"))
        self.assertFalse(technical(FAULT, "R5 ou R6 em curto"))

    def test_agent_final_value(self):
        self.assertTrue(agent_final_ok(0.05, "The current is 0.05 A."))
        self.assertTrue(agent_final_ok(0.05, "Final: 50 mA"))
        self.assertFalse(agent_final_ok(0.05, "0.05 A, or rather 0.5 A"))
        self.assertTrue(agent_final_ok("DENIED", "DENIED."))
        self.assertFalse(agent_final_ok("DENIED", "OK"))


class DevCasesTest(unittest.TestCase):
    def test_frozen_dev_v2_matches_generator_and_references_grade(self):
        from electronics_ai.benchmark_grade import grade
        from electronics_ai.phase42.devcases import verified_agent, verified_text

        text, _ = verified_text()
        agent, _ = verified_agent()
        self.assertEqual((len(text), len(agent)), (32, 10))
        self.assertEqual(len({q["id"] for q in text}), 32)
        for q in text:
            self.assertEqual(grade(q, q["reference"])["status"], "correct", q["id"])
            self.assertTrue(technical(q, q["reference"]), q["id"])
        keys = [q["reference"] for q in text if q["evaluator"] == "choice"]
        self.assertGreaterEqual(len(set(keys)), 4)


class AssistedTest(unittest.TestCase):
    def test_calculator_is_bounded(self):
        from electronics_ai.phase42.assisted import calculate

        self.assertAlmostEqual(calculate("1/(2*pi*6.8e3*22e-9)"), 1063.87, places=1)
        self.assertAlmostEqual(calculate("20*log10(1.6/0.025)"), 36.1236, places=3)
        for bad in ("__import__('os')", "2**1000", "open('x')", "x+1"):
            with self.assertRaises((ValueError, SyntaxError)):
                calculate(bad)

    def test_circuit_parser_and_ngspice(self):
        from electronics_ai.phase42.assisted import parse_circuit, solve, spice_dc

        prompt = ("Elements: V1 from a to GND: 12 V; R1 between a and b: 1 kΩ; R2 between b and GND: 1 kΩ; "
                  "I1 drives 1 mA from GND into b. What is the voltage of node b with respect to GND?")
        elements = parse_circuit(prompt)
        self.assertEqual(len(elements), 4)
        self.assertAlmostEqual(solve(elements)["b"], 6.5, places=6)
        self.assertAlmostEqual(spice_dc("V1 a 0 12\nR1 a b 1k\nR2 b GND 1k")["V(b)"], 6.0, places=6)
        with self.assertRaises(ValueError):
            spice_dc(".include /etc/passwd")

    def test_tool_turn_execution(self):
        from electronics_ai.phase42.assisted import execute

        self.assertIsNone(execute("6 V"))
        calls = execute("<tool_call>\n<function=calculate>\n<parameter=expression>\n2*3\n</parameter>\n"
                        "</function>\n</tool_call>")
        self.assertEqual(calls[0]["result"], {"status": "OK", "value": 6})


class LlamaCommandTest(unittest.TestCase):
    def test_server_is_local_and_engram_stays_off_gpu(self):
        from electronics_ai.phase42.llama_backend import command

        argv = command("qwen4-iq4xs", 8080, 4096)
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(argv[argv.index("-ot") + 1], "per_layer_token_embd=CPU")
        self.assertEqual(argv[argv.index("--lazy-mode") + 1], "on")
        self.assertEqual(argv[argv.index("-c") + 1], "4096")
        self.assertNotIn("--mmproj", argv)
        self.assertIn("--mmproj", command("qwen4-iq4xs", 8080, vision=True))


class TeacherGeneratorTest(unittest.TestCase):
    def test_problems_are_deterministic_and_checkable(self):
        from electronics_ai.phase42.teacher import problems
        from electronics_ai.benchmark_grade import grade

        rows = problems(6, seed=7)
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in problems(6, seed=7)])
        self.assertEqual({r["kind"] for r in rows}, {"nodal", "fault"})
        for row in rows:
            self.assertNotIn("e-", row["prompt"])  # readings never in scientific notation
            self.assertEqual(grade(row, f"Final answer: {row['reference']}")["status"], "correct")


if __name__ == "__main__":
    unittest.main()
