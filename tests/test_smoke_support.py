import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from electronics_ai.config import load_config, load_examples
from electronics_ai.training import training_rows

ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [11, 12]

    def encode(self, text, *, add_special_tokens):
        return [19] if text == "<|im_end|>" else [16, 17]


class SmokeSupportTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs" / "smoke.toml")

    def test_repository_experiment(self):
        self.assertEqual(self.config.training.context, 512)
        self.assertEqual(self.config.training.accumulation, 4)
        self.assertEqual(len(load_examples(self.config.train)), 4)

    def test_rejects_long_run(self):
        with self.assertRaisesRegex(ValueError, "1 a 3"):
            replace(self.config.training, steps=4)

    def test_rejects_mutable_revision(self):
        with self.assertRaisesRegex(ValueError, "imutável"):
            replace(self.config.model, revision="main")

    def test_rejects_bad_example(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text('{"prompt":"ok","answer":" "}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "train.jsonl:1"):
                load_examples(path)

    def test_training_masks_prompt(self):
        rows = training_rows(Tokenizer(), [{"prompt": "P", "answer": "R"}], 5)
        self.assertEqual(rows, [([11, 12, 16, 17, 19], [-100, -100, 16, 17, 19])])

    def test_refuses_to_truncate_answer(self):
        with self.assertRaisesRegex(ValueError, "janela"):
            training_rows(Tokenizer(), [{"prompt": "P", "answer": "R"}], 4)
