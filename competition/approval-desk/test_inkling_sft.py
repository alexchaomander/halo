"""Guard the private fit against recipe drift, prompt loss and truncation."""

import unittest
from array import array
from pathlib import Path
from unittest.mock import Mock

from evaluate_inkling import END, EOS, MODEL, TEXT
from verify_inkling_sft import INPUTS, RECIPE, check_batch, check_file


class FullRecipeTest(unittest.TestCase):
    def test_pinned_recipe_and_smoke_rejection(self):
        check_file(Path(__file__).with_name(RECIPE), INPUTS[RECIPE])
        with self.assertRaisesRegex(ValueError, "digest"):
            check_file(Path(__file__).with_name("smoke.jsonl"), INPUTS["training.jsonl"])

    def test_prompt_and_complete_reply_mask(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "prompt"
        tokens = {"prompt": [1, 2], MODEL + TEXT + "decision" + END + EOS: [3, 4, 5, 6, 7]}
        tokenizer.encode.side_effect = lambda text, add_special_tokens: tokens[text]
        messages = [{"role": "user", "content": "case"}, {"role": "assistant", "content": "decision"}]
        batch = {"input_ids": [array("i", range(1, 8))], "labels": [array("i", [-100, -100, 3, 4, 5, 6, 7])]}
        self.assertEqual(check_batch(tokenizer, messages, batch), (7, 5))
        batch["labels"][0][1] = 2
        with self.assertRaisesRegex(ValueError, "mask"):
            check_batch(tokenizer, messages, batch)
        batch["labels"][0][1] = -100
        batch["input_ids"][0].pop()
        batch["labels"][0].pop()
        with self.assertRaisesRegex(ValueError, "tokens"):
            check_batch(tokenizer, messages, batch)
