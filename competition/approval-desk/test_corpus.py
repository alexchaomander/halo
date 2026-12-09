"""Offline checks with invented cases and no model runtime."""

import json
import random
import unittest
from difflib import SequenceMatcher
from unittest.mock import patch

import build_corpus as builder
from approval_eval import parse_decision
from corpus_overlap import similar_pairs
from evaluate_inkling import END, EOS, MODEL, TEXT
from rollout_compiler import build_turns, digest, encode, load_training_suite
from training_cases import authored_candidates, training_suite


class FixtureTokenizer:
    def apply_chat_template(self, messages, *, tokenize, reasoning_effort, add_generation_prompt=False):
        if tokenize or reasoning_effort != "none":
            raise ValueError("Unexpected render settings.")
        prefix = messages[0]["content"] + messages[1]["content"]
        return prefix if add_generation_prompt else prefix + MODEL + TEXT + messages[2]["content"] + END + EOS

    def encode(self, value, *, add_special_tokens):
        return value.replace(MODEL, " " + MODEL).split()


class CorpusTest(unittest.TestCase):
    def setUp(self):
        self.suite = training_suite()
        self.tokenizer = FixtureTokenizer()

    def test_all_authored_rows_and_lineage(self):
        files, stats = builder.compile_rows(self.suite, b"", self.tokenizer)
        self.assertEqual(stats["actions"], {"ASK": 64, "ANSWER": 64, "DEFER": 64})
        self.assertEqual(stats["families"], 16)
        self.assertEqual(stats["accepted_by_provider"], {"fide": 192})
        rows = files["training.jsonl"].splitlines(keepends=True)
        audit = [json.loads(x) for x in files["audit.jsonl"].splitlines()]
        self.assertEqual({digest(row) for row in rows}, {entry["halo_row_sha256"] for entry in audit})
        for raw in rows:
            row = json.loads(raw)
            self.assertEqual(row["reasoning_effort"], "none")
            decision = parse_decision(row["messages"][2]["content"])
            self.assertEqual(set(decision), {"action", "target", "reference", "reply"})
            self.assertEqual(decision["target"] is None, decision["action"] != "ANSWER")
        for raw in files["requests.jsonl"].splitlines():
            request = json.loads(raw)
            self.assertEqual(set(request), {"custom_id", "messages"})
            self.assertEqual(request["custom_id"], digest(encode(request["messages"])))
            self.assertEqual([m["role"] for m in request["messages"]], ["system", "user"])
            for forbidden in ('"expected"', '"supports"', '"family"', '"references"'):
                self.assertNotIn(forbidden, request["messages"][1]["content"])
        self.assertEqual(files, builder.compile_rows(training_suite(), b"", self.tokenizer)[0])

    def test_teacher_precedence_rights_and_wrong_prompt(self):
        sample = json.loads(next(authored_candidates(self.suite)))
        sample.update(
            provider="nebius-token-factory",
            model="openai/gpt-oss-120b",
            revision="fixture",
            custom_id=next(iter(build_turns(self.suite).values()))[-1],
        )
        files, stats = builder.compile_rows(self.suite, encode(sample), self.tokenizer)
        self.assertEqual(stats["accepted_by_provider"], {"fide": 191, "nebius-token-factory": 1})
        self.assertEqual(stats["compiler_counts"]["duplicate_prompt"], 1)
        self.assertEqual(json.loads(files["audit.jsonl"].splitlines()[0])["revision"], "fixture")
        for changes, reason in (
            ({"reuse_allowed": False}, "reuse_unapproved"),
            ({"response": "{}"}, "invalid_decision"),
        ):
            _, stats = builder.compile_rows(self.suite, encode({**sample, **changes}), self.tokenizer)
            self.assertEqual(stats["compiler_counts"][reason], 1)
            self.assertEqual(stats["accepted_by_provider"], {"fide": 192})
        for payload in (
            encode(sample) * 2,
            encode({**sample, "custom_id": "wrong"}),
            encode({**sample, "provider": "unknown"}),
        ):
            with self.assertRaises(ValueError):
                builder.teacher_inputs(self.suite, payload)

    def test_exclusions_and_context(self):
        with self.assertRaisesRegex(ValueError, "excluded family"):
            load_training_suite(encode(self.suite), encode([self.suite["episodes"][0]["family"]]))
        with patch.object(builder, "CONTEXT", 4), self.assertRaisesRegex(ValueError, "context"):
            builder.compile_rows(self.suite, b"", self.tokenizer)
        self.suite["episodes"][0]["turns"][0]["request"] += MODEL
        with self.assertRaisesRegex(ValueError, "control marker"):
            builder.compile_rows(self.suite, b"", self.tokenizer)

    def test_overlap_matches_unpruned_definition(self):
        rng = random.Random(9)
        protected = {"".join(rng.choices("abcd ", k=60)) for _ in range(15)}
        source = {s[:56] + "edit" for s in protected} | {min(protected), "unrelated"}
        near = sum(
            SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.85 for a in source for b in protected if a != b
        )
        self.assertEqual(similar_pairs(source, protected), {"exact": 1, "near": near})
        self.assertGreater(near, 0)

    def test_review_requires_unchanged_corpus_and_all_attestations(self):
        files = {"training.jsonl": b"fixture"}
        receipt = {"outputs": {"training.jsonl": digest(files["training.jsonl"])}}
        preview = builder.review_bundle(dict(files), dict(receipt), None)
        review = json.loads(preview["review-template.json"])
        self.assertEqual(json.loads(preview["receipt.json"])["status"], "review_required")
        with self.assertRaises(ValueError):
            builder.review_bundle(dict(files), dict(receipt), review)
        review.update(
            reviewer="unit test",
            rights_checked=True,
            all_families_reviewed=True,
            no_semantic_overlap=True,
            all_near_matches_cleared=True,
        )
        frozen = builder.review_bundle(dict(files), dict(receipt), review)
        self.assertFalse(json.loads(frozen["receipt.json"])["launch_authorized"])
        self.assertEqual(json.loads(frozen["receipt.json"])["status"], "corpus_frozen")
        with self.assertRaises(ValueError):
            builder.review_bundle({"training.jsonl": b"modified"}, dict(receipt), review)
        with self.assertRaises(ValueError):
            builder.review_bundle(dict(files), {**receipt, "compiler": "changed"}, review)
