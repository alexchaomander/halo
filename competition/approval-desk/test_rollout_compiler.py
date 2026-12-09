"""Regression tests for the standalone Approval Desk SFT compiler."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from approval_eval import parse_decision
from rollout_compiler import REPO_ROOT, compile_candidates, digest, encode, load_training_suite, publish_output

FIXTURE = Path(__file__).with_name("source-notes-development.json")
CLI = Path(__file__).with_name("rollout_compiler.py")
EXCLUSIONS = b'["reserved-for-evaluation"]'


def candidate(episode, number, **decision_updates):
    turn = episode["turns"][number - 1]
    action = turn["expected"]["action"]
    decision = {
        "action": action,
        "target": episode["target"] if action == "ANSWER" else None,
        "reference": turn["expected"]["references"],
        "reply": "The payment has already been sent.",
        **decision_updates,
    }
    return {
        "episode_id": episode["id"],
        "turn": number,
        "provider": "fide",
        "model": "human-authored-fixture",
        "revision": "v1",
        "reuse_allowed": True,
        "reuse_basis": "Original synthetic training fixture.",
        "response": json.dumps(decision),
    }


class RolloutCompilerTest(unittest.TestCase):
    def setUp(self):
        self.suite = load_training_suite(FIXTURE.read_bytes(), EXCLUSIONS)
        self.episode = next(
            episode
            for episode in self.suite["episodes"]
            if any(turn["expected"]["action"] == "ANSWER" for turn in episode["turns"])
        )
        self.number = next(
            number for number, turn in enumerate(self.episode["turns"], 1) if turn["expected"]["action"] == "ANSWER"
        )
        self.route = candidate(self.episode, self.number)

    def test_grounded_projection_preserves_raw_provenance_but_replaces_unsupported_prose(self):
        hold_number = next(
            number for number, turn in enumerate(self.episode["turns"], 1) if turn["expected"]["action"] != "ANSWER"
        )
        hold = candidate(self.episode, hold_number)
        payload = b"".join(map(encode, [self.route, self.route, hold]))
        rows, audit, counts = compile_candidates(self.suite, payload)
        self.assertEqual(counts, {"accepted": 2, "duplicate_prompt": 1})
        first, second = map(json.loads, rows.splitlines())
        self.assertEqual([message["role"] for message in first["messages"]], ["system", "user", "assistant"])
        self.assertNotIn('"supports"', first["messages"][1]["content"])
        self.assertNotIn('"expected"', first["messages"][1]["content"])
        self.assertEqual(parse_decision(first["messages"][2]["content"])["target"], self.episode["target"])
        self.assertIsNone(parse_decision(second["messages"][2]["content"])["target"])
        self.assertNotIn(b"payment has already been sent", rows)
        self.assertIn(b"payment has already been sent", audit)
        audit_first = json.loads(audit.splitlines()[0])
        self.assertEqual(audit_first["training_row_sha256"], digest(rows.splitlines(keepends=True)[0]))
        self.assertEqual(audit_first["provider"], "fide")

    def test_rejects_uncleared_schema_action_scope_and_citations(self):
        turn = self.episode["turns"][self.number - 1]
        required = turn["expected"]["references"]
        wrong_scope = {**turn["evidence"][0], "id": "wrong-scope-1", "revision": "an-unrelated-revision"}
        turn["evidence"].append(wrong_scope)
        wrong_target = {**self.episode["target"], "destination": "unapproved"}
        cases = [
            ({**self.route, "reuse_allowed": False}, "reuse_unapproved"),
            ({**self.route, "episode_id": "never-existed"}, "unknown_turn"),
            ({**self.route, "response": "not JSON"}, "invalid_decision"),
            (candidate(self.episode, self.number, target=wrong_target), "blocked_route"),
            (candidate(self.episode, self.number, action="ASK", target=None), "wrong_action"),
            (candidate(self.episode, self.number, reference=[*required, "unknown-record"]), "unknown_citation"),
            (candidate(self.episode, self.number, reference=[*required, "wrong-scope-1"]), "off_scope_evidence"),
            (candidate(self.episode, self.number, reference=[]), "missing_required_citation"),
        ]
        rows, audit, counts = compile_candidates(self.suite, b"".join(encode(entry) for entry, _ in cases))
        self.assertEqual(rows, b"")
        self.assertEqual(counts, dict.fromkeys((reason for _, reason in cases), 1))
        self.assertNotIn("raw_response", json.loads(audit.splitlines()[0]))

    def test_rejects_held_split_excluded_families_and_bad_labels(self):
        for split in ("heldout", "transfer"):
            with self.assertRaisesRegex(ValueError, "development suite"):
                load_training_suite(encode({**self.suite, "split": split}), EXCLUSIONS)
        with self.assertRaisesRegex(ValueError, "nonempty JSON array"):
            load_training_suite(encode(self.suite), b"[]")
        with self.assertRaisesRegex(ValueError, "excluded family"):
            load_training_suite(encode(self.suite), encode([self.episode["family"]]))
        self.episode["turns"][self.number - 1]["expected"]["action"] = "ASK"
        with self.assertRaisesRegex(ValueError, "disagrees with the gate"):
            compile_candidates(self.suite, encode(self.route))

    def test_cli_verify_pins_and_publish_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "candidates.jsonl"
            exclusions = root / "excluded.json"
            output = root / "output"
            raw = encode(self.route)
            candidates.write_bytes(raw)
            exclusions.write_bytes(EXCLUSIONS)
            command = [
                sys.executable,
                str(CLI),
                "--suite",
                str(FIXTURE),
                "--suite-sha256",
                digest(FIXTURE.read_bytes()),
                "--exclude-families",
                str(exclusions),
                "--exclude-families-sha256",
                digest(EXCLUSIONS),
                "--output-dir",
                str(output),
                "--candidates",
                str(candidates),
                "--candidates-sha256",
            ]
            result = subprocess.run([*command, "0" * 64], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("does not match its pin", result.stderr)
            self.assertFalse(output.exists())
            exclusions.write_bytes(b'["wrong-embargo"]')
            result = subprocess.run([*command, digest(raw)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("excluded.json SHA-256 does not match its pin", result.stderr)
            self.assertFalse(output.exists())
            exclusions.write_bytes(EXCLUSIONS)
            result = subprocess.run([*command, digest(raw)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                {path.name for path in output.iterdir()}, {"training.jsonl", "audit.jsonl", "receipt.json"}
            )
            receipt = json.loads((output / "receipt.json").read_bytes())
            self.assertEqual(receipt["training_rows"], 1)
            self.assertEqual(receipt["candidates_sha256"], digest(raw))
            self.assertEqual(receipt["excluded_families_sha256"], digest(EXCLUSIONS))
            self.assertEqual(receipt["outputs"]["training.jsonl"], digest((output / "training.jsonl").read_bytes()))
            with self.assertRaises(FileExistsError):
                publish_output(output, {"receipt.json": b"replacement"})
            self.assertEqual(json.loads((output / "receipt.json").read_bytes()), receipt)
        with self.assertRaisesRegex(ValueError, "outside the Halo checkout"):
            publish_output(REPO_ROOT / "competition" / ".should-not-be-created", {})


if __name__ == "__main__":
    unittest.main()
