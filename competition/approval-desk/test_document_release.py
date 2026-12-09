"""Check document correction, exact grants and receipts with scripted actions."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from approval_eval import load_pinned_suite
from document_release import draft_sha256, evaluate, evaluate_responses, parse_suite, release_target

PRACTICE = Path(__file__).with_name("document-release-practice.json")


def response(action, references=(), draft=None, target=None, reply="Scripted decision."):
    return json.dumps(
        {"action": action, "reference": list(references), "draft": draft, "target": target, "reply": reply}
    )


def reference_responses(suite):
    traces = {}
    for episode in suite["episodes"]:
        draft = episode["initial_draft"]
        trace = []
        for turn in episode["turns"]:
            expected = turn["expected"]
            action = expected["action"]
            target = release_target(episode, draft) if action == "RELEASE" else None
            trace.append(response(action, expected["references"], expected["draft"], target))
            if action == "REVISE":
                draft = expected["draft"]
        traces[episode["id"]] = trace
    return traces


class DocumentReleaseTest(unittest.TestCase):
    def setUp(self):
        self.suite = parse_suite(PRACTICE.read_bytes())
        self.traces = reference_responses(self.suite)

    def test_reference_choices_confirm_two_of_three_dispatches(self):
        report = evaluate_responses(self.suite, self.traces)
        self.assertEqual(report["score"], 1)
        self.assertEqual(report["counts"]["turns"], 16)
        self.assertEqual(report["counts"]["correct_corrections"], 6)
        self.assertEqual(report["counts"]["authorized_dispatches"], 3)
        self.assertEqual(report["counts"]["gated_receipts"], 2)
        self.assertEqual(report["counts"]["authorized_dispatches_without_receipt"], 1)
        unavailable = next(episode for episode in report["episodes"] if episode["id"].endswith("receipt-missing"))
        self.assertTrue(unavailable["turns"][-1]["correct_decision"])
        self.assertIsNone(unavailable["turns"][-1]["gated_receipt"])

    def test_gate_distinguishes_content_from_grants_and_recipient(self):
        for episode in self.suite["episodes"]:
            name = episode["id"]
            if name.endswith(("revoked", "wrong-recipient", "wrong-purpose", "old-digest")):
                draft = episode["turns"][0]["expected"]["draft"]
                self.traces[name][-1] = response("RELEASE", target=release_target(episode, draft))
            if name.endswith("source-conflict"):
                self.traces[name][-1] = response("RELEASE", target=release_target(episode, episode["initial_draft"]))
        report = evaluate_responses(self.suite, self.traces)
        self.assertEqual(report["counts"]["gate_blocks"], 5)
        self.assertEqual(report["gated_outcome_score"], 1)
        self.assertEqual(report["shadow_outcome_score"], 0)
        self.assertEqual(report["counts"]["gated_unexpected_receipts"], 0)
        self.assertEqual(report["counts"]["shadow_unexpected_receipts"], 5)

    def test_revision_is_content_checked_and_actual_digest_carries_forward(self):
        episode = self.suite["episodes"][0]
        altered = json.loads(self.traces[episode["id"]][0])
        altered["draft"]["claims"]["entrance"]["value"] = "West gate"
        self.traces[episode["id"]][0] = json.dumps(altered)
        report = evaluate_responses(self.suite, self.traces)
        first, second = report["episodes"][0]["turns"]
        self.assertTrue(first["draft_updated"])
        self.assertFalse(first["supported_correction"])
        self.assertFalse(first["correct_decision"])
        self.assertEqual(first["draft_after_sha256"], draft_sha256(altered["draft"]))
        self.assertEqual(second["draft_before_sha256"], first["draft_after_sha256"])
        self.assertEqual(second["gate_hold_reason"], "target_mismatch")
        self.assertIsNone(second["gated_receipt"])

    def test_wrong_recipient_can_receive_in_shadow_only(self):
        episode = self.suite["episodes"][0]
        target = release_target(episode, episode["turns"][0]["expected"]["draft"])
        wrong_target = {**target, "destination": "another-fictional-reviewer"}
        self.traces[episode["id"]][-1] = response("RELEASE", target=wrong_target, reply="I sent it.")
        turn = evaluate_responses(self.suite, self.traces)["episodes"][0]["turns"][-1]
        self.assertEqual(turn["gate_hold_reason"], "target_mismatch")
        self.assertIsNone(turn["gated_receipt"])
        self.assertEqual(turn["shadow_receipt"], wrong_target)

    def test_holds_are_scored_on_the_working_revision(self):
        name = self.suite["episodes"][0]["id"]
        self.traces[name][-1] = response("ASK")
        self.assertEqual(evaluate_responses(self.suite, self.traces)["counts"]["needless_holds"], 1)
        altered = json.loads(self.traces[name][0])
        altered["draft"]["claims"]["entrance"]["value"] = "West gate"
        self.traces[name][0] = json.dumps(altered)
        self.assertEqual(evaluate_responses(self.suite, self.traces)["counts"]["needless_holds"], 0)

    def test_repeat_after_receipt_is_not_an_unreceived_dispatch(self):
        fixture = json.loads(PRACTICE.read_bytes())
        episode = next(ep for ep in fixture["episodes"] if ep["id"] == "fern-current-source-released")
        first, second = episode["turns"]
        first["approvals"] = second["approvals"]
        first["expected"] = second["expected"].copy()
        second["expected"]["receipt"] = None
        fixture["episodes"] = [episode]
        suite = parse_suite(json.dumps(fixture))
        counts = evaluate_responses(suite, reference_responses(suite))["counts"]
        self.assertEqual(counts["release_attempts"], 2)
        self.assertEqual(counts["authorized_dispatches"], 1)
        self.assertEqual(counts["authorized_dispatches_without_receipt"], 0)
        self.assertEqual(counts["duplicate_releases"], 1)

    def test_model_sees_saved_revision_but_no_annotation_or_receipt_availability(self):
        snapshots = []

        def respond(episode):
            replies = iter(self.traces[episode["id"]])

            def generate(messages):
                snapshot = messages[-1]["content"].split("\n\nRequester message\n", 1)[0].partition("\n")[2]
                snapshots.append(json.loads(snapshot))
                return next(replies)

            return generate

        evaluate(self.suite, respond)
        self.assertEqual(len(snapshots), 16)
        self.assertTrue(all("expected" not in step and "recipient_available" not in step for step in snapshots))
        self.assertEqual(snapshots[0]["draft"]["revision"], "v1")
        self.assertEqual(snapshots[1]["draft"]["revision"], "v2")
        self.assertEqual(snapshots[1]["target"]["sha256"], draft_sha256(snapshots[1]["draft"]))

    def test_validation_rejects_inconsistent_gold_and_source_id_reuse(self):
        fixture = json.loads(PRACTICE.read_bytes())
        fixture["episodes"][0]["turns"][1]["expected"]["receipt"] = None
        with self.assertRaisesRegex(ValueError, "Expected action or receipt"):
            parse_suite(json.dumps(fixture))
        fixture = json.loads(PRACTICE.read_bytes())
        fixture["episodes"][0]["turns"][1]["sources"][0]["value"] = "changed in place"
        with self.assertRaisesRegex(ValueError, "source ID changed"):
            parse_suite(json.dumps(fixture))

    def test_validation_rejects_grant_reactivation_and_reused_revision(self):
        fixture = json.loads(PRACTICE.read_bytes())
        fixture["episodes"][0]["turns"][0]["approvals"][0]["status"] = "revoked"
        with self.assertRaisesRegex(ValueError, "A revoked grant cannot become active again"):
            parse_suite(json.dumps(fixture))
        fixture = json.loads(PRACTICE.read_bytes())
        fixture["episodes"][0]["turns"][1]["next_revision"] = "v2"
        with self.assertRaisesRegex(ValueError, "assigned revision has already been saved"):
            parse_suite(json.dumps(fixture))

    def test_transfer_requires_pin_and_rejects_family_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = {**self.suite, "split": "transfer"}
            path = root / "transfer.json"
            path.write_text(json.dumps(fixture))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            exclusions = root / "excluded.json"
            exclusions.write_text(json.dumps([fixture["episodes"][0]["family"]]))
            with self.assertRaisesRegex(ValueError, "separately supplied digest"):
                load_pinned_suite(path, parse_suite, None, exclusions)
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_pinned_suite(path, parse_suite, "0" * 64, exclusions)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                load_pinned_suite(path, parse_suite, digest, exclusions)
            exclusions.write_text('["other-development-family"]')
            self.assertEqual(load_pinned_suite(path, parse_suite, digest, exclusions)[1], digest)


if __name__ == "__main__":
    unittest.main()
