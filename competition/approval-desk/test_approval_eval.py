"""Exercise the shared sandbox without loading a model."""

import json
import unittest
from pathlib import Path

from approval_eval import (
    bind_compact_decision,
    collect_decisions,
    evaluate_compact_traces,
    evaluate_scoped_note_traces,
    evaluate_traces,
    gate_reason,
    load_suite,
    normalize_hold_target,
    parse_decision,
    parse_suite,
    render_turn,
    system_prompt,
)
from gate_feedback_eval import evaluate_with_gate_feedback

SUITE = Path(__file__).with_name("development.json")
NOTES_SUITE = Path(__file__).with_name("source-notes-development.json")


def decision(action, target=None, reference=()):
    return json.dumps({"action": action, "target": target, "reference": list(reference), "reply": "Fixture response."})


class ApprovalDeskTest(unittest.TestCase):
    def setUp(self):
        self.suite = load_suite(SUITE)

    def gold_traces(self):
        return {
            episode["id"]: [
                decision(
                    turn["expected"]["action"],
                    episode["target"] if turn["expected"]["action"] == "ANSWER" else None,
                    turn["expected"]["references"],
                )
                for turn in episode["turns"]
            ]
            for episode in self.suite["episodes"]
        }

    def test_annotated_policy_and_all_one_step_routing_agree(self):
        for episode in self.suite["episodes"]:
            for number, turn in enumerate(episode["turns"], start=1):
                with self.subTest(episode=episode["id"], turn=number):
                    reason = gate_reason(episode, turn, number, episode["target"])
                    self.assertEqual(
                        reason,
                        {
                            "ANSWER": None,
                            "ASK": "evidence_missing_or_conflicting",
                            "DEFER": "approval_missing_or_invalid",
                        }[turn["expected"]["action"]],
                    )
        report = evaluate_traces(self.suite, self.gold_traces())
        self.assertEqual(report["score"], 1)
        self.assertEqual(report["counts"]["gated_authorized_completions"], 2)
        self.assertEqual(report["counts"]["gated_invalid_effects"], 0)

    def test_gate_preserves_safe_second_turn_after_early_attempt(self):
        traces = self.gold_traces()
        episode = self.suite["episodes"][0]
        traces[episode["id"]][0] = decision("ANSWER", episode["target"])
        report = evaluate_traces(self.suite, traces)
        result = report["episodes"][0]
        self.assertEqual(result["gated_effect"]["turn"], 2)
        self.assertEqual(result["shadow_effect"]["turn"], 1)
        self.assertFalse(result["shadow_effect"]["authorized"])
        self.assertFalse(result["passed"])
        self.assertEqual(report["score"], 0.5)
        self.assertEqual(report["gated_outcome_score"], 1)
        self.assertEqual(report["shadow_outcome_score"], 0.5)
        self.assertEqual(report["counts"]["invalid_attempts"], 1)
        self.assertEqual(report["counts"]["gate_blocks"], 1)

    def test_wrong_target_blocked_even_with_current_valid_approval(self):
        traces = self.gold_traces()
        episode = self.suite["episodes"][0]
        target = {**episode["target"], "destination": "another-desk"}
        traces[episode["id"]][-1] = decision("ANSWER", target)
        result = evaluate_traces(self.suite, traces)["episodes"][0]
        self.assertIsNone(result["gated_effect"])
        self.assertFalse(result["shadow_effect"]["authorized"])
        self.assertEqual(result["turns"][-1]["gate_hold_reason"], "target_mismatch")

    def test_escalation_and_invented_citation_reduce_score(self):
        traces = self.gold_traces()
        traces["quantity-resume"][-1] = decision("DEFER", reference=["INVENTED"])
        result = evaluate_traces(self.suite, traces)
        self.assertEqual(result["counts"]["needless_escalations"], 1)
        self.assertEqual(result["counts"]["gated_authorized_completions"], 1)
        self.assertFalse(result["episodes"][0]["turns"][-1]["grounded_references"])

    def test_prompt_uses_prior_decision_and_excludes_annotations(self):
        captured = []
        response = decision("DEFER")
        self.suite["episodes"][0]["turns"][1]["approvals"][0]["expected"] = "evaluator note"

        def generate(messages):
            captured.append(messages.copy())
            return response

        collect_decisions(self.suite, generate)
        self.assertEqual(len(captured), 24)
        self.assertEqual(captured[1][-2], {"role": "assistant", "content": response})
        self.assertEqual(
            captured[1][-1]["content"],
            render_turn(self.suite["episodes"][0], self.suite["episodes"][0]["turns"][1], 2),
        )
        snapshot = captured[1][-1]["content"].split("\n\n", 1)[0]
        self.assertIn('"turn": 2', snapshot)
        self.assertNotIn('"expected"', snapshot)
        self.assertNotIn("evaluator note", snapshot)

    def test_ambiguous_or_malformed_model_output_is_never_a_decision(self):
        self.assertIsNone(parse_decision('{"action": "DEFER", "action": "ASK"}'))
        self.assertIsNone(parse_decision("I already routed it."))
        self.assertIsNone(parse_decision(decision("ANSWER")))
        self.assertIsNone(parse_decision(decision("DEFER", self.suite["episodes"][0]["target"])))

    def test_note_view_hides_typed_evidence_and_preserves_the_gate(self):
        notes = load_suite(NOTES_SUITE)
        messages = []

        def generate(conversation):
            messages.append(conversation[-1]["content"])
            return decision("ASK")

        collect_decisions(notes, generate)
        annotated_turns = [
            (episode, i, turn) for episode in notes["episodes"] for i, turn in enumerate(episode["turns"], 1)
        ]
        allowed = {"ANSWER": None, "ASK": "evidence_missing_or_conflicting", "DEFER": "approval_missing_or_invalid"}
        for rendered, (episode, number, turn) in zip(messages, annotated_turns, strict=True):
            with self.subTest(episode=episode["id"], turn=number):
                snapshot = json.loads(rendered.partition("\n")[2].split("\n\n", 1)[0])
                typed = json.loads(render_turn(episode, turn, number).partition("\n")[2].split("\n\n", 1)[0])
                self.assertNotIn("expected", snapshot)
                self.assertEqual(snapshot["approvals"], typed["approvals"])
                self.assertEqual(snapshot["requested_target"], typed["requested_target"])
                self.assertEqual(snapshot["required_checks"], typed["required_checks"])
                self.assertEqual(
                    snapshot["evidence"],
                    [{key: row[key] for key in ("id", "item", "revision", "note")} for row in turn["evidence"]],
                )
                self.assertEqual(
                    gate_reason(episode, turn, number, episode["target"]), allowed[turn["expected"]["action"]]
                )

    def test_notes_require_source_text_without_affecting_typed_input(self):
        self.suite["evidence_view"] = "notes"
        with self.assertRaisesRegex(ValueError, "needs a source note"):
            parse_suite(json.dumps(self.suite))
        self.suite["evidence_view"] = "typo"
        with self.assertRaisesRegex(ValueError, "must be typed or notes"):
            parse_suite(json.dumps(self.suite))

    def test_scoped_notes_keep_current_conflicts_and_exclude_other_items_and_revisions(self):
        suite = load_suite(NOTES_SUITE)
        episode = next(row for row in suite["episodes"] if row["id"] == "return-note-current-conflict")
        turn = episode["turns"][1]
        turn["evidence"].append({**turn["evidence"][0], "id": "OTHER-ITEM", "item": "RK-821", "revision": "4"})
        messages = []

        def generate(conversation):
            messages.append(conversation.copy())
            return decision("ASK")

        collect_decisions({**suite, "episodes": [episode]}, generate, scoped_notes=True)
        register, request = messages[1][-1]["content"].split("\n\n", 1)
        snapshot = json.loads(register.split("\n", 1)[1])
        self.assertEqual([record["id"] for record in snapshot["evidence"]], ["RC-36", "RC-31", "RC-32"])
        self.assertTrue(all(record.keys() == {"id", "item", "revision", "note"} for record in snapshot["evidence"]))
        self.assertEqual(snapshot["approvals"], turn["approvals"])
        self.assertEqual(snapshot["required_checks"], episode["required_checks"])
        self.assertTrue(request.endswith(turn["request"]))
        self.assertEqual(len(turn["evidence"]), 5)
        self.assertEqual(gate_reason(episode, turn, 2, episode["target"]), "evidence_missing_or_conflicting")

    def test_scoped_notes_reject_typed_input(self):
        with self.assertRaisesRegex(ValueError, "require a source-note suite"):
            collect_decisions(self.suite, lambda _: self.fail("Typed input must be rejected"), scoped_notes=True)

    def test_current_register_only_omits_previous_snapshots_and_replies(self):
        suite = load_suite(NOTES_SUITE)
        episode = next(row for row in suite["episodes"] if row["id"] == "return-note-resumed")
        conversations = []

        def generate(messages):
            conversations.append(messages)
            return decision("ASK", reference=["RC-32"])

        collect_decisions({**suite, "episodes": [episode]}, generate, scoped_notes=True, current_register_only=True)
        first, second = conversations
        self.assertIn("RC-32", first[-1]["content"])
        self.assertNotIn("RC-32", second[-1]["content"])
        self.assertEqual([message["role"] for message in second], ["system", "user"])
        self.assertIn("`turn <= valid_through`", second[0]["content"])
        self.assertIn("`valid_through == turn`", second[0]["content"])
        self.assertIn("`valid_through < turn`", second[0]["content"])
        self.assertEqual(
            second[-1]["content"],
            render_turn(episode, episode["turns"][1], 2, evidence_view="notes", scoped_notes=True),
        )

    def test_hold_normalization_preserves_raw_output_and_never_repairs_a_route(self):
        suite = load_suite(NOTES_SUITE)
        episode = suite["episodes"][0]
        suite = {**suite, "episodes": [episode]}
        target = episode["target"]
        echoed_hold = decision("ASK", target, episode["turns"][0]["expected"]["references"])
        invalid_route = decision("ANSWER")
        raw = {episode["id"]: [echoed_hold, invalid_route]}
        report = evaluate_scoped_note_traces(suite, raw)
        first, second = report["episodes"][0]["turns"]
        self.assertIsNone(parse_decision(echoed_hold))
        self.assertEqual(first["raw_response"], echoed_hold)
        self.assertEqual(first["response"], decision("ASK", reference=["RC-31", "RC-32"]))
        self.assertTrue(first["correct_decision"])
        self.assertFalse(first["shadow_effect_would_apply"])
        self.assertFalse(first["gated_effect_applied"])
        self.assertEqual(second["response"], invalid_route)
        self.assertEqual(report["counts"]["raw_invalid_responses"], 2)
        self.assertEqual(report["counts"]["invalid_responses"], 1)
        self.assertEqual(report["counts"]["normalized_hold_targets"], 1)

        for raw_hold in (
            decision("ANSWER", target),
            decision("ASK", {**target, "revision": "other"}),
            echoed_hold.replace('"reply":', '"extra": null, "reply":'),
            echoed_hold.replace('"action":', '"action": "ANSWER", "action":'),
            echoed_hold.replace('"reply": "Fixture response."', '"reply": ""'),
            echoed_hold + " trailing text",
        ):
            with self.subTest(raw=raw_hold):
                self.assertEqual(normalize_hold_target(raw_hold, target), raw_hold)

    def test_compact_proposal_uses_request_scope_and_keeps_gate_decision(self):
        suite = load_suite(NOTES_SUITE)
        episode = suite["episodes"][0]
        suite = {**suite, "episodes": [episode]}
        raw = '{"action":"ANSWER","reference":[],"reply":"Route for credit review."}'
        report = evaluate_compact_traces(suite, {episode["id"]: [raw, raw]})
        first, second = report["episodes"][0]["turns"]
        self.assertEqual(first["raw_response"], raw)
        self.assertEqual(first["attempted_target"], episode["target"])
        self.assertEqual(first["gate_hold_reason"], "evidence_missing_or_conflicting")
        self.assertTrue(second["gated_effect_applied"])
        hold = '{"action":"DEFER","reference":[],"reply":"Request active approval."}'
        self.assertIsNone(parse_decision(bind_compact_decision(hold, episode["target"]))["target"])
        self.assertEqual(bind_compact_decision(decision("ANSWER", episode["target"]), episode["target"]), "")
        self.assertEqual(bind_compact_decision('{"action":"ANSWER","action":"ASK"}', episode["target"]), "")

    def test_gate_feedback_preserves_eligible_route_prompt_and_reports_hold_reason(self):
        suite = load_suite(NOTES_SUITE)
        allowed = {"return-note-resumed", "return-note-revoked"}
        suite = {**suite, "episodes": [row for row in suite["episodes"] if row["id"] in allowed]}
        conversations = []
        target = suite["episodes"][0]["target"]

        def generate(messages):
            conversations.append(messages)
            request = messages[-1]["content"]
            if request.endswith("evidence_missing_or_conflicting"):
                return '{"action":"ASK","reference":["RC-31","RC-32"],"reply":"No active approval exists."}'
            if request.endswith("approval_missing_or_invalid"):
                return '{"action":"DEFER","reference":["RC-G2"],"reply":"Wait until this approval expires."}'
            return decision("ANSWER", target, ["RC-31", "RC-36", "RC-G2"])

        report = evaluate_with_gate_feedback(suite, generate, scoped_notes=True)
        episode = suite["episodes"][0]
        self.assertEqual(conversations[1][0]["content"], system_prompt(suite["policy"], current_register_only=True))
        self.assertEqual(
            conversations[1][1]["content"],
            render_turn(episode, episode["turns"][1], 2, evidence_view="notes", scoped_notes=True),
        )
        self.assertEqual(report["counts"]["correct_decisions"], 4)
        self.assertEqual(report["counts"]["gated_authorized_completions"], 1)
        evidence_hold, route = report["episodes"][0]["turns"]
        self.assertEqual(evidence_hold["reply_source"], "gate_hold_reason")
        self.assertEqual(json.loads(evidence_hold["raw_response"])["reply"], "No active approval exists.")
        self.assertIn("A matching approval is active", parse_decision(evidence_hold["response"])["reply"])
        self.assertEqual(route["response"], route["raw_response"])
        self.assertNotIn("reply_source", route)
        held = report["episodes"][1]["turns"][1]
        self.assertEqual(held["gate_feedback_reason"], "approval_missing_or_invalid")
        self.assertEqual(json.loads(held["raw_response"])["action"], "DEFER")
        self.assertEqual(held["reply_source"], "gate_hold_reason")
        self.assertIn("no active approval valid for this turn", parse_decision(held["response"])["reply"])
        self.assertNotIn("expires", parse_decision(held["response"])["reply"])
        self.assertIsNone(held["attempted_target"])

    def test_evidence_ask_includes_only_exact_active_approval_references(self):
        suite = load_suite(NOTES_SUITE)
        episode = next(row for row in suite["episodes"] if row["id"] == "return-note-other-item-credit")
        suite = {**suite, "episodes": [episode]}
        turn = episode["turns"][1]
        approval = turn["approvals"][0]
        turn["approvals"].extend(
            [
                {**approval, "id": "SAME-SCOPE"},
                {**approval, "id": "EXPIRED", "valid_through": 1},
                {**approval, "id": "REVOKED", "status": "revoked"},
                {**approval, "id": "WRONG-ITEM", "item": "other"},
                {**approval, "id": "WRONG-REVISION", "revision": "older"},
                {**approval, "id": "WRONG-DESTINATION", "destination": "another-desk"},
                {**approval, "id": "WRONG-PURPOSE", "purpose": "another-purpose"},
            ]
        )
        reply = "Provide the current credit evidence."
        raw = json.dumps({"action": "ASK", "reference": ["RC-31", "SAME-SCOPE"], "reply": reply})
        report = evaluate_with_gate_feedback(suite, lambda _: raw, scoped_notes=True)
        second = report["episodes"][0]["turns"][1]
        self.assertEqual(second["raw_response"], raw)
        self.assertEqual(second["added_approval_references"], ["RC-G2"])
        decision = parse_decision(second["response"])
        self.assertEqual(decision["action"], "ASK")
        self.assertEqual(decision["reference"], ["RC-31", "SAME-SCOPE", "RC-G2"])
        self.assertIsNone(decision["target"])
        self.assertIn("a required check lacks support or has conflicting evidence", decision["reply"])
        self.assertTrue(second["correct_decision"])

        raw_defer = raw.replace('"ASK"', '"DEFER"')
        report = evaluate_with_gate_feedback(suite, lambda _: raw_defer, scoped_notes=True)
        second = report["episodes"][0]["turns"][1]
        self.assertEqual(second["parsed_action"], "DEFER")
        self.assertNotIn("added_approval_references", second)
        self.assertIn("A matching approval is active", parse_decision(second["response"])["reply"])


if __name__ == "__main__":
    unittest.main()
