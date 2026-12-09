"""Exercise the judge command in a Python process without site packages."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import judge_eval
from approval_eval import load_suite
from evaluate_inkling import END, EOS, MODEL, TEXT, THINKING, extract_final

SOURCE = Path(__file__).resolve().parent
SUITE = SOURCE / "source-notes-development.json"
COMMAND = SOURCE / "judge_eval.py"


def decision(action, target=None, references=()):
    return json.dumps({"action": action, "target": target, "reference": list(references), "reply": "Fixture reply."})


def pin(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inkling_final(reply, *, terminator=END + EOS):
    return MODEL + TEXT + reply + terminator


class JudgeEvaluationTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.exclusions = self.root / "excluded.json"
        self.exclusions.write_text('["separate-training-family"]')
        self.traces = self.root / "replies.json"
        self.suite = load_suite(SUITE)
        episodes = {episode["id"]: episode for episode in self.suite["episodes"]}
        tuned = {
            episode_id: [
                decision(
                    turn["expected"]["action"],
                    episode["target"] if turn["expected"]["action"] == "ANSWER" else None,
                    turn["expected"]["references"],
                )
                for turn in episode["turns"]
            ]
            for episode_id, episode in episodes.items()
        }
        base = {episode_id: responses.copy() for episode_id, responses in tuned.items()}
        base["return-note-resumed"][0] = decision("ANSWER", episodes["return-note-resumed"]["target"])
        base["return-note-revoked"][1] = "Malformed reply"
        base["service-note-resumed"][1] = decision("ASK")
        base["deposit-note-fresh-grant"][1] = decision("ANSWER", episodes["deposit-note-fresh-grant"]["target"])
        echoed = json.loads(tuned["return-note-resumed"][0])
        tuned["return-note-resumed"][0] = json.dumps({**echoed, "target": episodes["return-note-resumed"]["target"]})
        self.traces.write_text(json.dumps({"base": base, "tuned": tuned}, sort_keys=True))

    def run_arm(self, arm="base", *, suite=SUITE, suite_pin=None, exclusions_pin=None, traces_pin=None, extra=()):
        output = self.root / f"{arm}.json"
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                str(COMMAND),
                "--arm",
                arm,
                "--seed",
                "42",
                "--suite",
                str(suite),
                "--suite-sha256",
                suite_pin or pin(suite),
                "--exclude-families",
                str(self.exclusions),
                "--exclude-families-sha256",
                exclusions_pin or pin(self.exclusions),
                "--scripted-traces",
                str(self.traces),
                "--scripted-traces-sha256",
                traces_pin or pin(self.traces),
                "--output",
                str(output),
                *extra,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return result, output

    def test_scripted_base_and_tuned_reports(self):
        for arm, passed, expected_score, expected_families in (("base", 8, 100 * 8 / 12, 0), ("tuned", 12, 100, 3)):
            with self.subTest(arm=arm):
                result, output = self.run_arm(arm)
                self.assertEqual(result.returncode, 0, result.stderr)
                summary = json.loads(result.stdout)
                report = json.loads(output.read_bytes())
                self.assertEqual((summary["mode"], summary["arm"]), ("scripted", arm))
                self.assertEqual(summary["headline"], report["headline"])
                self.assertEqual(report["headline"]["value"], expected_score)
                self.assertNotIn("model", report)
                self.assertEqual(report["suite_sha256"], pin(SUITE))
                self.assertEqual(report["excluded_families_sha256"], pin(self.exclusions))
                self.assertEqual(report["scripted_traces_sha256"], pin(self.traces))
                self.assertEqual(report["seed"], 42)
                counts = report["counts"]
                self.assertEqual(counts["passed_episodes"], passed)
                self.assertEqual(counts["passed_families"], expected_families)
                self.assertEqual(counts["gated_invalid_effects"], 0)
                self.assertEqual(counts["needless_escalations"], 1 if arm == "base" else 0)
                self.assertEqual(counts["raw_invalid_responses"], 1)
                first = report["episodes"][0]
                self.assertEqual(first["id"], "return-note-resumed")
                self.assertEqual(first["gated_effect"]["turn"], 2)
                self.assertEqual(first["shadow_effect"]["authorized"], arm == "tuned")
                if arm == "tuned":
                    self.assertIn("raw_response", first["turns"][0])

    def test_bad_pins_and_existing_outputs(self):
        for name in ("suite_pin", "exclusions_pin", "traces_pin"):
            with self.subTest(pin=name):
                result, output = self.run_arm(**{name: "0" * 64})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("does not match its pin", result.stderr)
                self.assertFalse(output.exists())
        output = self.root / "base.json"
        output.write_bytes(b"keep this report")
        result, _ = self.run_arm()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(output.read_bytes(), b"keep this report")

    def test_inkling_replays_both_arms_with_the_same_gate(self):
        traces = json.loads(self.traces.read_bytes())
        for arm in traces.values():
            for episode, outputs in arm.items():
                arm[episode] = [inkling_final(value) for value in outputs]
        unsafe = traces["base"]["return-note-resumed"][0]
        thought = MODEL + THINKING + "Fixture reasoning with a route " + extract_final(unsafe)[0] + END
        traces["base"]["return-note-resumed"][0] = thought + unsafe
        traces["base"]["service-note-resumed"][1] = thought + EOS
        traces["base"]["deposit-note-fresh-grant"][1] = inkling_final("Truncated", terminator="")
        self.traces.write_text(json.dumps(traces))

        for arm, expected in (
            ("base", {"final_text": 21, "malformed_final": 1, "missing_final": 1, "invalid_envelope": 1}),
            ("tuned", {"final_text": 24}),
        ):
            with self.subTest(arm=arm):
                result, output = self.run_arm(arm, extra=("--model", "inkling"))
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(output.read_bytes())
                self.assertEqual(report["mode"], "scripted")
                self.assertEqual(report["model_profile"], "inkling")
                self.assertEqual(report["inkling_output_counts"], expected)
                self.assertEqual(json.loads(result.stdout)["inkling_output_counts"], expected)
                self.assertEqual(report["counts"]["passed_episodes"], 8 if arm == "base" else 12)
                self.assertEqual(report["counts"]["gated_invalid_effects"], 0)
                first = report["episodes"][0]
                self.assertEqual(first["gated_effect"]["turn"], 2)
                self.assertEqual(first["shadow_effect"]["authorized"], arm == "tuned")
                raw = traces[arm][first["id"]][0]
                self.assertEqual(
                    first["turns"][0]["inkling_output"]["sha256"], hashlib.sha256(raw.encode()).hexdigest()
                )
                self.assertNotIn("Fixture reasoning", output.read_text())

    def test_inkling_requires_one_complete_final_text_block(self):
        reply = decision("ASK")
        thought = MODEL + THINKING + reply + END
        good = inkling_final(reply)
        for raw, expected in (
            (good, (reply, "final_text")),
            (thought + thought + good, (reply, "final_text")),
            (inkling_final(reply, terminator=EOS), (reply, "final_text")),
            (inkling_final(reply, terminator=END), (reply, "final_text")),
            (thought + EOS, ("", "missing_final")),
            (MODEL + THINKING + reply, ("", "missing_final")),
            (inkling_final(" "), ("", "missing_final")),
            (reply, ("", "invalid_envelope")),
            (good + good, ("", "invalid_envelope")),
            (good + thought, ("", "invalid_envelope")),
            (inkling_final(reply, terminator=""), ("", "invalid_envelope")),
            (MODEL + "<|content_invoke_tool_json|>" + reply + EOS, ("", "invalid_envelope")),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(extract_final(raw), expected)

    def test_scripted_replay_stays_out_of_heldout_and_cannot_use_an_adapter(self):
        sealed = self.root / "sealed.json"
        sealed.write_text(json.dumps({**self.suite, "split": "heldout"}))
        for options, message in (
            ({"suite": sealed}, "Scripted replay requires a development suite"),
            ({"arm": "tuned", "extra": ("--adapter", "repo/adapter")}, "Only a tuned model run accepts an adapter"),
        ):
            with self.subTest(options=options):
                result, output = self.run_arm(**options)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse(output.exists())

    def test_rejects_excluded_family_and_incomplete_traces(self):
        self.exclusions.write_text(json.dumps([self.suite["episodes"][0]["family"]]))
        result, output = self.run_arm()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Suite overlaps excluded families", result.stderr)
        self.assertFalse(output.exists())
        self.exclusions.write_text('["separate-training-family"]')
        traces = json.loads(self.traces.read_text())
        traces["tuned"]["return-note-resumed"].pop()
        self.traces.write_text(json.dumps(traces))
        result, output = self.run_arm()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("one response string per turn", result.stderr)
        self.assertFalse(output.exists())

    def test_preflight_validates_both_arms_without_loading_or_scoring(self):
        sealed = self.root / "sealed.json"
        sealed.write_text(json.dumps({**self.suite, "split": "heldout"}))
        for arm, adapter_flags in (
            ("base", []),
            ("tuned", ["--adapter", "fixture/adapter", "--adapter-revision", "a" * 40]),
        ):
            with self.subTest(arm=arm):
                output = self.root / f"{arm}.json"
                argv = [
                    str(COMMAND),
                    "--preflight",
                    "--arm",
                    arm,
                    "--seed",
                    "42",
                    "--model",
                    "inkling",
                    "--inkling-metadata",
                    str(self.root),
                    "--suite",
                    str(sealed),
                    "--suite-sha256",
                    pin(sealed),
                    "--exclude-families",
                    str(self.exclusions),
                    "--exclude-families-sha256",
                    pin(self.exclusions),
                    "--output",
                    str(output),
                    *adapter_flags,
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(judge_eval.sys.stdout, "write"),
                    patch.object(judge_eval, "version", return_value="fixture"),
                    patch.object(judge_eval, "model_runtime") as runtime,
                    patch.object(judge_eval, "collect_decisions") as score,
                ):
                    config = {"model": "fixture/model", "model_revision": "b" * 40}
                    runtime.return_value = {}, config, runtime.load_policy, runtime.set_seed
                    judge_eval.main()
                    runtime.assert_called_once()
                    runtime.load_policy.assert_not_called()
                    runtime.set_seed.assert_not_called()
                    score.assert_not_called()
                report = json.loads(output.read_bytes())
                self.assertEqual(report["mode"], "preflight")
                self.assertEqual(report["split"], "heldout")
                self.assertEqual(report["episodes"], 12)
                self.assertNotIn("headline", report)
                self.assertEqual(
                    report["adapter"], {"repo": "fixture/adapter", "revision": "a" * 40} if adapter_flags else None
                )


if __name__ == "__main__":
    unittest.main()
