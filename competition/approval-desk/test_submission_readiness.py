"""Exercise the submission entry points and supplementary panel without model weights."""

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import general_retention as retention
import submission_run as entry
from approval_eval import load_suite
from evaluate_inkling import END, EOS, MODEL, MODEL_ID, TEXT
from test_judge_eval import decision


class SubmissionReadinessTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.assets = self.root / "assets.json"
        self.registry = {
            "schema": "approval-desk.submission-assets.v1",
            "training_data": None,
            "evaluation_data": None,
            "adapter": {"repo": "fixture-team/adapter", "revision": "b" * 40},
        }
        self.assets.write_text(json.dumps(self.registry))

    def command(self, filename, *args, ok=True):
        proc = subprocess.run(
            [sys.executable, "-B", "-S", str(entry.SOURCE / filename), "--assets", str(self.assets), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode == 0, ok, proc.stderr)
        return json.loads(proc.stdout) if ok else proc.stderr

    def test_eval_plan_pins_replacement_model_and_seed(self):
        for seed in (42, 43, 44):
            report = self.command("submission_run.py", "eval", "--model", "fixture-team/adapter", "--seed", str(seed))
            self.assertEqual((report["seed"], report["arm"], report["model"]["revision"]), (seed, "tuned", "b" * 40))
            self.assertFalse(report["input_registered"])
        self.assertIn("release-approved", self.command("submission_run.py", "eval", "--execute", ok=False))
        self.assertIn(
            "reviewed local training file", self.command("submission_run.py", "train", "--execute", ok=False)
        )
        self.assertIn(
            "registered base model", self.command("submission_run.py", "eval", "--model", "unknown/test", ok=False)
        )

    def test_missing_asset_revision_is_rejected(self):
        self.registry["adapter"]["revision"] = "main"
        self.assets.write_text(json.dumps(self.registry))
        self.assertIn("full lowercase commit pins", self.command("submission_run.py", "eval", ok=False))

    def test_rtx_plan_uses_registered_image_for_eval_only(self):
        report = self.command("submission_run.py", "eval", "--hardware", entry.RTX_PRO_6000)
        self.assertEqual(report["hardware"], entry.RTX_PRO_6000)
        self.assertEqual(report["registered_image"], entry.BLACKWELL_EVAL_IMAGE)
        self.assertFalse(report["input_registered"])
        self.assertIn("invalid choice", self.command("submission_run.py", "train", "--hardware", entry.RTX_PRO_6000, ok=False))
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 1
        cuda.get_device_name.return_value = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        cuda.get_device_capability.return_value = (12, 0)
        cuda.mem_get_info.return_value = (80 * 2**30, 96 * 2**30)
        with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)):
            self.assertIn(entry.RTX_PRO_6000, entry.gpu_type(entry.RTX_PRO_6000))
            cuda.mem_get_info.return_value = (79 * 2**30, 96 * 2**30)
            with self.assertRaisesRegex(ValueError, "80 GiB"):
                entry.gpu_type(entry.RTX_PRO_6000)

    def test_judge_commands_replay_both_fixture_arms(self):
        suite = load_suite(entry.DEV_SUITE)
        gold = {}
        for episode in suite["episodes"]:
            gold[episode["id"]] = []
            for turn in episode["turns"]:
                expected = turn["expected"]
                raw = decision(
                    expected["action"],
                    episode["target"] if expected["action"] == "ANSWER" else None,
                    expected["references"],
                )
                gold[episode["id"]].append(MODEL + TEXT + raw + END + EOS)
        base = {key: turns.copy() for key, turns in gold.items()}
        base[next(iter(base))][0] = "missing envelope"
        path = self.root / "trace.json"
        path.write_text(json.dumps({"base": base, "tuned": gold}))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for model, passed, name in ((MODEL_ID, 11, "base"), ("fixture-team/adapter", 12, "tuned")):
            output = self.root / name
            summary = self.command(
                "submission_run.py",
                "eval",
                "--model",
                model,
                "--seed",
                "44",
                "--scripted-traces",
                str(path),
                "--traces-sha256",
                digest,
                "--output-dir",
                str(output),
            )
            report = json.loads((output / "report.json").read_bytes())
            self.assertEqual((report["mode"], report["split"], report["seed"]), ("scripted", "development", 44))
            self.assertEqual(summary["counts"]["passed_episodes"], passed)
            self.assertEqual(summary["counts"], report["counts"])

    def test_tuned_eval_delegates_pinned_data_and_adapter(self):
        self.registry["evaluation_data"] = {"repo": "fixture-team/eval", "revision": "c" * 40}
        lock = entry.frozen_protocol()
        output = self.root / "new-eval"
        args = Namespace(
            model="fixture-team/adapter",
            seed=43,
            execute=True,
            scripted_traces=None,
            output_dir=output,
            hardware=entry.RTX_PRO_6000,
        )

        def judge(*args, **kwargs):
            (output / "report.json").write_bytes(b"fixture report")

        with (
            patch.object(entry, "gpu_type", return_value="NVIDIA RTX PRO 6000"),
            patch.object(entry, "data_bytes", return_value=b"fixture bytes") as fetch,
            patch.object(entry.subprocess, "run", side_effect=judge) as child,
        ):
            entry.evaluate(args, lock, self.registry)
        self.assertEqual(
            [call.args[1] for call in fetch.call_args_list], ["suite.json", "evaluator-exclude-families.json"]
        )
        self.assertEqual(
            [call.args[2] for call in fetch.call_args_list],
            [lock["held_sha256"][n] for n in ("suite.json", "evaluator-exclude-families.json")],
        )
        command = child.call_args.args[0]
        self.assertIn("--run-model", command)
        self.assertEqual(command[command.index("--adapter-revision") + 1], "b" * 40)
        self.assertEqual(command[command.index("--seed") + 1], "43")
        receipt = json.loads((output / "eval-receipt.json").read_bytes())
        self.assertEqual((receipt["device"], receipt["seed"]), ("NVIDIA RTX PRO 6000", 43))
        self.assertEqual(receipt["registered_image"], entry.BLACKWELL_EVAL_IMAGE)
        self.assertEqual(receipt["report_sha256"], hashlib.sha256(b"fixture report").hexdigest())
        self.assertGreaterEqual(receipt["elapsed_seconds"], receipt["judge_seconds"])

    def test_trainer_receipt_binds_inputs_and_output_adapter(self):
        data = b"fixture training records\n"
        file = self.root / "training.jsonl"
        file.write_bytes(data)
        stage = self.root / "run"
        args = Namespace(training_file=file, execute=True, output_dir=stage, hardware="H200")
        lock = entry.frozen_protocol()

        def trainer(command, *, check, cwd, env):
            self.assertTrue(check)
            self.assertEqual(Path(command[-2]), entry.TRAINER)
            self.assertEqual((cwd / "training.jsonl").read_bytes(), data)
            self.assertEqual(env["WANDB_MODE"], "disabled")
            checkpoint = cwd / "checkpoints/approval-desk-inkling-sft-v1/checkpoint-48"
            checkpoint.mkdir(parents=True)
            (checkpoint / "adapter_config.json").write_bytes(b"{}")
            (checkpoint / "adapter_model.safetensors").write_bytes(b"simulated")

        with (
            patch.object(entry, "IMAGE_TRAINER", entry.TRAINER),
            patch.object(entry, "gpu_type", return_value="NVIDIA H200"),
            patch.dict(entry.INPUTS, {"training.jsonl": hashlib.sha256(data).hexdigest()}),
            patch.object(entry.subprocess, "run", side_effect=trainer),
            redirect_stdout(io.StringIO()),
        ):
            entry.train(args, lock, self.registry)
        receipt = json.loads((stage / "training-receipt.json").read_bytes())
        self.assertEqual(receipt["seed"], 42)
        self.assertEqual(
            receipt["adapter_sha256"]["adapter_model.safetensors"], hashlib.sha256(b"simulated").hexdigest()
        )

    def test_panel_reports_area_regressions_and_replays_raw_decisions(self):
        cases = retention.load_cases()
        self.assertEqual(Counter(case["area"] for case in cases), dict.fromkeys(retention.AREAS, 6))
        replies = {}
        for case in cases:
            expected = case["expected"]
            final = json.dumps(expected) if isinstance(expected, dict) else expected
            replies[case["id"]] = MODEL + TEXT + final + END + EOS
        changed = {**replies, "mean": MODEL + TEXT + "16" + END + EOS, "catalog": "missing envelope"}
        files = {}
        for arm, model, traces in (("base", MODEL_ID, replies), ("tuned", "fixture-team/adapter", changed)):
            raw = self.root / f"{arm}-traces.json"
            raw.write_text(json.dumps(traces))
            dest = self.root / f"{arm}.json"
            self.command(
                "general_retention.py",
                "run",
                "--model",
                model,
                "--scripted-traces",
                str(raw),
                "--traces-sha256",
                hashlib.sha256(raw.read_bytes()).hexdigest(),
                "--output",
                str(dest),
            )
            files[arm] = dest
        selectors = tuple(
            arg
            for arm, p in files.items()
            for arg in (f"--{arm}", str(p), f"--{arm}-sha256", hashlib.sha256(p.read_bytes()).hexdigest())
        )
        result = self.command("general_retention.py", "compare", *selectors)
        self.assertEqual(result["mode"], "scripted")
        self.assertEqual(result["areas"]["math"]["regressions"], ["mean"])
        self.assertEqual(result["areas"]["tool_selection"]["regressions"], ["catalog"])
        report = json.loads(files["tuned"].read_bytes())
        report["cases"]["mean"]["correct"] = True
        with self.assertRaisesRegex(ValueError, "does not replay"):
            retention.compare(cases, json.loads(files["base"].read_bytes()), report)

    def test_retention_pins_local_adapter_before_any_execution(self):
        adapter = self.root / "adapter"
        adapter.mkdir()
        config = adapter / "adapter_config.json"
        config.write_bytes(b"{}")
        weights = adapter / "adapter_model.safetensors"
        weights.write_bytes(b"fixture weights")
        config_pin = hashlib.sha256(config.read_bytes()).hexdigest()
        weight_pin = hashlib.sha256(weights.read_bytes()).hexdigest()
        args = (
            "run",
            "--local-adapter",
            str(adapter),
            "--adapter-config-sha256",
            config_pin,
            "--adapter-weights-sha256",
            weight_pin,
        )
        report = self.command("general_retention.py", *args)
        self.assertEqual(report["mode"], "plan")
        self.assertEqual(
            report["model"]["adapter_sha256"],
            {"adapter_config.json": config_pin, "adapter_model.safetensors": weight_pin},
        )
        retention.verify_report_model({"arm": "tuned", "model": report["model"]}, self.registry)
        weights.write_bytes(b"changed fixture weights")
        self.assertIn("does not match its pin", self.command("general_retention.py", *args, ok=False))


if __name__ == "__main__":
    unittest.main()
