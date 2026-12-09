"""Exercise the Jobs boundary with synthetic data, no Hub, GPU or model runtime."""

import base64
import hashlib
import json
import subprocess
import sys
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import hf_inkling_smoke as launcher
import hf_inkling_worker as worker


class InklingJobsTest(unittest.TestCase):
    def setUp(self):
        self.spec = launcher.build_job("team/private-smokes")
        self.argv = self.spec["argv"]

    def test_staged_job(self):
        self.assertEqual(self.spec, launcher.build_job("team/private-smokes"))
        self.assertEqual(self.argv.count("--dry-run"), 1)
        self.assertEqual(self.argv[-1], "job")
        self.assertEqual(self.argv[self.argv.index("--") - 1], launcher.IMAGE)
        for flag, value in {
            "--namespace": "team",
            "--flavor": "h200",
            "--attempts": "1",
            "--timeout": "30m",
            "--volume": "hf://buckets/team/private-smokes:/outputs:rw",
        }.items():
            self.assertEqual(self.argv[self.argv.index(flag) + 1], value)
        self.assertFalse(set(self.argv).intersection({"--token", "--secrets", "--env-file", "--detach"}))
        payload = base64.b64decode(self.argv[-3])
        self.assertEqual(hashlib.sha256(payload).hexdigest(), self.argv[-2])
        bundle = json.loads(zlib.decompress(payload))
        self.assertEqual(
            set(bundle["files"]), {"hf_inkling_worker.py", "evaluate_inkling.py", "inkling-smoke.yaml", "smoke.jsonl"}
        )
        self.assertNotIn("patches", bundle)
        self.assertEqual(len(bundle["files"]["smoke.jsonl"].splitlines()), 10)
        self.assertIn(worker.MODEL_REVISION, bundle["files"]["inkling-smoke.yaml"])
        self.assertIn(worker.MODEL_ID, bundle["files"]["inkling-smoke.yaml"])
        self.assertNotIn("Qwen", str(bundle))

    def test_invalid_inputs_never_reach_cli(self):
        for bucket in ("", "/bucket", "name/bucket:ro", "name/bucket/extra", "--name/bucket", "team/.."):
            with self.assertRaises(ValueError):
                launcher.build_job(bucket)
        with patch.dict(launcher.PINS, {"smoke.jsonl": "0" * 64}), self.assertRaisesRegex(ValueError, "Pin mismatch"):
            launcher.build_job("team/private")
        self.argv.remove("--dry-run")
        with patch.object(subprocess, "check_output") as call, self.assertRaisesRegex(ValueError, "dry-run"):
            launcher.dry_preflight(self.spec)
        call.assert_not_called()

    def test_bootstrap_round_trip_and_corruption(self):
        command = [sys.executable, "-I", "-B", *self.argv[self.argv.index("--") + 2 : -1], "unpack"]
        self.assertEqual(json.loads(subprocess.check_output(command))["input_sha256"], launcher.PINS)
        command[-2] = "0" * 64
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Bundle digest mismatch", result.stderr)

    def test_cpu_check_stops_before_resources(self):
        with (
            patch.object(worker, "digest", return_value=worker.TRAINER_SHA),
            patch.object(worker, "check_labels", return_value={"checked_rows": 10}) as labels,
            patch.object(worker, "require_resources") as resources,
            patch.object(subprocess, "run") as run,
        ):
            report = worker.run_smoke({}, Path("/metadata"))
        self.assertEqual(report, {"mode": "cpu-preflight", "checked_rows": 10})
        labels.assert_called_once_with(Path("/metadata"))
        resources.assert_not_called()
        run.assert_not_called()

    def test_trainer_and_mount_guard(self):
        with patch.object(worker, "digest", return_value="bad"), self.assertRaisesRegex(RuntimeError, "trainer"):
            worker.run_smoke({}, Path("/metadata"))
        with (
            patch.object(Path, "read_text", return_value="1 2 3 4 /other rw"),
            self.assertRaisesRegex(RuntimeError, "bucket"),
        ):
            worker.require_resources()

    def test_all_steps_required(self):
        state = {"global_step": 3, "log_history": [{"step": i, "loss": 1 / i} for i in range(1, 4)]}
        self.assertEqual(worker.check_losses(state), [1, 0.5, 1 / 3])
        for bad in (0, -1, float("nan"), float("inf")):
            state["log_history"][1]["loss"] = bad
            with self.assertRaisesRegex(ValueError, "loss"):
                worker.check_losses(state)
        state["log_history"][1] = {"step": 3, "loss": 1}
        with self.assertRaisesRegex(ValueError, "step"):
            worker.check_losses(state)

    def test_image_check_has_no_job_execution(self):
        with patch.object(subprocess, "run") as call:
            launcher.cpu_preflight(self.spec, Path.cwd())
        args = call.call_args.args[0]
        self.assertEqual(args[-2:], ["check", str(Path.cwd())])
        self.assertEqual(args[-3], self.spec["bundle_sha256"])
        self.assertNotIn("job", args)
        self.assertEqual(call.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(call.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
