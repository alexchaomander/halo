"""Train or score a registered Approval Desk arm from a clean Halo checkout."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from evaluate_inkling import MODEL_ID, MODEL_REVISION
from judge_eval import REPO_ROOT, SOURCE, publish_report, sha256_arg
from rollout_compiler import MAX_SUITE_BYTES, read_bytes
from verify_inkling_sft import INPUTS, RECIPE, TRAINER_SHA
from verify_protocol import LOCK, verify_protocol

LOCK_PIN = "65a57fd00cf605c5699f997662575b7ad173083be56771aea9a493b772152d60"
ASSETS = SOURCE / "submission-assets.json"
TRAINER = REPO_ROOT / "scripts/training/sft.py"
IMAGE_TRAINER = Path("/workspace/scripts/training/sft.py")
HALO_GPU_TYPES = ("H200", "B200", "B300")
RTX_PRO_6000 = "RTX PRO 6000"
BLACKWELL_EVAL_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
DEV_SUITE = SOURCE / "source-notes-development.json"


def emit_json(value):
    sys.stdout.write(json.dumps(value) + "\n")


def frozen_protocol():
    lock = json.loads(read_bytes(LOCK, MAX_SUITE_BYTES, LOCK_PIN))
    verify_protocol(lock, None)
    return lock


def load_assets(path):
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or set(data) != {"schema", "training_data", "evaluation_data", "adapter"}:
        raise ValueError("Expected the submission asset registry fields.")
    if data["schema"] != "approval-desk.submission-assets.v1":
        raise ValueError("Unsupported submission asset registry version.")
    for entry in (item for key, item in data.items() if key != "schema" and item is not None):
        if (
            not isinstance(entry, dict)
            or set(entry) != {"repo", "revision"}
            or not (
                re.fullmatch(r"[\w.-]+/[\w.-]+", entry["repo"], flags=re.ASCII)
                and re.fullmatch(r"[0-9a-f]{40}", entry["revision"])
            )
        ):
            raise ValueError("Assets must use Hub owner/name and full lowercase commit pins.")
    if data["adapter"] and data["adapter"]["repo"] == MODEL_ID:
        raise ValueError("The adapter must have its own Hub repository.")
    return data


def model_identity(model, assets):
    if model == MODEL_ID:
        return "base", {"repo": MODEL_ID, "revision": MODEL_REVISION}
    adapter = assets["adapter"]
    if adapter and model == adapter["repo"]:
        return "tuned", adapter
    raise ValueError("Specify the registered base model or the release-pinned adapter repository.")


def download_file(asset, name):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    return Path(hf_hub_download(asset["repo"], name, repo_type="dataset", revision=asset["revision"], token=False))


def data_bytes(asset, name, sha):
    return read_bytes(download_file(asset, name), MAX_SUITE_BYTES, sha)


def gpu_type(expected):
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError(f"Expected exactly one visible {expected} GPU.")
    device = torch.cuda.get_device_name(0)
    if expected not in device:
        raise ValueError(f"Expected exactly one visible {expected} GPU.")
    if expected == RTX_PRO_6000 and (
        torch.cuda.get_device_capability(0)[0] != 12 or torch.cuda.mem_get_info()[0] < 80 * 2**30
    ):
        raise ValueError("RTX evaluation requires Blackwell and at least 80 GiB free GPU memory.")
    return device


def new_scratch(path):
    if path is None:
        return Path(tempfile.mkdtemp(prefix="approval-desk-"))
    if os.path.lexists(path):
        raise ValueError("Choose a fresh output directory outside the checkout.")
    path = path.resolve()
    if path.is_relative_to(REPO_ROOT):
        raise ValueError("Choose a fresh output directory outside the checkout.")
    path.mkdir(mode=0o700)
    return path


def quiet_environment():
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(key, None)
    env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")
    return env


def train(args, lock, assets):
    started = time.monotonic()
    recipe = read_bytes(SOURCE / RECIPE, MAX_SUITE_BYTES, INPUTS[RECIPE])
    read_bytes(TRAINER, MAX_SUITE_BYTES, TRAINER_SHA)
    corpus = read_bytes(args.training_file, MAX_SUITE_BYTES, INPUTS["training.jsonl"]) if args.training_file else None
    ready = corpus is not None or assets["training_data"] is not None
    if not args.execute:
        emit_json(
            {
                "mode": "plan",
                "command": "train",
                "input_registered": ready,
                "seed": lock["training_seed"],
                "training_sha256": INPUTS["training.jsonl"],
                "recipe_sha256": INPUTS[RECIPE],
            }
        )
        return
    if not ready:
        raise ValueError("Register the public training dataset or supply the reviewed local training file.")
    read_bytes(IMAGE_TRAINER, MAX_SUITE_BYTES, TRAINER_SHA)
    device = gpu_type(args.hardware)
    if corpus is None:
        corpus = data_bytes(assets["training_data"], "training.jsonl", INPUTS["training.jsonl"])
    scratch = new_scratch(args.output_dir)
    (scratch / RECIPE).write_bytes(recipe)
    (scratch / "training.jsonl").write_bytes(corpus)
    command = [sys.executable, "-B", str(IMAGE_TRAINER), str(scratch / RECIPE)]
    env = quiet_environment()
    env["PYTHONPATH"] = str(IMAGE_TRAINER.parents[2])
    subprocess.run(command, check=True, cwd=scratch, env=env)
    checkpoint = scratch / "checkpoints/approval-desk-inkling-sft-v1/checkpoint-48"
    adapter_files = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        with (checkpoint / name).open("rb") as stream:
            if not os.fstat(stream.fileno()).st_size:
                raise ValueError(f"Empty trained adapter file {name}.")
            adapter_files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {
        "schema": "approval-desk.submission-training.v1",
        "model": lock["model"],
        "seed": lock["training_seed"],
        "inputs_sha256": INPUTS,
        "trainer_sha256": TRAINER_SHA,
        "protocol_sha256": LOCK_PIN,
        "registered_image": lock["image"],
        "command": command,
        "device": device,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "checkpoint": str(checkpoint),
        "adapter_sha256": adapter_files,
    }
    publish_report(scratch / "training-receipt.json", receipt)
    emit_json(receipt)


def evaluate(args, lock, assets):
    started = time.monotonic()
    arm, model = model_identity(args.model, assets)
    held_pins = lock["held_sha256"]
    registered_image = lock["image"] if args.hardware == "H200" else BLACKWELL_EVAL_IMAGE
    if not args.execute and not args.scripted_traces:
        emit_json(
            {
                "mode": "plan",
                "command": "eval",
                "arm": arm,
                "model": model,
                "seed": args.seed,
                "input_registered": assets["evaluation_data"] is not None,
                "suite_sha256": held_pins["suite.json"],
                "hardware": args.hardware,
                "registered_image": registered_image,
            }
        )
        return
    dataset = assets["evaluation_data"]
    device = None
    if not args.scripted_traces:
        if dataset is None:
            raise ValueError("Register a release-approved public evaluation dataset before executing.")
        device = gpu_type(args.hardware)
    output = new_scratch(args.output_dir)
    scratch = output / "inputs"
    scratch.mkdir(mode=0o700)
    command = [
        sys.executable,
        "-B",
        str(SOURCE / "judge_eval.py"),
        "--model",
        "inkling",
        "--arm",
        arm,
        "--seed",
        str(args.seed),
        "--output",
        str(output / "report.json"),
    ]
    if args.scripted_traces:
        suite = DEV_SUITE
        suite_pin = lock["source_sha256"][DEV_SUITE.name]
        exclusions = scratch / "exclusions.json"
        exclusions.write_text('["scripted-only-exclusion"]\n')
        exclusions_pin = hashlib.sha256(exclusions.read_bytes()).hexdigest()
        command += [
            "--scripted-traces",
            str(args.scripted_traces.resolve()),
            "--scripted-traces-sha256",
            args.traces_sha256,
        ]
    else:
        suite, exclusions = scratch / "suite.json", scratch / "evaluator-exclude-families.json"
        suite_pin, exclusions_pin = (held_pins[name] for name in (suite.name, exclusions.name))
        suite.write_bytes(data_bytes(dataset, suite.name, suite_pin))
        exclusions.write_bytes(data_bytes(dataset, exclusions.name, exclusions_pin))
        command.append("--run-model")
        if arm == "tuned":
            command += ["--adapter", model["repo"], "--adapter-revision", model["revision"]]
    command += [
        "--suite",
        str(suite),
        "--suite-sha256",
        suite_pin,
        "--exclude-families",
        str(exclusions),
        "--exclude-families-sha256",
        exclusions_pin,
    ]
    env = quiet_environment()
    if args.scripted_traces:
        env.update(HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
        command.insert(1, "-S")
    judge_started = time.monotonic()
    subprocess.run(command, check=True, cwd=REPO_ROOT, env=env)
    finished = time.monotonic()
    report = output / "report.json"
    if device is not None:
        with report.open("rb") as stream:
            report_pin = hashlib.file_digest(stream, "sha256").hexdigest()
        publish_report(
            output / "eval-receipt.json",
            {
                "schema": "approval-desk.submission-evaluation.v1",
                "arm": arm,
                "model": model,
                "seed": args.seed,
                "device": device,
                "command": command,
                "judge_seconds": round(finished - judge_started, 3),
                "elapsed_seconds": round(finished - started, 3),
                "report_sha256": report_pin,
                "registered_image": registered_image,
                "protocol_sha256": LOCK_PIN,
            },
        )
    sys.stderr.write(f"Full report: {report}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "eval"):
        cli = commands.add_parser(name)
        hardware_choices = HALO_GPU_TYPES if name == "train" else (*HALO_GPU_TYPES, RTX_PRO_6000)
        cli.add_argument("--hardware", choices=hardware_choices, default="H200")
        cli.add_argument("--output-dir", type=Path)
        cli.add_argument("--execute", action="store_true")
        if name == "train":
            cli.add_argument("--training-file", type=Path)
        else:
            cli.add_argument("--model", default=MODEL_ID)
            cli.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
            cli.add_argument("--scripted-traces", type=Path)
            cli.add_argument("--traces-sha256", type=sha256_arg)
    args = parser.parse_args()
    if args.command == "eval" and (
        bool(args.scripted_traces) != bool(args.traces_sha256) or (args.execute and args.scripted_traces)
    ):
        parser.error("Use either live evaluation or a digest-pinned scripted development trace.")
    try:
        runner = train if args.command == "train" else evaluate
        runner(args, frozen_protocol(), load_assets(args.assets))
    except (ValueError, OSError, KeyError, TypeError, ImportError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
