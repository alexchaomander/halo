"""Run a paired retention check outside the Approval Desk competition score."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from approval_eval import unique_object
from evaluate_inkling import CONFIG, DECODING, MODEL_ID, MODEL_REVISION, extract_final, prepare_runtime
from judge_eval import REPO_ROOT, SOURCE, adapter_identity, publish_report, sha256_arg
from rollout_compiler import MAX_SUITE_BYTES, read_bytes
from submission_run import ASSETS, HALO_GPU_TYPES, emit_json, frozen_protocol, gpu_type, load_assets, model_identity

PANEL = SOURCE / "general-retention-v1.json"
PANEL_SHA = "89bb7417376e824bec069616785d6dbe2caa06662a9c0ac8436ced6ba3f50bc8"
SCHEMA = "approval-desk.general-retention-report.v1"
SYSTEM = "Follow the user's reply instructions."
TOOL_INSTRUCTION = ' Return only JSON with keys "tool" and "arguments". Do not execute the tool.'
AREAS = ("instruction_following", "knowledge", "math", "tool_selection")


def load_cases():
    panel = json.loads(read_bytes(PANEL, MAX_SUITE_BYTES, PANEL_SHA), object_pairs_hook=unique_object)
    if panel["schema"] != "approval-desk.general-retention-panel.v1":
        raise ValueError("Unexpected retention panel schema.")
    cases = panel["cases"]
    if Counter(case["area"] for case in cases) != dict.fromkeys(AREAS, 6) or len({c["id"] for c in cases}) != 24:
        raise ValueError("Expected 24 distinct cases across four areas.")
    return cases


def messages(case):
    prompt = case["prompt"] + (TOOL_INSTRUCTION if case["area"] == "tool_selection" else "")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def score(case, raw):
    final, status = extract_final(raw)
    if status != "final_text":
        return False, status
    if case["area"] == "tool_selection":
        try:
            actual = json.loads(final, object_pairs_hook=unique_object)
        except ValueError:
            return False, "invalid_tool_json"
        # Canonical JSON distinguishes a boolean, a float and an integer.
        correct = json.dumps(actual, sort_keys=True) == json.dumps(case["expected"], sort_keys=True)
    else:
        correct = final == case["expected"]
    return correct, "pass" if correct else "incorrect"


def grade(cases, responses):
    if set(responses) != {case["id"] for case in cases} or not all(isinstance(r, str) for r in responses.values()):
        raise ValueError("Supply one native reply for every retention case.")
    outcomes = {}
    for case in cases:
        raw = responses[case["id"]]
        correct, status = score(case, raw)
        outcomes[case["id"]] = {"area": case["area"], "correct": correct, "status": status, "raw": raw}
    return outcomes


def compare(cases, base, tuned):
    if (base["arm"], tuned["arm"]) != ("base", "tuned") or base["mode"] not in ("scripted", "model"):
        raise ValueError("Expected one base report followed by one tuned report.")
    if base["mode"] == "model" and base["device"] != tuned["device"]:
        raise ValueError("Compare retention on the same device type.")
    for report in (base, tuned):
        if (report["schema"], report["panel_sha256"], report["mode"], report["seed"], report["decoding"]) != (
            SCHEMA,
            PANEL_SHA,
            base["mode"],
            42,
            DECODING,
        ):
            raise ValueError("Retention reports use different inputs, mode, seed or decoding.")
        outcomes = grade(cases, {key: row["raw"] for key, row in report["cases"].items()})
        if outcomes != report["cases"]:
            raise ValueError("Recorded grading does not replay.")
    results = {area: {"cases": 0, "base": 0, "tuned": 0, "gains": [], "regressions": []} for area in AREAS}
    for case in cases:
        key, area = case["id"], case["area"]
        left, right = [arm["cases"][key]["correct"] for arm in (base, tuned)]
        row = results[area]
        row["cases"] += 1
        row["base"] += left
        row["tuned"] += right
        if left != right:
            row["gains" if right else "regressions"].append(key)
    return results


def retention_model(args, assets):
    if args.local_adapter is None:
        if args.adapter_config_sha256 or args.adapter_weights_sha256:
            raise ValueError("Adapter file pins require --local-adapter.")
        arm, model = model_identity(args.model, assets)
        return arm, model, model["repo"] if arm == "tuned" else None, model["revision"] if arm == "tuned" else None
    if args.model != MODEL_ID or not args.local_adapter.is_dir():
        raise ValueError("A local adapter must be a directory for the registered base snapshot.")
    pins = adapter_identity(
        argparse.Namespace(
            arm="tuned",
            adapter=str(args.local_adapter.resolve()),
            adapter_revision=None,
            scripted_traces=None,
            adapter_config_sha256=args.adapter_config_sha256,
            adapter_weights_sha256=args.adapter_weights_sha256,
        )
    )["files_sha256"]
    return (
        "tuned",
        {"repo": MODEL_ID, "revision": MODEL_REVISION, "adapter_sha256": pins},
        str(args.local_adapter.resolve()),
        None,
    )


def verify_report_model(report, assets):
    actual = report["model"]
    local = actual.get("adapter_sha256")
    if local:
        if (
            actual != {"repo": MODEL_ID, "revision": MODEL_REVISION, "adapter_sha256": local}
            or report["arm"] != "tuned"
            or set(local) != {"adapter_config.json", "adapter_model.safetensors"}
        ):
            raise ValueError("Unexpected local adapter in retention report.")
        for value in local.values():
            sha256_arg(value)
    else:
        arm, model = model_identity(actual["repo"], assets)
        if (report["arm"], actual) != (arm, model):
            raise ValueError("Retention model does not match the registered arm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    commands = parser.add_subparsers(dest="command", required=True)
    trial = commands.add_parser("run")
    trial.add_argument("--model", default=MODEL_ID)
    trial.add_argument("--local-adapter", type=Path)
    trial.add_argument("--adapter-config-sha256", type=sha256_arg)
    trial.add_argument("--adapter-weights-sha256", type=sha256_arg)
    trial.add_argument("--hardware", choices=HALO_GPU_TYPES, default="H200")
    trial.add_argument("--output", type=Path)
    mode = trial.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--scripted-traces", type=Path)
    trial.add_argument("--traces-sha256", type=sha256_arg)
    paired = commands.add_parser("compare")
    for arm in ("base", "tuned"):
        paired.add_argument(f"--{arm}", type=Path, required=True)
        paired.add_argument(f"--{arm}-sha256", type=sha256_arg, required=True)
    args = parser.parse_args()
    try:
        cases = load_cases()
        assets = load_assets(args.assets)
        if args.command == "compare":
            reports = [
                json.loads(read_bytes(getattr(args, arm), MAX_SUITE_BYTES, getattr(args, f"{arm}_sha256")))
                for arm in ("base", "tuned")
            ]
            for report in reports:
                verify_report_model(report, assets)
            emit_json(
                {
                    "schema": "approval-desk.general-retention-comparison.v1",
                    "mode": reports[0]["mode"],
                    "panel_sha256": PANEL_SHA,
                    "areas": compare(cases, *reports),
                    "reports_sha256": {"base": args.base_sha256, "tuned": args.tuned_sha256},
                }
            )
            return
        frozen_protocol()
        arm, model, adapter, revision = retention_model(args, assets)
        if bool(args.scripted_traces) != bool(args.traces_sha256):
            raise ValueError("Use a SHA-256 pin with a scripted trace.")
        if not (args.execute or args.scripted_traces):
            emit_json({"mode": "plan", "model": model, "cases": len(cases), "panel_sha256": PANEL_SHA})
            return
        if (
            not args.output
            or os.path.lexists(args.output)
            or not args.output.parent.is_dir()
            or args.output.resolve().is_relative_to(REPO_ROOT)
        ):
            raise ValueError("Choose a new report path outside the checkout.")
        device = None
        if args.scripted_traces:
            raw = json.loads(read_bytes(args.scripted_traces, MAX_SUITE_BYTES, args.traces_sha256))
        else:
            device = gpu_type(args.hardware)
            import yaml  # noqa: PLC0415
            from transformers import set_seed  # noqa: PLC0415

            config = yaml.safe_load(CONFIG.read_bytes())
            set_seed(42)
            generate = prepare_runtime(config)[0](config, adapter, revision)
            raw = {case["id"]: generate(messages(case)) for case in cases}
        result = {
            "schema": SCHEMA,
            "mode": "model" if args.execute else "scripted",
            "arm": arm,
            "model": model,
            "device": device,
            "seed": 42,
            "panel_sha256": PANEL_SHA,
            "decoding": DECODING,
            "traces_sha256": args.traces_sha256,
            "cases": grade(cases, raw),
        }
        publish_report(args.output, result)
        emit_json({"output": str(args.output), "mode": result["mode"], "arm": arm})
    except (ValueError, OSError, KeyError, TypeError, ImportError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
