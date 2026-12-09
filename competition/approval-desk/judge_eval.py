"""Score one Approval Desk arm using pinned inputs and the shared approval gate."""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from approval_eval import (
    collect_decisions,
    evaluate_scoped_note_traces,
    parse_suite,
    system_prompt,
    unique_object,
)
from evaluate_inkling import CONFIG as INKLING_CONFIG
from evaluate_inkling import DECODING as INKLING_DECODING
from evaluate_inkling import extract_final, prepare_runtime
from rollout_compiler import MAX_SUITE_BYTES, read_bytes

SOURCE = Path(__file__).resolve().parent
REPO_ROOT = SOURCE.parents[1]


def sha256_arg(value):
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("Expected a full lowercase SHA-256 digest.")
    return value


def load_inputs(args):
    suite = parse_suite(read_bytes(args.suite, MAX_SUITE_BYTES, args.suite_sha256))
    if suite["workflow"] != "purchasing" or suite.get("evidence_view") != "notes":
        raise ValueError("The judge evaluation requires a purchasing notes suite.")
    eligible_splits = ("development",) if args.scripted_traces else ("development", "heldout")
    if suite["split"] not in eligible_splits:
        raise ValueError("Scripted replay requires a development suite. Model runs accept development or heldout.")
    excluded = json.loads(read_bytes(args.exclude_families, MAX_SUITE_BYTES, args.exclude_families_sha256))
    if not isinstance(excluded, list) or not excluded or not all(isinstance(x, str) and x.strip() for x in excluded):
        raise ValueError("Excluded families must be a nonempty JSON array of family IDs.")
    overlap = {episode["family"] for episode in suite["episodes"]}.intersection(excluded)
    if overlap:
        raise ValueError(f"Suite overlaps excluded families: {', '.join(sorted(overlap))}.")
    return suite


def scripted_generator(suite, args):
    payload = read_bytes(args.scripted_traces, MAX_SUITE_BYTES, args.scripted_traces_sha256)
    arms = json.loads(payload, object_pairs_hook=unique_object)
    if not isinstance(arms, dict) or arms.keys() != {"base", "tuned"}:
        raise ValueError("Scripted traces must contain base and tuned arms.")
    expected = {episode["id"]: len(episode["turns"]) for episode in suite["episodes"]}
    for arm, traces in arms.items():
        if not isinstance(traces, dict) or traces.keys() != expected.keys():
            raise ValueError(f"Scripted {arm} episode IDs must match the suite.")
        for episode_id, responses in traces.items():
            if (
                not isinstance(responses, list)
                or len(responses) != expected[episode_id]
                or not all(isinstance(response, str) for response in responses)
            ):
                raise ValueError(f"Scripted {arm} needs one response string per turn of {episode_id}.")
    replies = iter(raw for episode_id in expected for raw in arms[args.arm][episode_id])
    return lambda _messages: next(replies)


def adapter_identity(args):
    local_pins = {
        "adapter_config.json": args.adapter_config_sha256,
        "adapter_model.safetensors": args.adapter_weights_sha256,
    }
    if args.scripted_traces or args.arm == "base":
        if args.adapter or args.adapter_revision or any(local_pins.values()):
            raise ValueError("Only a tuned model run accepts an adapter and its pins.")
        return None
    if not args.adapter:
        raise ValueError("A tuned model run requires --adapter.")
    directory = Path(args.adapter)
    if directory.is_dir():
        if args.adapter_revision or not all(local_pins.values()):
            raise ValueError("A local adapter requires config and weights SHA-256 pins.")
        for name, pin in local_pins.items():
            with (directory / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != pin:
                    raise ValueError(f"Local {name} does not match its pin.")
        return {"files_sha256": local_pins}
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.adapter)
        or not re.fullmatch(r"[0-9a-f]{40}", args.adapter_revision or "")
        or any(local_pins.values())
    ):
        raise ValueError("A Hub adapter requires owner/name and a full commit SHA in --adapter-revision.")
    return {"repo": args.adapter, "revision": args.adapter_revision}


def model_runtime(args):
    # The Halo image dependencies are optional for scripted fixture replay.
    import yaml  # noqa: PLC0415
    from transformers import set_seed  # noqa: PLC0415

    if args.model == "inkling":
        config_bytes = INKLING_CONFIG.read_bytes()
        config = yaml.safe_load(config_bytes)
        load_policy, extra = prepare_runtime(config, args.inkling_metadata)
        decoding = INKLING_DECODING
    else:
        from evaluate_qwen import CONFIG, MAX_NEW_TOKENS, load_policy  # noqa: PLC0415

        config_bytes = CONFIG.read_bytes()
        config = yaml.safe_load(config_bytes)
        decoding = {"method": "greedy", "max_new_tokens": MAX_NEW_TOKENS, "enable_thinking": False}
        extra = {}
    identity = {
        "model": config["model_name_or_path"],
        "model_revision": config["model_revision"],
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "decoding": decoding,
        **extra,
    }
    if not re.fullmatch(r"[0-9a-f]{40}", identity["model_revision"]):
        raise ValueError("The base model and tokenizer require a full snapshot commit.")
    return config, identity, load_policy, set_seed


def evaluate_inkling_traces(suite, traces):
    """Project final text into the shared scorer and retain per-turn envelope diagnostics."""
    extracted = {episode: [extract_final(raw) for raw in replies] for episode, replies in traces.items()}
    report = evaluate_scoped_note_traces(
        suite, {episode: [final for final, _ in replies] for episode, replies in extracted.items()}
    )
    counts = Counter()
    for episode in report["episodes"]:
        episode_id = episode["id"]
        for turn, raw, (_, status) in zip(episode["turns"], traces[episode_id], extracted[episode_id], strict=True):
            if status == "final_text" and turn["parsed_action"] is None:
                status = "malformed_final"
            counts[status] += 1
            turn["inkling_output"] = {"status": status, "sha256": hashlib.sha256(raw.encode()).hexdigest()}
    report["inkling_output_counts"] = dict(counts)
    return report


def publish_report(path, report):
    with tempfile.TemporaryDirectory(prefix=".approval-eval-", dir=path.parent) as staging:
        complete = Path(staging) / "report.json"
        complete.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        complete.chmod(0o600)
        os.link(complete, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("base", "tuned"), required=True)
    parser.add_argument("--model", choices=("qwen", "inkling"), default="qwen")
    parser.add_argument("--inkling-metadata", type=Path, help="Directory of pinned metadata for Inkling preflight.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-model", action="store_true", help="Load the model and run CUDA inference.")
    source.add_argument(
        "--preflight", action="store_true", help="Check inputs and runtime imports without loading models."
    )
    source.add_argument("--scripted-traces", type=Path, help="Replay replies on a development fixture without models.")
    parser.add_argument("--scripted-traces-sha256", type=sha256_arg)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--suite-sha256", type=sha256_arg, required=True)
    parser.add_argument("--exclude-families", type=Path, required=True)
    parser.add_argument("--exclude-families-sha256", type=sha256_arg, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--adapter", help="Local adapter directory or public Hub repository for a tuned model run.")
    parser.add_argument("--adapter-revision", help="Full commit SHA for a public Hub adapter.")
    parser.add_argument("--adapter-config-sha256", type=sha256_arg)
    parser.add_argument("--adapter-weights-sha256", type=sha256_arg)
    parser.add_argument("--output", type=Path, required=True, help="New report path outside this checkout.")
    args = parser.parse_args()
    if bool(args.scripted_traces) != bool(args.scripted_traces_sha256):
        parser.error("Supply --scripted-traces and --scripted-traces-sha256 together.")
    if bool(args.inkling_metadata) != (args.model == "inkling" and args.preflight):
        parser.error("--inkling-metadata is required and only permitted in Inkling preflight.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32).")
    if (
        os.path.lexists(args.output)
        or not args.output.parent.is_dir()
        or args.output.resolve().is_relative_to(REPO_ROOT)
    ):
        parser.error("--output must be a new file in an existing directory outside this checkout.")

    try:
        suite = load_inputs(args)
        adapter = adapter_identity(args)
        identity = {
            "arm": args.arm,
            "model_profile": args.model,
            "seed": args.seed,
            "split": suite["split"],
            "suite_sha256": args.suite_sha256,
            "excluded_families_sha256": args.exclude_families_sha256,
            "scorer_sha256": hashlib.sha256((SOURCE / "approval_eval.py").read_bytes()).hexdigest(),
            "system_prompt_sha256": hashlib.sha256(
                system_prompt(suite["policy"], current_register_only=True).encode()
            ).hexdigest(),
        }
        if args.model == "inkling":
            identity["output_parser_sha256"] = hashlib.sha256(
                (SOURCE / "evaluate_inkling.py").read_bytes()
            ).hexdigest()
        started = time.monotonic()
        if args.preflight:
            _, runtime, _, _ = model_runtime(args)
            report = {
                "schema": "approval-desk.judge-preflight.v1",
                "mode": "preflight",
                **identity,
                **runtime,
                "adapter": adapter,
                "packages": {name: version(name) for name in ("torch", "transformers", "peft", "PyYAML")},
                "episodes": len(suite["episodes"]),
                "families": len({episode["family"] for episode in suite["episodes"]}),
            }
            publish_report(args.output, report)
            sys.stdout.write(json.dumps(report) + "\n")
            return
        if args.scripted_traces:
            generate = scripted_generator(suite, args)
            provenance = {"mode": "scripted", "scripted_traces_sha256": args.scripted_traces_sha256}
        else:
            config, provenance, load_policy, set_seed = model_runtime(args)
            set_seed(args.seed)
            generate = load_policy(config, args.adapter, args.adapter_revision)
            provenance.update(mode="model", adapter=adapter)
        traces = collect_decisions(suite, generate, scoped_notes=True, current_register_only=True)
        if args.model == "inkling":
            report = evaluate_inkling_traces(suite, traces)
        else:
            report = evaluate_scoped_note_traces(suite, traces)
        counts = report["counts"]
        headline = {
            "metric": "fully_correct_episodes",
            "unit": "percent",
            "value": 100 * counts["passed_episodes"] / counts["episodes"],
        }
        report.update(
            schema="approval-desk.judge-evaluation.v1",
            **provenance,
            **identity,
            headline=headline,
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
        publish_report(args.output, report)
    except (ImportError, OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        parser.error(str(error))
    summary = {"arm": args.arm, "mode": provenance["mode"], "headline": headline, "counts": counts}
    if args.model == "inkling":
        summary["inkling_output_counts"] = report["inkling_output_counts"]
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
