"""Run the base or adapted Qwen policy on a pinned Approval Desk suite."""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch
import yaml
from approval_eval import (
    collect_decisions,
    evaluate_compact_traces,
    evaluate_scoped_note_traces,
    evaluate_traces,
    load_pinned_suite,
    parse_suite,
)
from document_release import evaluate as evaluate_documents
from document_release import parse_suite as parse_document_suite
from gate_feedback_eval import evaluate_with_gate_feedback
from peft import PeftConfig, PeftModel
from transformers import AutoTokenizer, set_seed

from halo.model_loading.model_preparation import auto_load_model

CONFIG = Path(__file__).with_name("smoke.yaml")
MAX_NEW_TOKENS = 256


def load_policy(config, adapter, adapter_revision):
    source = config["model_name_or_path"]
    revision = config["model_revision"]
    if adapter:
        peft_config = PeftConfig.from_pretrained(adapter, revision=adapter_revision, token=False)
        if peft_config.base_model_name_or_path != source or peft_config.revision not in (None, revision):
            raise ValueError("The adapter base does not match the pinned Qwen snapshot.")

    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, token=False)
    model = auto_load_model(
        source,
        revision=revision,
        text_only=config["text_only_model"],
        dtype=torch.bfloat16,
        attn_implementation=config["attn_implementation"],
        token=False,
    ).to("cuda")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, revision=adapter_revision, is_trainable=False, token=False)
    model.eval()

    def generate(messages):
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            tokens = model.generate(
                **inputs, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=MAX_NEW_TOKENS
            )
        return tokenizer.decode(tokens[0, inputs["input_ids"].size(1) :], skip_special_tokens=True).strip()

    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", choices=("purchasing", "document-release"), default="purchasing")
    evidence = parser.add_mutually_exclusive_group()
    evidence.add_argument(
        "--typed-evidence-control", action="store_true", help="Show typed fields for a source-note suite."
    )
    evidence.add_argument(
        "--scoped-notes",
        action="store_true",
        help="Filter notes by target item and revision and normalize echoed hold targets.",
    )
    parser.add_argument(
        "--current-register-only",
        action="store_true",
        help="For purchasing, send each turn without conversation history and state the inclusive expiry rule.",
    )
    response = parser.add_mutually_exclusive_group()
    response.add_argument(
        "--compact-decisions",
        action="store_true",
        help="Have the model write action, references and reply while the evaluator binds the request target.",
    )
    response.add_argument(
        "--gate-feedback",
        action="store_true",
        help="Keep the routing prompt and show the gate hold reason to the model on held turns.",
    )
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--suite-sha256", help="Required for held-out or transfer evaluation.")
    parser.add_argument("--exclude-families", type=Path, help="JSON array of development and training family IDs.")
    parser.add_argument("--adapter", help="Local adapter directory or public Hub repository. Omit for the base.")
    parser.add_argument("--adapter-revision", help="Full commit SHA when using a public Hub adapter.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="New path for the per-case evidence JSON.")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory.")
    if (
        args.adapter
        and not Path(args.adapter).is_dir()
        and not re.fullmatch(r"[0-9a-f]{40}", args.adapter_revision or "")
    ):
        parser.error("A public Hub adapter needs a full commit SHA in --adapter-revision.")
    if args.adapter_revision and (not args.adapter or Path(args.adapter).is_dir()):
        parser.error("--adapter-revision is for public Hub adapters.")

    document_release = args.workflow == "document-release"
    if document_release and args.current_register_only:
        parser.error("--current-register-only is for the purchasing workflow.")
    if args.compact_decisions and not args.current_register_only:
        parser.error("--compact-decisions requires --current-register-only.")
    if args.gate_feedback and not args.current_register_only:
        parser.error("--gate-feedback requires --current-register-only.")
    try:
        suite, suite_digest = load_pinned_suite(
            args.suite,
            parse_document_suite if document_release else parse_suite,
            args.suite_sha256,
            args.exclude_families,
        )
    except (OSError, TypeError, KeyError, ValueError) as error:
        parser.error(str(error))
    if args.typed_evidence_control:
        if suite.get("evidence_view") != "notes":
            parser.error("--typed-evidence-control requires a source-note suite.")
        suite = {**suite, "evidence_view": "typed"}
    if args.scoped_notes and suite.get("evidence_view") != "notes":
        parser.error("--scoped-notes requires a source-note suite.")

    adapter_files = {}
    if args.adapter and Path(args.adapter).is_dir():
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            with (Path(args.adapter) / name).open("rb") as file:
                adapter_files[name] = hashlib.file_digest(file, "sha256").hexdigest()
    config = yaml.safe_load(CONFIG.read_text())
    set_seed(args.seed)
    started = time.monotonic()
    generate = load_policy(config, args.adapter, args.adapter_revision)
    if document_release:
        result = evaluate_documents(suite, lambda _: generate)
    elif args.gate_feedback:
        result = evaluate_with_gate_feedback(suite, generate, scoped_notes=args.scoped_notes)
    else:
        traces = collect_decisions(
            suite,
            generate,
            scoped_notes=args.scoped_notes,
            current_register_only=args.current_register_only,
            compact_decisions=args.compact_decisions,
        )
        score = evaluate_traces
        if args.compact_decisions:
            score = evaluate_compact_traces
        elif args.scoped_notes:
            score = evaluate_scoped_note_traces
        result = score(suite, traces)
    if not document_release:
        result["evidence_view"] = suite.get("evidence_view", "typed")
        result["scoped_notes"] = args.scoped_notes
        result["current_register_only"] = args.current_register_only
        result["compact_decisions"] = args.compact_decisions
        result["gate_feedback"] = args.gate_feedback
    arms = ["tuned-gated"] if args.adapter else ["prompted-base-shadow", "prompted-base-gated"]
    if args.gate_feedback:
        arms = ["tuned-gate-feedback"] if args.adapter else ["prompted-base-gate-feedback"]
    result.update(
        {
            "arms": arms,
            "suite_sha256": suite_digest,
            "workflow": suite["workflow"],
            "split": suite["split"],
            "model": config["model_name_or_path"],
            "model_revision": config["model_revision"],
            "adapter": args.adapter,
            "adapter_revision": args.adapter_revision,
            "local_adapter_sha256": adapter_files,
            "seed": args.seed,
            "decoding": {"method": "greedy", "max_new_tokens": MAX_NEW_TOKENS, "enable_thinking": False},
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
    )
    with args.output.open("x") as evidence:
        json.dump(result, evidence, indent=2)
        evidence.write("\n")
    sys.stdout.write(json.dumps({"score": result["score"], "counts": result["counts"]}) + "\n")


if __name__ == "__main__":
    main()
