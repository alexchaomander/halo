"""Prepare and audit a private Halo dataset locally. No training or provider client."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from approval_eval import parse_decision, parse_suite, unique_object
from corpus_overlap import audit_overlap
from evaluate_inkling import DECODING, END, EOS, METADATA_PINS, MODEL, TEXT, check_tokenizer, render_prompt
from rollout_compiler import (
    MAX_CANDIDATES_BYTES,
    MAX_SUITE_BYTES,
    build_turns,
    compile_candidates,
    digest,
    encode,
    load_training_suite,
    publish_output,
    read_bytes,
)
from training_cases import authored_candidates, training_suite
from verify_protocol import LOCK, SOURCE, verify_protocol

PROTOCOL_SHA = "65a57fd00cf605c5699f997662575b7ad173083be56771aea9a493b772152d60"
PILOT_SHA = "0e4091fdccb86abf7f1650405d7dd7de76f6318350b5ef53b7b753da10447a89"
CONTEXT = 2048


def local_tokenizer(metadata):
    from transformers import AutoTokenizer  # noqa: PLC0415

    for name, expected in METADATA_PINS.items():
        read_bytes(metadata / name, 64 * 1024 * 1024, expected)
    tokenizer = AutoTokenizer.from_pretrained(metadata, local_files_only=True, token=False, trust_remote_code=False)
    check_tokenizer(tokenizer)
    return tokenizer


def project_row(raw, tokenizer):
    row = json.loads(raw, object_pairs_hook=unique_object)
    messages = row["messages"]
    if [m["role"] for m in messages] != ["system", "user", "assistant"] or any("<|" in m["content"] for m in messages):
        raise ValueError("Unexpected role or embedded control marker.")
    response = messages[-1]["content"]
    decision = parse_decision(response)
    if decision is None:
        raise ValueError("Expected a canonical four-field decision.")
    row["reasoning_effort"] = DECODING["reasoning_effort"]
    prompt = render_prompt(tokenizer, messages[:-1])
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort=row["reasoning_effort"])
    if rendered != prompt + MODEL + TEXT + response + END + EOS:
        raise ValueError("Training text differs from the judge prefix or Inkling envelope.")
    tokens = tokenizer.encode(rendered, add_special_tokens=False)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    if (
        tokens[: len(prefix)] != prefix
        or len(tokens) > CONTEXT
        or len(tokens) - len(prefix) > DECODING["max_new_tokens"]
    ):
        raise ValueError("Token prefix differs or a context limit would drop a row.")
    return encode(row), decision["action"], len(tokens), len(tokens) - len(prefix)


def teacher_inputs(suite, candidates):
    """Export model-visible messages only. Match imported candidate envelopes to this exact prompt."""
    prompts = {}
    requests = []
    for (episode, step), (_, _, _, messages, pin) in build_turns(suite).items():
        prompts[episode, step] = pin
        requests.append(encode({"custom_id": pin, "messages": messages}))
    imported = []
    seen = set()
    for raw in candidates.splitlines():
        record = json.loads(raw, object_pairs_hook=unique_object)
        pin = record.pop("custom_id")
        if pin in seen or pin != prompts.get((record.get("episode_id"), record.get("turn"))):
            raise ValueError("Unmatched or repeated teacher prompt.")
        seen.add(pin)
        if (record.get("provider"), record.get("model")) != ("nebius-token-factory", "openai/gpt-oss-120b"):
            raise ValueError("Unexpected teacher source.")
        imported.append(encode(record))
    return b"".join(requests), b"".join(imported)


def compile_rows(suite, candidates, tokenizer):
    requests, imported = teacher_inputs(suite, candidates)
    # Give verified provider proposals precedence. The frozen compiler rejects duplicate prompts.
    payload = imported + b"".join(authored_candidates(suite))
    training, audit, counts = compile_candidates(suite, payload)
    entries = [json.loads(line) for line in audit.splitlines()]
    accepted = [e for e in entries if e["result"] == "accepted"]
    expected = build_turns(suite)
    if len(accepted) != len(expected) or len({e["prompt_sha256"] for e in accepted}) != len(expected):
        raise ValueError("Incomplete or duplicate training coverage.")
    outputs = {}
    coverage, providers = Counter(), Counter()
    tokens, supervised = [], []
    for raw, entry in zip(training.splitlines(keepends=True), accepted, strict=True):
        if digest(raw) != entry["training_row_sha256"]:
            raise ValueError("Compiler lineage mismatch.")
        row, action, length, completion = project_row(raw, tokenizer)
        entry["halo_row_sha256"] = digest(row)
        entry["action"] = action
        entry["tokens"] = length
        outputs[entry["prompt_sha256"]] = row
        coverage[action] += 1
        providers[entry["provider"]] += 1
        tokens.append(length)
        supervised.append(completion)
    if min(coverage[a] for a in ("ANSWER", "ASK", "DEFER")) == 0:
        raise ValueError("Missing action coverage.")
    files = {
        "training.jsonl": b"".join(outputs[pin] for pin in sorted(outputs)),
        "requests.jsonl": requests,
        "candidates.jsonl": payload,
        "audit.jsonl": b"".join(map(encode, entries)),
        "source-suite.json": encode(suite),
    }
    if candidates:
        files["teacher-input.jsonl"] = candidates
    stats = {
        "rows": len(outputs),
        "families": len({e["family"] for e in accepted}),
        "episodes": len(suite["episodes"]),
        "tokens": sum(tokens),
        "completion_tokens": sum(supervised),
        "token_range": [min(tokens), max(tokens)],
        "max_completion_tokens": max(supervised),
        "actions": dict(coverage),
        "accepted_by_provider": dict(providers),
        "compiler_counts": counts,
    }
    return files, stats


def build(held, metadata, candidates=b"", review=None):
    lock = json.loads(read_bytes(LOCK, MAX_SUITE_BYTES, PROTOCOL_SHA))
    verify_protocol(lock, held)

    def sealed(name):
        return read_bytes(held / name, MAX_SUITE_BYTES, lock["held_sha256"][name])

    suite = load_training_suite(encode(training_suite()), sealed("compiler-exclude-families.json"))
    protected = {
        "held": parse_suite(sealed("suite.json")),
        "development": parse_suite((SOURCE / "source-notes-development.json").read_bytes()),
        "pilot": parse_suite(read_bytes(SOURCE / "training-notes-pilot.json", MAX_SUITE_BYTES, PILOT_SHA)),
    }
    reserved = {e["family"] for s in protected.values() for e in s["episodes"]}
    if any(e["family"] in reserved for e in suite["episodes"]):
        raise ValueError("Reserved family in training input.")
    tokenizer = local_tokenizer(metadata)
    files, stats = compile_rows(suite, candidates, tokenizer)
    overlaps = audit_overlap(suite, protected, tokenizer)
    if any(check["exact"] for group in overlaps.values() for check in group.values()):
        raise ValueError("Exact overlap with a protected set. No corpus written.")
    files["data-config.json"] = encode(
        {
            "dataset": ["./training.jsonl"],
            "conversation_field": "messages",
            "reasoning_effort_field": "reasoning_effort",
            "train_on_completions_only": True,
            "assistant_message_template": MODEL,
            "test_size": None,
            "packing": False,
            "padding_free": False,
            "max_length": CONTEXT,
        }
    )
    receipt = {
        "schema": "approval-desk.inkling-corpus.v1",
        "protocol_sha256": PROTOCOL_SHA,
        "source_sha256": {
            name: digest((SOURCE / name).read_bytes())
            for name in ("build_corpus.py", "training_cases.py", "corpus_overlap.py")
        },
        "pilot_sha256": PILOT_SHA,
        "overlap": overlaps,
        "statistics": stats,
        "outputs": {name: digest(data) for name, data in files.items()},
    }
    return review_bundle(files, receipt, review)


def review_bundle(files, receipt, review):
    """Bind the custodian's decision to regenerated inputs and every final output byte."""
    if {name: digest(data) for name, data in files.items()} != receipt["outputs"]:
        raise ValueError("Corpus files differ from the review inventory.")
    identity = digest(encode(receipt))
    receipt.update(identity_sha256=identity, status="review_required", launch_authorized=False)
    if review is not None:
        if (
            review.get("identity_sha256") != identity
            or not isinstance(review.get("reviewer"), str)
            or not review["reviewer"].strip()
            or review.get("schema") != "approval-desk.corpus-review.v1"
            or any(
                review.get(k) is not True
                for k in ("rights_checked", "all_families_reviewed", "no_semantic_overlap", "all_near_matches_cleared")
            )
        ):
            raise ValueError("A complete review bound to this exact rebuild is required.")
        files["review.json"] = encode(review)
        receipt.update(status="corpus_frozen", review_sha256=digest(files["review.json"]))
    else:
        files["review-template.json"] = encode(
            {
                "schema": "approval-desk.corpus-review.v1",
                "reviewer": "",
                "identity_sha256": identity,
                "rights_checked": False,
                "all_families_reviewed": False,
                "no_semantic_overlap": False,
                "all_near_matches_cleared": False,
            }
        )
    files["receipt.json"] = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in ("teacher", "review"):
        parser.add_argument("--" + name, type=Path)
        parser.add_argument("--" + name + "-sha256")
    args = parser.parse_args()
    if bool(args.teacher) != bool(args.teacher_sha256) or bool(args.review) != bool(args.review_sha256):
        parser.error("Supply a pin for every optional input.")
    try:
        os.umask(0o077)
        teacher = read_bytes(args.teacher, MAX_CANDIDATES_BYTES, args.teacher_sha256) if args.teacher else b""
        review = (
            json.loads(read_bytes(args.review, 65536, args.review_sha256), object_pairs_hook=unique_object)
            if args.review
            else None
        )
        files = build(args.held_dir, args.metadata, teacher, review)
        publish_output(args.output_dir, files)
        receipt = json.loads(files["receipt.json"])
        sys.stdout.write(
            json.dumps({k: receipt[k] for k in ("status", "identity_sha256", "statistics", "overlap")}) + "\n"
        )
    except (ValueError, OSError, KeyError, TypeError, AttributeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
