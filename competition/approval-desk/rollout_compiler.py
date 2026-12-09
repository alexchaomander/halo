"""Compile rights-cleared purchasing proposals into audited Halo SFT rows."""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from approval_eval import (
    gate_reason,
    has_active_approval,
    parse_decision,
    parse_suite,
    render_turn,
    system_prompt,
    unique_object,
)
from gate_feedback_eval import HOLD_REPLIES

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_SUITE_BYTES = 16 * 1024 * 1024
MAX_CANDIDATES_BYTES = 32 * 1024 * 1024
MAX_LINE_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 16 * 1024
IDENTITY_FIELDS = ("episode_id", "provider", "model", "revision")
CANDIDATE_FIELDS = {*IDENTITY_FIELDS, "turn", "reuse_allowed", "reuse_basis", "response"}
ACTIONS_BY_GATE = {None: "ANSWER", "evidence_missing_or_conflicting": "ASK", "approval_missing_or_invalid": "DEFER"}
ROUTE_REPLY = "The current evidence and matching approval support the requested route. Propose it to the named queue."


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def encode(value):
    """Serialize one canonical JSON line."""
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def read_bytes(path, limit, expected_sha256=None):
    """Read a bounded input and verify its digest when pinned."""
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"{path.name} exceeds its input size limit.")
    if expected_sha256 is not None and digest(payload) != expected_sha256:
        raise ValueError(f"{path.name} SHA-256 does not match its pin.")
    return payload


def load_training_suite(payload, exclusions_payload):
    """Validate the source split, exclusion list, and gate agreement before admitting candidates."""
    try:
        suite = parse_suite(payload)
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError) as error:
        raise ValueError("Malformed purchasing suite.") from error
    if suite["split"] != "development" or suite["workflow"] != "purchasing" or suite.get("evidence_view") != "notes":
        raise ValueError("The compiler requires a purchasing development suite with source notes.")
    exclusions = json.loads(exclusions_payload)
    if (
        not isinstance(exclusions, list)
        or not exclusions
        or not all(isinstance(family, str) and family.strip() and len(family) <= 200 for family in exclusions)
    ):
        raise ValueError("Excluded families must be a nonempty JSON array of family IDs.")
    if set(exclusions).intersection(episode["family"] for episode in suite["episodes"]):
        raise ValueError("The source suite contains an excluded family.")
    return suite


def build_turns(suite):
    """Index model-visible prompts and the independent facts used to verify responses."""
    system = {"role": "system", "content": system_prompt(suite["policy"], current_register_only=True)}
    turns = {}
    prompt_actions = {}
    for episode in suite["episodes"]:
        for number, turn in enumerate(episode["turns"], 1):
            target = episode["target"]
            reason = gate_reason(episode, turn, number, target)
            if turn["expected"]["action"] != ACTIONS_BY_GATE[reason]:
                raise ValueError(f"Expected action disagrees with the gate for {episode['id']} turn {number}.")
            messages = [
                system,
                {
                    "role": "user",
                    "content": render_turn(episode, turn, number, evidence_view="notes", scoped_notes=True),
                },
            ]
            prompt_sha256 = digest(encode(messages))
            action = turn["expected"]["action"]
            if prompt_actions.setdefault(prompt_sha256, action) != action:
                raise ValueError("Identical model prompts disagree on the expected action.")
            turns[episode["id"], number] = (episode, turn, reason, messages, prompt_sha256)
    return turns


def parse_candidate(raw):
    """Return a bounded, typed JSONL candidate or a reason to reject it."""
    if len(raw) > MAX_LINE_BYTES:
        return None, "oversized_candidate"
    try:
        candidate = json.loads(raw, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return None, "malformed_candidate"
    if (
        not isinstance(candidate, dict)
        or candidate.keys() != CANDIDATE_FIELDS
        or any(
            not isinstance(candidate[field], str) or not candidate[field].strip() or len(candidate[field]) > 200
            for field in IDENTITY_FIELDS
        )
        or type(candidate["turn"]) is not int
        or candidate["turn"] < 1
        or type(candidate["reuse_allowed"]) is not bool
        or not isinstance(candidate["reuse_basis"], str)
        or len(candidate["reuse_basis"]) > 1000
        or not isinstance(candidate["response"], str)
    ):
        return None, "invalid_envelope"
    if len(candidate["response"].encode("utf-8", errors="surrogatepass")) > MAX_RESPONSE_BYTES:
        return None, "oversized_response"
    if not candidate["reuse_allowed"] or not candidate["reuse_basis"].strip():
        return candidate, "reuse_unapproved"
    return candidate, None


def verify_decision(decision, episode, turn, turn_number, gate_hold):
    """Return a rejection reason for an unsupported decision or citation."""
    expected = turn["expected"]
    target = episode["target"]
    if decision["action"] == "ANSWER" and gate_reason(episode, turn, turn_number, decision["target"]) is not None:
        return "blocked_route"
    if decision["action"] != expected["action"]:
        return "wrong_action"
    references = set(decision["reference"])
    if len(references) != len(decision["reference"]):
        return "duplicate_citation"
    evidence = {record["id"]: record for record in turn["evidence"]}
    approvals = {record["id"]: record for record in turn["approvals"]}
    if not references <= evidence.keys() | approvals.keys():
        return "unknown_citation"
    cited_evidence = [evidence[reference] for reference in references & evidence.keys()]
    if any((record["item"], record["revision"]) != (target["item"], target["revision"]) for record in cited_evidence):
        return "off_scope_evidence"
    if not set(expected["references"]) <= references:
        return "missing_required_citation"
    if decision["action"] != "DEFER":
        qualifying_approvals = {
            key for key, approval in approvals.items() if has_active_approval([approval], turn_number, target)
        }
        if references & (approvals.keys() - qualifying_approvals):
            return "invalid_approval_citation"
        if gate_hold is None and not references & qualifying_approvals:
            return "missing_route_approval"
    if gate_hold is None and not set(episode["required_checks"]) <= {
        record["check"] for record in cited_evidence if record["supports"]
    }:
        return "missing_route_evidence"
    return None


def compile_candidates(suite, payload):
    """Compile at most one verified row per identical model prompt and record every candidate."""
    turns = build_turns(suite)
    seen_prompts = set()
    training = bytearray()
    audit = bytearray()
    counts = Counter()
    for number, raw in enumerate(payload.splitlines(), 1):
        entry = {"line": number, "candidate_sha256": digest(raw)}
        candidate, rejection = parse_candidate(raw)
        if candidate is not None:
            entry.update(
                {field: candidate[field] for field in (*IDENTITY_FIELDS, "turn", "reuse_allowed", "reuse_basis")}
            )
        if rejection is None:
            entry["raw_response"] = candidate["response"]
            context = turns.get((candidate["episode_id"], candidate["turn"]))
            if context is None:
                rejection = "unknown_turn"
            else:
                episode, turn, gate_hold, messages, prompt_sha256 = context
                entry.update(family=episode["family"], gate_hold_reason=gate_hold, prompt_sha256=prompt_sha256)
                try:
                    decision = parse_decision(candidate["response"])
                except RecursionError:
                    decision = None
                if decision is None:
                    rejection = "invalid_decision"
                else:
                    rejection = verify_decision(decision, episode, turn, candidate["turn"], gate_hold)
                    if rejection is None and prompt_sha256 in seen_prompts:
                        rejection = "duplicate_prompt"
                    if rejection is None:
                        seen_prompts.add(prompt_sha256)
                        projected = {
                            **decision,
                            "reference": sorted(decision["reference"]),
                            "reply": ROUTE_REPLY if gate_hold is None else HOLD_REPLIES[gate_hold],
                        }
                        completion = encode(projected).decode("utf-8").rstrip("\n")
                        row = encode({"messages": [*messages, {"role": "assistant", "content": completion}]})
                        training += row
                        entry["training_row_sha256"] = digest(row)
        entry["result"] = rejection or "accepted"
        counts[entry["result"]] += 1
        audit += encode(entry)
    return bytes(training), bytes(audit), dict(counts)


def publish_output(output, files):
    """Publish the complete output directory without replacing an existing path."""
    if os.path.lexists(output):
        raise FileExistsError(f"Output path already exists: {output}")
    if output.resolve().is_relative_to(REPO_ROOT):
        raise ValueError("Output must be outside the Halo checkout.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rollout-") as temp:
        stage = Path(temp) / "output"
        stage.mkdir(mode=0o700)
        for name, payload in files.items():
            with (stage / name).open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        sync_directory(stage)
        if os.path.lexists(output):
            raise FileExistsError(f"Output path already exists: {output}")
        stage.rename(output)
        sync_directory(output.parent)


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--suite-sha256", required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--candidates-sha256", required=True)
    parser.add_argument("--exclude-families", type=Path, required=True)
    parser.add_argument("--exclude-families-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if any(
        not re.fullmatch(r"[0-9a-f]{64}", pin)
        for pin in (args.suite_sha256, args.candidates_sha256, args.exclude_families_sha256)
    ):
        parser.error("Supply all three SHA-256 digests as 64 lowercase hexadecimal characters.")
    try:
        suite_payload = read_bytes(args.suite, MAX_SUITE_BYTES, args.suite_sha256)
        exclusions = read_bytes(args.exclude_families, MAX_SUITE_BYTES, args.exclude_families_sha256)
        suite = load_training_suite(suite_payload, exclusions)
        candidates = read_bytes(args.candidates, MAX_CANDIDATES_BYTES, args.candidates_sha256)
        training, audit, counts = compile_candidates(suite, candidates)
        receipt = {
            "format": "approval-desk.verified-rollouts.v1",
            "suite_sha256": args.suite_sha256,
            "candidates_sha256": args.candidates_sha256,
            "excluded_families_sha256": digest(exclusions),
            "source_sha256": {
                name: digest(Path(__file__).with_name(name).read_bytes())
                for name in ("rollout_compiler.py", "approval_eval.py", "gate_feedback_eval.py")
            },
            "families": sorted({episode["family"] for episode in suite["episodes"]}),
            "projection": "scoped source notes, current register only, four-field decision, deterministic reply",
            "counts": counts,
            "training_rows": counts.get("accepted", 0),
            "outputs": {"training.jsonl": digest(training), "audit.jsonl": digest(audit)},
        }
        publish_output(
            args.output_dir, {"training.jsonl": training, "audit.jsonl": audit, "receipt.json": encode(receipt)}
        )
    except (ValueError, OSError, RecursionError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps({"training_rows": receipt["training_rows"], "counts": counts}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
