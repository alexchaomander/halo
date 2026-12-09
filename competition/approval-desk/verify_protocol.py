"""Verify the frozen comparison without scoring a case or contacting a provider."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from approval_eval import parse_suite, render_turn, system_prompt
from evaluate_inkling import DECODING, METADATA_PINS, MODEL_ID, MODEL_REVISION
from hf_inkling_smoke import IMAGE

SOURCE = Path(__file__).resolve().parent
LOCK = SOURCE / "research-protocol-v1.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def render_identity(suite):
    """Hash the ordered, pre-template model observations without saving case content."""
    system = system_prompt(suite["policy"], current_register_only=True)
    observations = hashlib.sha256()
    for episode in suite["episodes"]:
        for index, turn in enumerate(episode["turns"], 1):
            user = render_turn(episode, turn, index, evidence_view="notes", scoped_notes=True)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            observations.update((json.dumps(messages, sort_keys=True, separators=(",", ":")) + "\n").encode())
    return {"system_prompt_sha256": sha(system.encode()), "messages_sha256": observations.hexdigest()}


def verify_protocol(lock, held):
    for name, expected in lock["source_sha256"].items():
        if sha((SOURCE / name).read_bytes()) != expected:
            raise ValueError(f"Changed comparison input: {name}")
    if lock["model"] != {"id": MODEL_ID, "revision": MODEL_REVISION, "metadata_sha256": METADATA_PINS}:
        raise ValueError("Model identity mismatch.")
    if lock["decoding"] != DECODING or lock["image"] != IMAGE:
        raise ValueError("Decoding or image mismatch.")
    if held is None:
        return
    files = {}
    for name, expected in lock["held_sha256"].items():
        files[name] = (held / name).read_bytes()
        if sha(files[name]) != expected:
            raise ValueError(f"Changed held input: {name}")
    suite = parse_suite(files["suite.json"])
    families = {episode["family"] for episode in suite["episodes"]}
    if (suite["split"], suite["workflow"], suite["evidence_view"]) != ("heldout", "purchasing", "notes"):
        raise ValueError("Wrong held split.")
    if families.intersection(json.loads(files["evaluator-exclude-families.json"])) or not families.issubset(
        json.loads(files["compiler-exclude-families.json"])
    ):
        raise ValueError("Incorrect family exclusions.")
    size = {
        "episodes": len(suite["episodes"]),
        "families": len(families),
        "turns": sum(len(episode["turns"]) for episode in suite["episodes"]),
    }
    if size != lock["size"] or render_identity(suite) != lock["observations"]:
        raise ValueError("Held observations changed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-dir", type=Path, help="Also verify the custodian's four sealed inputs.")
    parser.add_argument("--lock-sha256", required=True, help="Original lock digest recorded at freeze.")
    args = parser.parse_args()
    try:
        data = LOCK.read_bytes()
        if sha(data) != args.lock_sha256:
            raise ValueError("Protocol lock changed.")
        lock = json.loads(data)
        verify_protocol(lock, args.held_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    sys.stdout.write(
        json.dumps({"protocol": lock["schema"], "sources_verified": True, "held_inputs_verified": bool(args.held_dir)})
        + "\n"
    )


if __name__ == "__main__":
    main()
