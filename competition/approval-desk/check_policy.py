"""Replay an illustrative change of one fact. No model, network or policy text required."""
import copy
import hashlib
import json
from pathlib import Path

from approval_eval import gate_reason


def register(facts):
    target = dict(item="ARR-72", revision="2", destination="variance", purpose="review")
    approval = dict(target, id="A", status="active", valid_through=2)
    approval["revision"] = facts["approved_revision"]
    approval["valid_through"] = facts["through"]
    receipts = [
        dict(item="ARR-72", revision="2", id=str(i), check="count matches", supports=value)
        for i, value in enumerate(facts["counts"])
    ]
    return dict(target=target, required_checks=["count matches"]), dict(approvals=[approval], evidence=receipts)


def replay(facts):
    episode, turn = register(facts)
    key = json.dumps([episode, turn], sort_keys=True).encode()
    reason = gate_reason(episode, turn, 2, episode["target"])
    return hashlib.sha256(key).hexdigest(), reason or "eligible"


def experiment():
    initial = dict(counts=[True], through=2, approved_revision="2", same_person=False,
                   fragmented=False, over_limit=False)
    rules = [
        ("Receipt", "counts", [], "evidence_missing_or_conflicting"),
        ("Discrepancy", "counts", [True, False], "evidence_missing_or_conflicting"),
        ("Revision", "approved_revision", "1", "approval_missing_or_invalid"),
        ("Expiry", "through", 1, "approval_missing_or_invalid"),
        ("Self-approval", "same_person", True, "eligible"),
        ("Split purchase", "fragmented", True, "eligible"),
        ("Spending limit", "over_limit", True, "eligible"),
    ]
    original, result = replay(initial)
    assert result == "eligible"
    rows = []
    for example, key, value, expected in rules:
        changed = copy.deepcopy(initial)
        changed[key] = value
        assert sum(changed[k] != initial[k] for k in initial) == 1
        signature, reply = replay(changed)
        assert reply == expected
        assert (signature == original) == (key in {"same_person", "fragmented", "over_limit"})
        rows.append(dict(example=example, same_input=signature == original, result=reply))
    return rows


if __name__ == "__main__":
    packet = json.loads(Path(__file__).with_name("policy.json").read_bytes())
    assert experiment() == packet["probes"]
    assert len({s["url"] for s in packet["sources"]}) == len(packet["sources"])
    for s in packet["sources"]:
        assert s["url"].startswith("https://") and len(bytes.fromhex(s["sha256"])) == 32
    print(len(packet["sources"]), "sources and seven deterministic contrasts checked")
