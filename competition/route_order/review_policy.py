"""Replay agreement-based review policies. Python standard library, no model calls.

Run from the directory with the predictions. Supply the local dataset directory.
Outputs descriptive operating points and optionally compact browser cases.
"""
import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path

ORDERS = list(itertools.permutations(range(3)))
CYCLIC = (0, 3, 4)
REVERSE = (1, 2, 5)
KEYS = dict(base="base", candidate="combinedrobust", single="combinedraw",
            mean="combinedaverage", random="combinedrandom", fixed="combinedfixed")
DATA_SHA = "6a42272324d669e72785a87cd64d2b7bb37097bba86d457bfe2513a3febf7cf0"


def make_cases(data, report, seed=2101):
    raw = (Path(data) / "confirm.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("unexpected evaluation data")
    rows = list(map(json.loads, raw.splitlines()))
    assert len(rows) == 628
    cases = []
    for i, row in enumerate(rows):
        routed = {}
        for alias, key in KEYS.items():
            if seed != 2101 and alias not in ("base", "candidate"):
                continue
            score = report["scores"][f"{key}-{seed}"]
            assert score["count"] == len(score["predictions"]) == 6 * len(rows)
            letters = [x[0] for x in score["predictions"][6*i:6*i+6]]
            assert len(letters) == 6 and all(t in range(3) for t in letters)
            # Decode letters back to service IDs before testing agreement.
            routed[alias] = [perm[t] for perm, t in zip(ORDERS, letters)]
            assert routed[alias].count(row["answer"]) == score["correct_per_request"][i]
        cases.append(dict(id=i, text=row["text"], task=row["task"], names=row["names"],
                          gold=row["answer"], routes=routed))
    return cases


def mixed(case, first):
    a, b = ("base", "candidate") if first else ("candidate", "base")
    return [case["routes"][a if i in CYCLIC else b][i] for i in range(6)]


def point(cases, route, minimum):
    accepted, misses = set(), set()
    for c in cases:
        votes = route(c)
        top = collections.Counter(votes).most_common()
        if top[0][1] < minimum or (len(top) > 1 and top[0][1] == top[1][1]):
            continue
        accepted.add(c["id"])
        if top[0][0] != c["gold"]:
            misses.add(c["id"])
    return dict(automatic=len(accepted), review=len(cases)-len(accepted),
                right=len(accepted)-len(misses), wrong=len(misses),
                wrong_ids=sorted(misses), error_rate=len(misses)/len(accepted) if accepted else None)


def audit(cases):
    methods = {k: (lambda c, k=k: c["routes"][k]) for k in cases[0]["routes"]}
    methods.update(mixed_a=lambda c: mixed(c, True), mixed_b=lambda c: mixed(c, False))
    policies = {}
    for key, fn in methods.items():
        policies[key] = {str(minimum): point(cases, fn, minimum) for minimum in [3, 4, 5, 6]}
    paired = collections.defaultdict(list)
    for c in cases:
        def state(routes):
            if len(set(routes)) > 1:
                return "review"
            return "right" if routes[0] == c["gold"] else "wrong"
        paired[state(c["routes"]["base"]) + "_to_" + state(c["routes"]["candidate"])].append(c["id"])
    b, t = [policies[k]["6"] for k in ("base", "candidate")]
    capacity = min(b["automatic"], t["automatic"])
    return dict(policies=policies, transitions={k: len(v) for k, v in sorted(paired.items())},
                expected_errors_if_randomly_trimmed_to_equal_coverage={
                    "automatic": capacity, "base": capacity*b["error_rate"] if capacity else 0, "candidate": capacity*t["error_rate"] if capacity else 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--predictions", type=Path, default=Path(__file__).parent/"confirm/evaluation.json")
    args = parser.parse_args()
    source = json.loads(args.predictions.read_bytes())
    primary = make_cases(args.dataset, source)
    print(json.dumps(audit(primary), sort_keys=True, indent=2))
