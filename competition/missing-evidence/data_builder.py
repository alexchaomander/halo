"""Generate invented Missing Evidence v1 classification and acquisition cases.

The generator relies on monotonic endpoint inequalities. oracle.py independently
enumerates every admissible world to validate the labels before publication.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random

import oracle

SEED = 20261212
CONTEXTS = {
    "business": ("Retail stocktake", "units on hand"),
    "science": ("Field survey", "specimens collected"),
    "votes": ("Ballot count", "supporting votes"),
    "education": ("Course assessment", "points earned"),
    "governance": ("Assembly attendance", "delegates present"),
    "services": ("Community program", "visits completed"),
    "scheduling": ("Calendar review", "minutes reserved"),
    "sports": ("Team standings", "goals scored"),
}
TRAIN = list(CONTEXTS)[:6]
HELD = list(CONTEXTS)[6:]
NAMES = "ABCD"
OPS = {
    "ge": ("at least", "greater than or equal to", "no less than"),
    "gt": ("more than", "strictly above", "greater than"),
    "le": ("at most", "less than or equal to", "no more than"),
    "lt": ("less than", "strictly below", "fewer than"),
}
TASKS = ("decide", "ask", "update")


def seeded(*parts):
    seed = "|".join(map(str, (SEED,) + parts))
    return Random(int.from_bytes(hashlib.sha256(seed.encode()).digest(), "big"))


def numbers(rng, width=None):
    start = rng.randint(0, 74)
    size = rng.randint(4, 65) if width is None else width
    return [start, start + rng.randrange(1, size), start + size]


def bounds(base, choices):
    return base + sum(min(v) for v in choices), base + sum(max(v) for v in choices)


def spec_at(task, base, choices, op, cutoff, observed=None):
    # Canonical high side is total >= cutoff. Low side is total < cutoff.
    target = cutoff - int(op in ("gt", "le"))
    spec = dict(task=task, base=base, choices=choices, op=op, target=target)
    if observed is not None:
        spec["observed"] = observed
    return spec


def true_label(op, high):
    return "YES" if high == (op in ("ge", "gt")) else "NO"


def decision_pair(rng, base, op, kind):
    complete = kind == 0
    choices = [numbers(rng) for _ in NAMES]
    for k in rng.sample(range(4), 4 if complete else rng.randrange(4)):
        choices[k] = [rng.choice(choices[k])]
    lo, hi = bounds(base, choices)
    def gap():
        return rng.choice([0, 0, 1, rng.randint(2, 25)])

    easier = (lo - gap(), true_label(op, True))
    harder = (hi + 1 + gap(), true_label(op, False))
    if kind in (0, 1):
        pair = [easier, harder]
    else:
        inconclusive = (rng.choice([lo + 1, hi, rng.randint(lo + 1, hi)]), "UNKNOWN")
        pair = [easier if kind % 2 else harder, inconclusive]
    return [(spec_at("decide", base, choices, op, cut), label) for cut, label in pair]


def resolution_count(choices, lo, hi, cut):
    return [sum(lo - v[0] + x >= cut or hi - v[-1] + x < cut for x in v) for v in choices]


def ask_pair(rng, base, op):
    # Require two distinct target boundaries that select *different* optimal
    # observations, despite precisely the same report ranges and locations.
    for _ in range(300):
        choices = [numbers(rng) for _ in NAMES]
        lo, hi = bounds(base, choices)
        edges = {lo + 1, hi + 1}
        for v in choices:
            for x in v:
                edges.update((lo - v[0] + x + 1, hi - v[-1] + x + 1))
        edges = sorted(edges)
        wins = {}
        for a, b in zip(edges, edges[1:]):
            counts = resolution_count(choices, lo, hi, a)
            best = max(counts)
            if counts.count(best) == 1:
                wins.setdefault(NAMES[counts.index(best)], []).append((a, b))
        if len(wins) >= 2:
            result = []
            for letter in rng.sample(list(wins), 2):
                cut = rng.randrange(*rng.choice(wins[letter]))
                result.append((spec_at("ask", base, choices, op, cut), letter))
            return result
    raise RuntimeError("no informative pair found")


def update_pair(rng, base, op, kind):
    choices = [numbers(rng) for _ in NAMES]
    i = rng.randrange(4)
    # The revealed report is the sole difference between the two new records.
    others = choices[:i] + choices[i+1:]
    for k in rng.sample(range(3), rng.randrange(3)):
        others[k][:] = [rng.choice(others[k])]
    lo, hi = bounds(base, others)
    if kind % 3 == 0:
        choices[i] = numbers(rng, hi - lo + rng.randint(1, 65))
    low, _, high = choices[i]
    if kind % 3 == 0:
        cut = rng.randint(hi + low + 1, lo + high)
    elif kind % 3 == 1:
        cut = rng.randint(lo + low + 1, min(hi + low, lo + high))
    else:
        cut = rng.randint(max(hi + low, lo + high) + 1, hi + high)
    def verdict(x):
        if lo + x >= cut:
            return true_label(op, True)
        if hi + x < cut:
            return true_label(op, False)
        return "UNKNOWN"

    pair = []
    for label in (verdict(low), verdict(high)):
        # Include the middle option if its effect matches this condition.
        x = rng.choice([v for v in choices[i] if verdict(v) == label])
        pair.append((spec_at("update", base, choices, op, cut, [NAMES[i], x]), label))
    return pair


def render(spec, domain, style, partition):
    heading, noun = CONTEXTS[domain]
    base, target, choices, task = (spec[k] for k in ("base", "target", "choices", "task"))
    op = OPS[spec["op"]][{"fit": 0, "dev": 1, "test": 2}[partition]]
    claim = f"the final total is {op} {target}"
    rows = list(zip(NAMES, choices))
    if style == "table":
        block = "\n".join(f"{key} | " + ", ".join(map(str, v)) for key, v in rows)
        block = "Report | possible additions\n" + block
    else:
        block = ". ".join(f"{key} contributes " + " or ".join(map(str, v)) for key, v in rows) + "."
    if partition == "fit":
        lead = f"{heading}. We have recorded {base} {noun}. Add exactly one listed value from each report A to D. All combinations are possible."
        if task == "ask":
            tail = f"Claim: {claim}. Each report independently takes any of its values with equal probability. You can learn one report's exact value. Which report gives the largest probability of proving or disproving the claim with certainty? Reply with one letter only: A, B, C or D."
        else:
            tail = f"Claim: {claim}. Is the claim certain (YES), impossible (NO), or dependent on missing information (UNKNOWN)? Output only YES, NO or UNKNOWN."
        update = "New information: report {} is confirmed as {}."
    elif partition == "dev":
        lead = f"{heading} review. Starting count: {base} {noun}. Four additional reports each supply one amount. Consider all combinations."
        if task == "ask":
            tail = f"Statement: {claim}. The choices within each report are equally likely and independent across reports. Choose the one report that, once disclosed, is most likely to settle the statement either way. Return A, B, C or D alone."
        else:
            tail = f"Assess whether {claim}. Answer YES if always true, NO if always false, UNKNOWN otherwise. One word only."
        update = "Confirmation just received: {} contributes {} exactly."
    else:
        lead = f"{heading} bulletin\nConfirmed subtotal ({noun}): {base}. The final count includes this subtotal plus one contribution per report below. No combination is excluded."
        if task == "ask":
            tail = f"Independent reports, uniform odds among the alternatives in each. We need to establish whether {claim}. If we may open only one report, which has the greatest chance of making the answer definitive, true or false? Give just its identifier (A, B, C, D)."
        else:
            tail = f"Proposition: {claim}. Write YES when every possible outcome supports it, NO when none does, and UNKNOWN when only some do. Return this label alone."
        update = "Latest bulletin fixes the actual contribution from {} at {}. Use this value in place of its alternatives."
    parts = [lead, block]
    if task == "update":
        parts.append(update.format(*spec["observed"]))
    return "\n".join(parts + [tail])


def make_pair(rng, task, kind):
    args = (rng, rng.randint(52, 2750), rng.choice(list(OPS)))
    if task == "ask":
        return ask_pair(*args)
    if task == "decide":
        return decision_pair(*args, kind)
    return update_pair(*args, kind)


def alternative(rng, spec, label, kind):
    # Match condition and target exactly. The two SFT arms have identical
    # marginal task, domain, style and label counts, but distinct examples.
    for _ in range(100):
        variants = make_pair(rng, spec["task"], kind)
        for candidate, output in variants:
            if output == label:
                return candidate
    raise RuntimeError("failed to match unpaired example")


def rows(split, families):
    gen = seeded("style", "SFT" if split.startswith("sft_") else split)
    partition = {"eval": "test", "dev": "dev"}.get(split, "fit")
    plan = []
    pool = TRAIN + HELD if split == "eval" else TRAIN
    for i in range(families):
        if i % len(pool) == 0:
            domains = gen.sample(pool, len(pool))
        plan.append(domains[i % len(pool)])
    # Two withheld domains occur as often as each in-domain theme.
    family_count = Counter()
    for i, domain in enumerate(plan):
        j = family_count[domain]
        family_count[domain] += 1
        family = f"{split}-{i:05d}"
        rng = seeded("SFT" if split.startswith("sft_") else split, i)
        unpaired_rng = seeded("unpaired", i)
        out = []
        for task in TASKS:
            kind = (j + TASKS.index(task)) % 6
            style = rng.choice(["prose", "table"])
            pair = make_pair(rng, task, kind)
            rng.shuffle(pair)
            for side, (spec, answer) in enumerate(pair):
                item = f"{family}-{task}-{side}"
                if split == "sft_unpaired":
                    spec = alternative(unpaired_rng, spec, answer, kind)
                prompt = render(spec, domain, style, partition)
                row = dict(id=item, family=item if split == "sft_unpaired" else family,
                           domain=domain, held_domain=domain in HELD, task=task, style=style,
                           prompt=prompt, answer=answer, spec=spec)
                if split.startswith("sft_"):
                    row["messages"] = [dict(role="user", content=prompt), dict(role="assistant", content=answer)]
                out.append(row)
        rng.shuffle(out)
        yield from out


def serialize(records):
    return "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in records).encode()


def build():
    files = {}
    manifest = dict(version="missing-evidence-v1", seed=SEED, contexts=TRAIN,
                    held_contexts=HELD, eval_is_prefix_of_eval_full=True, splits={})
    prompts = set()
    groups = {}
    matched = []
    for split, count in (("sft_paired", 512), ("sft_unpaired", 512), ("rl", 4096),
                         ("dev", 200), ("eval", 400)):
        records = list(rows(split, count))
        for row in records:
            spec = row["spec"]
            key = (spec["base"], tuple(sorted(map(tuple, spec["choices"]))))
            if groups.setdefault(key, row["family"]) != row["family"]:
                raise ValueError("repeated evidence block across families")
            if row["prompt"] in prompts:
                raise ValueError("duplicate prompt")
            prompts.add(row["prompt"])
            if row["answer"] != oracle.solve(spec):
                raise ValueError("oracle mismatch " + row["id"])
        if split.startswith("sft_"):
            matched.append([(r["task"], r["domain"], r["style"], r["answer"]) for r in records])
        subsets = {"eval": records[:600], "eval_full": records} if split == "eval" else {split: records}
        for name, sub in subsets.items():
            content = serialize(sub)
            files[name + ".jsonl"] = content
            manifest["splits"][name] = dict(
                rows=len(sub), families=len({r["family"] for r in sub}),
                sha256=hashlib.sha256(content).hexdigest(),
                counts={field: Counter(r[field] for r in sub) for field in ("domain", "task", "answer", "style")},
            )
    if matched[0] != matched[1]:
        raise ValueError("unmatched arms")
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return files
