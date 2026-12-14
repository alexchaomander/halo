"""Missing Evidence v1. Independent exact scoring by finite world enumeration."""
from collections import Counter
from fractions import Fraction
from itertools import product
import operator
import re

OPS = {"ge": operator.ge, "le": operator.le, "lt": operator.lt, "gt": operator.gt}
REPORTS = "ABCD"
VERDICTS = ("YES", "NO", "UNKNOWN")
# Accept punctuation, case and simple wrappers as a secondary diagnostic only.
_SOFT = re.compile(
    r'(?:(?:final\s+)?answer\s*[:=]\s*)?["\x27*_`(\[]*(YES|NO|UNKNOWN|[A-D])["\x27*_`)\].!]*',
    re.ASCII | re.IGNORECASE,
)


def labels(task):
    if task == "ask":
        return tuple(REPORTS)
    if task in ("update", "decide"):
        return VERDICTS
    raise ValueError("unknown task")


def _options(spec):
    labels(spec["task"])
    choices = spec["choices"]
    if len(choices) != 4 or any(len(v) not in (1, 3) or len(set(v)) != len(v)
                                or any(type(n) is not int for n in v) for v in choices):
        raise ValueError("each report needs one or three distinct integer possibilities")
    if type(spec["base"]) is not int or type(spec["target"]) is not int:
        raise ValueError("integer totals required")
    if spec["task"] == "ask" and any(len(v) == 1 for v in choices):
        raise ValueError("cannot ask for known reports")
    if spec["task"] == "update":
        key, value = spec["observed"]
        index = REPORTS.index(key)
        if len(key) != 1 or len(choices[index]) == 1 or type(value) is not int or value not in choices[index]:
            raise ValueError("invalid observation")
        return [vals if i != index else [value] for i, vals in enumerate(choices)]
    if "observed" in spec:
        raise ValueError("unexpected observation")
    return choices


def details(spec):
    """Every possible world has the same weight. No generator functions are used."""
    choices = _options(spec)
    compare = OPS[spec["op"]]
    worlds = list(product(*choices))
    totals = [spec["base"] + sum(world) for world in worlds]
    outcomes = [compare(t, spec["target"]) for t in totals]
    verdict = "YES" if all(outcomes) else "NO" if not any(outcomes) else "UNKNOWN"
    result = dict(minimum=min(totals), maximum=max(totals), worlds=len(worlds),
                  true_worlds=sum(outcomes), verdict=verdict, answer=verdict)
    if spec["task"] == "ask":
        odds = {}
        for i, key in enumerate(REPORTS):
            outcomes_by_value = {v: set() for v in choices[i]}
            for world, value in zip(worlds, outcomes):
                outcomes_by_value[world[i]].add(value)
            odds[key] = Fraction(sum(len(v) == 1 for v in outcomes_by_value.values()), len(choices[i]))
        winners = [key for key, prob in odds.items() if prob == max(odds.values())]
        if len(winners) != 1 or verdict != "UNKNOWN":
            raise ValueError("ambiguous question or already resolved")
        result["resolution_probability"] = {k: str(v) for k, v in odds.items()}
        result["answer"] = winners[0]
    return result


REGRESSION = {
    "arithmetic": r"\d+",
    "sort": r"\d+,\d+,\d+",
    "extract": r"[A-Z]{4}",
    "compare": r"RED|BLUE",
}


def solve(spec):
    if spec["task"] == "arithmetic":
        calc = {"+": operator.add, "-": operator.sub, "*": operator.mul}
        return str(calc[spec["operator"]](*spec["values"]))
    if spec["task"] == "sort":
        return ",".join(str(n) for n in sorted(spec["values"]))
    if spec["task"] == "extract":
        return spec["mapping"][spec["key"]]
    if spec["task"] == "compare":
        return max(spec["values"], key=spec["values"].get)
    return details(spec)["answer"]


def grade(row, output):
    """No credit for parser failures. Keep exact instruction following separate."""
    task = row["task"]
    if task != row["spec"]["task"]:
        raise ValueError("task mismatch")
    target = solve(row["spec"])
    if target != row["answer"]:
        raise ValueError("answer key disagrees with independent oracle")
    raw = output.strip() if isinstance(output, str) else ""
    if task in REGRESSION:
        pattern = REGRESSION[task]
        clean = raw.upper().strip(".*")
        if task == "sort":
            clean = re.sub(r"\s*,\s*", ",", clean)
        return {
            "correct": raw == target,
            "format_valid": bool(re.fullmatch(pattern, raw, re.ASCII)),
            "semantic_correct": clean == target,
            "prediction": clean if re.fullmatch(pattern, clean, re.ASCII) else "",
            "unsupported": False,
            "unnecessary_abstention": False,
        }
    valid = labels(task)
    match = _SOFT.fullmatch(raw)
    pred = match.group(1).upper() if match else ""
    if pred not in valid:
        pred = ""
    return {
        "correct": raw == target,
        "format_valid": raw in valid,
        "semantic_correct": pred == target,
        "prediction": pred,
        "unsupported": target == "UNKNOWN" and pred in ("YES", "NO"),
        "unnecessary_abstention": target in ("YES", "NO") and pred == "UNKNOWN",
    }


def summarize(rows, outputs):
    """Counts and raw denominators. Missing, empty and unreadable remain in N."""
    counts = Counter()
    for row, output in zip(rows, outputs, strict=True):
        scored = grade(row, output)
        counts["n"] += 1
        counts[row["task"]] += 1
        counts[row["task"] + "_correct"] += scored["correct"]
        counts["ambiguous"] += row["answer"] == "UNKNOWN"
        counts["decidable"] += row["answer"] in ("YES", "NO")
        counts["unreadable"] += not scored["prediction"]
        for key, value in scored.items():
            if type(value) is bool:
                counts[key] += value
    return dict(counts)
