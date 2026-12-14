"""A closed-grammar comparator. Reads the displayed task only. No model or stored solutions."""

from fractions import Fraction
import operator
import re
import json
def check(ok, message):
    if not ok: raise ValueError(message)

COMPARE = {
    k: op
    for op, forms in [
        (operator.ge, ["at least", "greater than or equal to", "no less than"]),
        (operator.gt, ["more than", "strictly above", "greater than"]),
        (operator.le, ["at most", "less than or equal to", "no more than"]),
        (operator.lt, ["less than", "strictly below", "fewer than"]),
    ]
    for k in forms
}


def classify(text):
    lead, body = (
        text.split("All combinations are possible.")
        if "All combinations are possible." in text
        else (
            text.split("Consider all combinations.")
            if "Consider all combinations." in text
            else text.split("No combination is excluded.")
        )
    )
    base = int(re.findall(r"\d+", lead)[-1])
    relation, target = re.findall(r"the final total is ([a-z ]+) (\d+)", body)[0]
    op = COMPARE[relation]
    values = {}
    for k, nums in re.findall(
        r"\b([ABCD]) (?:\||contributes) (\d+(?:(?:, | or )\d+)*)", body
    ):
        values[k] = list(map(int, re.findall(r"\d+", nums)))
    check(set(values) == set("ABCD"), "missing report")
    updates = re.findall(
        r"(?:report |from )([ABCD]) (?:is confirmed as|at) (\d+)", body
    )
    for k, x in updates:
        values[k] = [int(x)]

    def answer(d):
        low = base + sum(map(min, d.values()))
        high = base + sum(map(max, d.values()))
        a, b = op(low, int(target)), op(high, int(target))
        return "UNKNOWN" if a != b else ("YES" if a else "NO")

    if "UNKNOWN" in body:
        return answer(values)
    odds = {
        k: Fraction(sum(answer({**values, k: [x]}) != "UNKNOWN" for x in xs), len(xs))
        for k, xs in values.items()
    }
    winners = [k for k, v in odds.items() if v == max(odds.values())]
    check(len(winners) == 1, "no unique choice")
    return winners[0]
