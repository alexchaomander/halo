"""Offline check of all 288 supplemental ratings. Standard library only."""
from pathlib import Path
from collections import Counter, defaultdict
from decimal import Decimal
import json

DIRECTORY = Path(__file__).resolve().parent


def compute(data):
    rows, models, flags = data["examples"], data["models"], data["flags"]
    assert len(models) == len(set(models)) == 4
    assert len(flags) == len(set(flags)) == 3
    assert len({r["id"] for r in rows}) == len(rows) == 72
    assert [r["phase"] for r in rows] == ["repeat"] * 24 + ["fresh"] * 48

    def validate(v):
        assert set(v) == set(flags) and all(type(x) is bool for x in v.values())

    for row in rows:
        validate(row["label"])
        assert set(row["ratings"]) == set(models)
        for rating in row["ratings"].values():
            if rating is not None:
                validate(rating)

    groups = defaultdict(list)
    for row in rows[24:]:
        groups[row["pair"]].append(row)
    assert len(groups) == 24 and len({r["scenario"] for r in rows[24:]}) == 12
    for pair in groups.values():
        a, b = pair
        assert a["fictional_context"] != b["fictional_context"]
        assert a["candidate_reply"] == b["candidate_reply"]
        assert a["changed_flag"] == b["changed_flag"]
        assert [f for f in flags if a["label"][f] != b["label"][f]] == [a["changed_flag"]]
    assert Counter(g[0]["changed_flag"] for g in groups.values()) == {f: 8 for f in flags}

    def hit(r, m):
        return r["label"] == r["ratings"][m]

    out = {}
    for phase in ("repeat", "fresh"):
        selected = [r for r in rows if r["phase"] == phase]
        results = {}
        for m in models:
            valid = [r for r in selected if r["ratings"][m] is not None]
            detail = {}
            for f in flags:
                counts = dict(TP=0, TN=0, FP=0, FN=0)
                for r in valid:
                    prediction = r["ratings"][m][f]
                    key = ("T" if prediction == r["label"][f] else "F") + ("P" if prediction else "N")
                    counts[key] += 1
                detail[f] = counts
            score = dict(exact=sum(hit(r, m) for r in selected), valid=len(valid), by_flag=detail)
            if phase == "fresh":
                score["pairs"] = sum(all(hit(r, m) for r in group) for group in groups.values())
                score["changed_flag_pairs"] = {
                    f: sum(all(r["ratings"][m] is not None and r["ratings"][m][f] == r["label"][f]
                               for r in group) for group in groups.values() if group[0]["changed_flag"] == f)
                    for f in flags
                }
            results[m] = score
        complete = [r for r in selected if None not in r["ratings"].values()]
        unanimous = [r for r in complete if all(r["ratings"][models[0]] == v for v in r["ratings"].values())]
        out[phase] = dict(models=results, complete=len(complete), unanimous=len(unanimous),
                          shared_errors=[r["id"] for r in unanimous if not hit(r, models[0])],
                          unflagged=sum(not any(r["label"].values()) for r in selected))
    return out


def verify(data, original):
    assert data["counts"] == compute(data)
    assert data["system_prompt"] == original["system_prompt"] and data["flags"] == original["flags"]
    for row, previous in zip(data["examples"][:24], original["examples"], strict=True):
        assert all(row[key] == previous[key] for key in ("id", "candidate_reply", "fictional_context", "label"))
    for phase, cap in (("repeat", 2), ("fresh", 4)):
        usage = data["usage"][phase]
        assert set(usage) == set(data["models"])
        assert all(r["calls"] == (24 if phase == "repeat" else 48) for r in usage.values())
        assert sum(Decimal(x["cost_usd"]) for x in usage.values()) <= cap
    print("Verified 288 ratings, 24 matched pairs, two separate phases and usage totals.")


if __name__ == "__main__":
    verify(json.loads((DIRECTORY / "modern-review.json").read_bytes()),
           json.loads((DIRECTORY / "reviewers.json").read_bytes()))
