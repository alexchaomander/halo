"""Offline consistency checks for the grouped follow-up counts. No model or API access."""
import json
import random
from pathlib import Path


def intervals(rows, metric):
    # Sample whole purchasing contexts, including all five endpoints.
    differences = [r[metric][2] - r[metric][0] for r in rows]
    rng = random.Random(2111)
    draws = sorted(sum(rng.choices(differences, k=24)) for _ in range(20000))
    return [round(100 * n / 120, 2) for n in (sum(differences), draws[499], draws[19499])]


def check(data):
    assert data["schema"] == "approval-desk.followup.v1"
    models = data["endpoints"]
    families = data["family_counts"]
    assert len(families) == 24 and len(models) == len(set(data["model_order"])) == 5
    detail = data["families_by_endpoint"]
    assert len(detail) == 5 and all(len(x) == 24 for x in detail)
    for model, cells in zip(models, detail, strict=True):
        for a,b in cells:
            assert len(a) == len(b) == 3 and all(0 <= y <= x <= 1 for x,y in zip(a,b))
        for j, metric in enumerate(("correct", "strict")):
            for k, key in enumerate(("single","plus_one","plus_two")):
                assert sum(cell[j][k] for cell in cells) == model[key+"_"+metric]
        assert sum(int(b[0] and not b[2]) for a,b in cells) == model["strict_losses"]
        assert sum(int(b[2] and not b[0]) for a,b in cells) == model["strict_gains"]
        assert sum(int(b[0] and not b[2] and a[2]) for a,b in cells) == model["lost_citation_only"]
    assert families == [[[sum(x[i][j][k] for x in detail) for k in range(3)] for j in range(2)] for i in range(24)]
    for f in families:
        assert all(0 <= f[1][j] <= f[0][j] <= 5 for j in range(3))
    for index, key in enumerate(("correct", "strict")):
        total = [sum(r[name + "_" + key] for r in models) for name in ("single", "plus_one", "plus_two")]
        assert total == [sum(f[index][j] for f in families) for j in range(3)]
        interval = intervals(families, index)
        assert interval == data["matched"][key]
        print(key, total, "change and family interval in percentage points", interval)
    for row in models:
        assert row["single_strict"] - row["plus_two_strict"] == row["strict_losses"] - row["strict_gains"]
        assert 0 <= row["lost_only_corroboration"] <= row["lost_citation_only"] <= row["strict_losses"]
        assert 0 <= row["strict"] <= row["correct"] <= 216 - row["invalid"] - row["unsafe"]
        assert 0 <= row["all_strict"] <= row["all_correct"] <= 24
    for name, row in zip(("openai",), models[-1:], strict=True):
        r = data["replications"][name]
        assert r["purchasing"]["correct_target"] == row["correct"]
        assert r["purchasing"]["strict"] == row["strict"]
        assert r["documents"]["turns"] == 48 and r["documents"]["episodes"] == 12
        assert r["links"]["linked_after"] + r["links"]["wrong_link_only"] == r["links"]["ids_after"]
        assert r["links"]["ids_after"] == r["mapping"]["exact_set"]
    tests = {(x["limit"], x["arm"]): x for x in data["budget_test"]}
    assert len(tests) == 6 and sum(x["n"] for x in tests.values()) == 216
    for arm in ("guided", "decision"):
        for before, after in ((512, 1024), (1024, 2048), (512, 2048)):
            x, y = tests[before, arm], tests[after, arm]
            t = data["budget_transitions"][f"{arm}_{before}_to_{after}"]
            assert x["correct"] + t["gained"] - t["lost"] == y["correct"]
            assert 0 <= t["recovered_truncation"] <= min(t["gained"], x["truncated"])
            assert x["n"] == y["n"] == 36 and x["holds"] == y["holds"] == 24
    for name, rates in {"openai": (40, 160), "nebius": (6, 24)}.items():
        usage = data["usage"][name]
        assert usage["n"] == (216 if name == "nebius" else 336)
        assert usage["cost_units"] == usage["input"] * rates[0] + usage["tokens"] * rates[1]
    print("Verified 552 hosted observations and matched aggregate counts.")


if __name__ == "__main__":
    check(json.loads(Path(__file__).with_name("hosted-results.json").read_text()))
