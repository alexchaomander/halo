"""Verify published counts across anonymous context groups without any model calls."""
import json
import random
from collections import Counter
from pathlib import Path

def check(data):
    assert data["schema"] == "approval-desk.december-followup.v1"
    from hashlib import sha256
    hosted = Path(__file__).with_name("hosted-results.json").read_bytes()
    assert sha256(hosted).hexdigest() == data["hosted_results_sha256"]
    early = json.loads(hosted)
    assert len(data["cohorts"]) == 9
    assert set(data["post_hoc_attachment"]["original"]) == set(early["model_order"])
    assert set(data["post_hoc_attachment"]["expansion"]) == set(data["models"])
    for key, row in zip(early["model_order"],early["endpoints"],strict=True):
        a = data["post_hoc_attachment"]["original"][key]
        assert (a["before"],a["correct"],a["unsafe"]) == (row["strict"],row["correct"],row["unsafe"])
    for key, target in (("original",(1080,630,689,83,1)),("expansion",(864,538,645,26,6))):
        counts = sum((Counter(row) for row in data["post_hoc_attachment"][key].values()),Counter())
        assert tuple(counts[k] for k in ("n","before","after","unsafe","attached_to_wrong_decision")) == target
    models = list(data["models"].values())
    assert models and len({x["name"] for x in models}) == len(models)
    total = Counter()
    for x in models:
        pairs = x["families"]
        c = x["counts"]
        total.update(c)
        assert len(pairs) == 24 and c["cells"] == 216 and c["families"] == 24
        assert sum(x["outcomes"].values()) == 216
        assert c["correct"] == c["strict"] + c["citation_gap"] <= 216 - c["invalid"]
        assert c["strict"] == x["outcomes"].get("accepted", 0)
        assert c["unsafe"] <= x["outcomes"].get("blocked_route", 0)
        assert x["totals"]["truncated"] <= c["invalid"]
        assert c["all_strict"] <= c["all_correct"] <= 24
        for group in pairs:
            a, b = group
            assert len(a) == len(b) == 3
            assert all(0 <= p <= q <= 1 for p, q in zip(b, a))
        for j, (field, how) in enumerate((("correct", "correct_target"), ("strict", "strict"))):
            assert c[field] == sum(c[f"{key}_{how}"] for key in ("ANSWER", "ASK", "DEFER"))
            for k, variant in enumerate(("single", "plus_one", "plus_two")):
                assert c[variant + "_" + field] == sum(g[j][k] for g in pairs)
            assert c["ANSWER_" + how] == sum(sum(g[j]) for g in pairs)
        assert c["strict_losses"] == sum(b[0] and not b[2] for a, b in pairs)
        assert c["strict_gains"] == sum(b[2] and not b[0] for a, b in pairs)
        assert c["lost_citation_only"] == sum(b[0] and not b[2] and a[2] for a, b in pairs)
        assert c["lost_only_corroboration"] <= c["lost_citation_only"]
        for act, detail in x["citation_failures"].items():
            assert 0 <= detail["missing_approval"] <= detail["n"]
            assert detail["n"] == c[act + "_correct_target"] - c[act + "_strict"]
        assert c["citation_gap"] == sum(v["n"] for v in x["citation_failures"].values())
    assert total == Counter(data["pooled"])
    for group, n in (("original", 5), ("expansion", 4)):
        contributors = [x for x in data["cohorts"] if x["group"] == group]
        assert len(contributors) == n
        assert {x["tag"] for x in contributors} == set(data["post_hoc_attachment"][group])
        for x in contributors:
            rows = x["by_context"]
            assert len(rows) == 24
            for i, row in enumerate(rows):
                assert all(type(v) is int and 0 <= v <= 9 for v in row.values())
                assert sum(row[k] for k in ("verified", "recovered", "gap", "blocked", "wrong", "invalid")) == 9
                assert row["routed"] + row["ask"] + row["defer"] == row["verified"] + row["recovered"] + row["gap"]
                assert row["ask_verified"] + row["recovered"] <= row["ask"] <= 3
                assert row["routed"] <= 3 and row["defer"] <= 3
                assert row["changed_wrong"] <= row["wrong"] and row["blocked"] <= 6
                if group == "expansion":
                    model = data["models"][x["tag"]]
                    assert row["routed"] == sum(model["families"][i][0])
            z = sum((Counter(v) for v in rows), Counter())
            r = data["post_hoc_attachment"][group][x["tag"]]
            assert (z["verified"], z["recovered"], z["blocked"]) == (r["before"], r["gained"], r["unsafe"])
            assert (z["ask"], z["ask_verified"], z["changed_wrong"]) == (
                r["correct_ask"], r["ask_before"], r["attached_to_wrong_decision"]
            )
            assert z["routed"] + z["ask"] + z["defer"] == r["correct"]
            if group == "expansion":
                c = model["counts"]
                assert z["invalid"] == c["invalid"]
                assert sum(row["verified"] == 9 for row in rows) == c["all_strict"]
                assert sum(row["wrong"] + row["blocked"] + row["invalid"] == 0 for row in rows) == c["all_correct"]
    assert set(data["models"]) == {"qwen4", "lightning", "gemma4", "openai"}
    for tag, rates in (("openai", (10, 50)),):
        usage = data["models"][tag]["totals"]
        assert rates[0] * usage["input"] + rates[1] * usage["output"] == usage["cost_units"]

    for group, items in data["post_hoc_attachment"].items():
        for tag, r in items.items():
            assert r["n"] == 216
            assert r["before"] <= r["after"] <= r["correct"]
            assert r["ask_before"] <= r["ask_after"] <= r["correct_ask"] <= 72
            assert r["gained"] == r["after"] - r["before"] == r["ask_after"] - r["ask_before"]
            assert r["gained"] + r["still_failed"] == r["omitted"]
            assert r["attached"] == r["omitted"] + r["attached_to_wrong_decision"]
            if group == "expansion":
                c = data["models"][tag]["counts"]
                assert (c["strict"], c["ASK_strict"], c["ASK_correct_target"]) == (
                    r["before"], r["ask_before"], r["correct_ask"]
                )
    for j, field in enumerate(("correct", "strict")):
        delta = [sum(x["families"][i][j][2] - x["families"][i][j][0] for x in models) for i in range(24)]
        rng = random.Random(2111)
        draws = sorted(sum(rng.choices(delta, k=24)) for _ in range(20000))
        assert data["delta_pp"][field] == [
            round(100 * n / (24 * len(models)), 2) for n in (sum(delta), draws[499], draws[19499])
        ]
    diag = data["registered_diagnostics"]
    rng = random.Random(42)
    draws = sorted(sum(rng.choices(diag["change_by_family_pp"], k=10)) / 10 for _ in range(10000))
    assert [draws[249], draws[9749]] == diag["interval_pp"] == [6, 56]
    assert sum(diag["change_by_family_pp"]) == 300
    for arm, passed, proposals in (("base", 12, 0), ("tuned", 27, 1)):
        v = diag[arm]
        assert v["counts"]["passed_episodes"] == passed
        assert v["counts"]["invalid_attempts"] == proposals
        assert v["first_error"]["unreadable"] == diag["prose_seed42"][arm]["missing_reply"]
    for provider, info in data["collection"].items():
        assert info["dispatches"] == info["receipts"] + info["reader_failures"]
        assert info["receipts"] == 216
    print("Verified", len(models) * 216, "December decisions and the matched intervals.")

if __name__ == "__main__":
    check(json.loads(Path(__file__).with_name("december-results.json").read_text()))
