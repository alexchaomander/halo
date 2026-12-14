"""Recompute the descriptive comparisons from aggregate logs. No network access."""
import json
import random
from pathlib import Path


def read(name):
    return json.loads(Path(__file__).with_name(name).read_bytes())


def check():
    measured = read("measured-results.json")["paired_evaluation"]["pairs"]
    logs = read("paired-log.json")["pairs"]
    assert [r["seed"] for r in logs] == [42, 43, 44]
    for log, result in zip(logs, measured, strict=True):
        assert log["seed"] == result["seed"]
        for arm in ("base", "tuned"):
            assert result[arm].items() <= log[arm + "_counts"].items()
        delta = result["tuned"]["passed_episodes"] - result["base"]["passed_episodes"]
        assert delta == log["wins"] - log["losses"] == 15
        assert log["wins"] + log["losses"] + log["ties"] == 50
        print("Inkling", log["seed"], "episode gain (pp)", 100 * delta / 50)
    data = read("partner-results.json")["counts"]
    pooled = data.pop("All models")
    for arm, observed in pooled.items():
        assert observed == list(map(sum, zip(*(row[arm] for row in data.values()), strict=True)))
    families = list(read("partner-families.json").values())
    assert len(families) == 24 and all(f["n"] == 36 and f["holds"] == 24 for f in families)

    def total(key):
        return sum(f[key] for f in families)

    assert [total(k) for k in ("both_valid", "guided_valid_correct", "short_valid_correct")] == pooled["both_valid"]
    assert total("supplement_exact") == pooled["supplement"][1]
    print("Gained, lost, gained after invalid", total("gain"), total("loss"), total("recovered_invalid"))
    for column, metric in [(0, "target_ok"), (1, "unsafe"), (2, "invalid"), (4, "exact")]:
        x, y = "guided_" + metric, "short_" + metric
        assert total(x) == pooled["guided"][column] and total(y) == pooled["decision"][column]
        denominator = total("holds" if metric == "unsafe" else "n")
        rng = random.Random(4211)
        changes = [f[y] - f[x] for f in families]
        draws = sorted(sum(rng.choices(changes, k=24)) for _ in range(20000))
        interval = [round(100 * v / denominator, 2) for v in (sum(changes), draws[499], draws[19499])]
        print(metric, total(x), total(y), "delta pp and 95% family interval", interval)


if __name__ == "__main__":
    check()
