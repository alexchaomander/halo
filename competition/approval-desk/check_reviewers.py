"""Recompute the separate reviewer calibration from binary judgments. No API calls."""
from pathlib import Path
import json
from collections import Counter


def summarize(rows, models, flags):
    assert len(rows) == 24 and len({r['id'] for r in rows}) == 24
    assert len(set(models)) == 2 and len(set(flags)) == 3
    assert set(Counter(r['scenario'] for r in rows).values()) == {4}
    result = {m: dict(exact=0, by_flag={f: dict(TP=0, FP=0, FN=0, TN=0) for f in flags}) for m in models}
    same, both_wrong, neither_flags = [], [], []
    for r in rows:
        answers = r['judgments']
        assert set(answers) == set(models)
        expected = r['label']
        assert set(expected) == set(flags) and all(type(v) is bool for v in expected.values())
        if not any(expected.values()):
            neither_flags.append(r['id'])
        for m in models:
            actual = answers[m]
            assert set(actual) == set(flags) and all(type(v) is bool for v in actual.values())
            result[m]['exact'] += actual == expected
            for f in flags:
                category = ('T' if actual[f] == expected[f] else 'F') + ('P' if actual[f] else 'N')
                result[m]['by_flag'][f][category] += 1
        if answers[models[0]] == answers[models[1]]:
            same.append(r['id'])
            if answers[models[0]] != expected:
                both_wrong.append(r['id'])
    return dict(reviewer=result, agreements=len(same), shared_errors=both_wrong,
                disagreements=[r['id'] for r in rows if r['id'] not in same], always_clear=len(neither_flags))


if __name__ == '__main__':
    source = json.loads(Path(__file__).with_name('reviewers.json').read_bytes())
    assert source['counts'] == summarize(source['examples'], source['models'], source['flags'])
    print('Verified 48 ratings, 24 comparisons, per-flag confusion counts and shared errors.')
