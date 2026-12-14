"""Run with python test_review_policy.py from the directory containing this file."""
import itertools
import json
from pathlib import Path
import unittest

from review_policy import point, mixed, audit, ORDERS, CYCLIC, REVERSE

class TestPolicy(unittest.TestCase):
    def test_all_possible_votes(self):
        for votes in itertools.product(range(3), repeat=6):
            for minimum in [3, 4, 5, 6]:
                winners = [j for j in range(3) if votes.count(j) >= minimum]
                for gold in [0, 1, 2]:
                    result = point([dict(id=0, gold=gold)], lambda _: votes, minimum)
                    self.assertEqual(result['review'], int(len(winners) != 1))
                    self.assertEqual(result['right'], int(winners == [gold]))
                    self.assertEqual(result['wrong'], int(len(winners) == 1 and gold not in winners))

    def test_letter_changes(self):
        for j in range(3):
            letters = [order.index(j) for order in ORDERS]
            self.assertEqual([p[i] for p, i in zip(ORDERS, letters)], [j]*6)
            for subset in [CYCLIC, REVERSE]:
                self.assertEqual(sorted(letters[i] for i in subset), [0, 1, 2])

    def test_all_wrong_can_disagree(self):
        rows = [dict(id=0, gold=0, routes=dict(base=[1,2]*3, candidate=[1]*6))]
        self.assertEqual(audit(rows)['transitions'], {'review_to_wrong': 1})
        self.assertIsNone(audit(rows)['policies']['base']['6']['error_rate'])

    def test_frozen_rows(self):
        p = Path(__file__).parent
        records = json.loads((p/'confirm/evaluation.json').read_bytes())['scores']
        results = json.loads((p/'review.json').read_bytes())
        for name,key in [('base','base'),('candidate','combinedrobust'),('single','combinedraw'),
                         ('fixed','combinedfixed'),('mean','combinedaverage'),('random','combinedrandom')]:
            report = records[key+'-2101']
            row = results['policies'][name]['6']
            self.assertEqual(row['right'],report['all_six'])
            self.assertEqual(row['wrong'],report['consistent']-report['all_six'])
            self.assertEqual(row['review'],628-report['consistent'])
        self.assertEqual(results['transitions']['review_to_wrong'],7)
        self.assertEqual(sum(results['transitions'].values()),628)

if __name__ == "__main__":
    unittest.main()
