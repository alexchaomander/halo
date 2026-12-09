"""Check the private protocol lock using only development inputs."""

import json
import unittest

from verify_protocol import LOCK, SOURCE, render_identity, sha, verify_protocol

FROZEN_SHA256 = "65a57fd00cf605c5699f997662575b7ad173083be56771aea9a493b772152d60"


class ProtocolTest(unittest.TestCase):
    def test_frozen_sources(self):
        data = LOCK.read_bytes()
        self.assertEqual(sha(data), FROZEN_SHA256)
        lock = json.loads(data)
        verify_protocol(lock, None)
        self.assertEqual(lock["paired_evaluation_seeds"], [42, 43, 44])
        self.assertEqual(lock["primary"]["min_net_passes_across_three_pairs"], 15)

    def test_changed_gate_and_decoder_refused(self):
        lock = json.loads(LOCK.read_bytes())
        lock["source_sha256"]["approval_eval.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "approval_eval"):
            verify_protocol(lock, None)
        lock = json.loads(LOCK.read_bytes())
        lock["decoding"]["max_new_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "Decoding"):
            verify_protocol(lock, None)

    def test_observation_hash_excludes_gold_and_includes_request(self):
        suite = json.loads((SOURCE / "source-notes-development.json").read_bytes())
        original = render_identity(suite)
        turn = suite["episodes"][0]["turns"][0]
        del turn["expected"]
        self.assertEqual(render_identity(suite), original)
        turn["request"] += " Additional request."
        self.assertNotEqual(render_identity(suite), original)
