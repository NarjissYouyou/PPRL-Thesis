from __future__ import annotations

import unittest

from bitarray import bitarray

import pprl_mpc
from pprl_config import pseudonymize_record_id, secret_fingerprint


TEST_SECRET = "unit-test-clk-secret-with-at-least-32-bytes"
OUTPUT_KEY = "unit-test-output-key-with-at-least-32-bytes"


class EncodingTests(unittest.TestCase):
    def test_schema_is_authoritative_trusted_csp_model(self):
        self.assertEqual(
            pprl_mpc.SCHEMA["model"], "trusted-csp-keyed-bloom-filter-linkage"
        )
        self.assertEqual(pprl_mpc.BF_LENGTH, 1024)

    def test_hmac_positions_are_deterministic_and_distinct(self):
        positions = pprl_mpc._double_hash(
            "body_area\x1fbu", TEST_SECRET, pprl_mpc.BF_LENGTH, pprl_mpc.NUM_HASH_FUNCS
        )
        self.assertEqual(positions, pprl_mpc._double_hash(
            "body_area\x1fbu", TEST_SECRET, pprl_mpc.BF_LENGTH, pprl_mpc.NUM_HASH_FUNCS
        ))
        self.assertEqual(len(positions), len(set(positions)))

    def test_age_neighbors_are_separate_exact_values(self):
        self.assertEqual(pprl_mpc.age_neighbor_values(38), ["37", "38", "39"])
        self.assertEqual(pprl_mpc.age_neighbor_values(0), ["0", "1"])
        self.assertEqual(pprl_mpc.age_neighbor_values(121), [])

    def test_critical_urgencies_are_not_silently_dropped(self):
        self.assertEqual(pprl_mpc.normalize_urgency("Spoed"), "high")
        self.assertEqual(pprl_mpc.normalize_urgency("Levensbedreigend"), "high")

    def test_same_features_produce_same_filter(self):
        features = {
            "age": ["37", "38", "39"],
            "body_area": ["Buik"],
            "urgency": "high",
            "hour": "14",
        }
        first = pprl_mpc.encode_record_to_bf(features, TEST_SECRET)
        second = pprl_mpc.encode_record_to_bf(features, TEST_SECRET)
        self.assertEqual(first, second)

    def test_unknown_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            pprl_mpc.encode_record_to_bf({"unknown": "value"}, TEST_SECRET)


class TrustedCspBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.first = bitarray("10110100")
        self.second = bitarray("11100100")

    def test_xor_shares_reconstruct(self):
        share_one, share_two = pprl_mpc.generate_shares(self.first)
        self.assertEqual(pprl_mpc.reconstruct_from_shares(share_one, share_two), self.first)

    def test_trusted_csp_equals_direct_plaintext_dice(self):
        a_one, a_two = pprl_mpc.generate_shares(self.first)
        b_one, b_two = pprl_mpc.generate_shares(self.second)
        reconstructed_score = pprl_mpc.trusted_csp_dice_from_shares(
            a_one, a_two, b_one, b_two
        )
        self.assertEqual(reconstructed_score, pprl_mpc.dice_coefficient(self.first, self.second))

    def test_mismatched_share_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            pprl_mpc.reconstruct_from_shares(bitarray("0"), bitarray("00"))

    def test_blocking_skips_incomplete_keys(self):
        party = pprl_mpc.Party("test", age_block_window=0)
        party.block_keys = [("2023-03-01", "f"), ("", "f"), ("2023-03-01", "")]
        self.assertEqual(pprl_mpc.build_block_index(party), {("2023-03-01", "f"): [0]})


class OutputPrivacyTests(unittest.TestCase):
    def test_output_ids_are_deterministic_and_source_scoped(self):
        first = pseudonymize_record_id("icare", 12, OUTPUT_KEY)
        self.assertEqual(first, pseudonymize_record_id("icare", 12, OUTPUT_KEY))
        self.assertNotEqual(first, pseudonymize_record_id("mindd", 12, OUTPUT_KEY))
        self.assertNotEqual(first, "12")
        self.assertEqual(len(first), 24)

    def test_secret_fingerprint_does_not_expose_secret(self):
        fingerprint = secret_fingerprint(TEST_SECRET)
        self.assertEqual(len(fingerprint), 16)
        self.assertNotIn(TEST_SECRET, fingerprint)


if __name__ == "__main__":
    unittest.main()
