"""Unit tests for the fixed-count RSA retry protocol."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

import generate_rsa_data as rsa


class ExactRSAGenerationTests(unittest.TestCase):
    def test_first_attempt_preserves_original_seed(self):
        seeds = rsa.realization_attempt_seeds(12345, 4)
        self.assertEqual(seeds[0], 12345)
        self.assertEqual(seeds, rsa.realization_attempt_seeds(12345, 4))
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_incomplete_attempt_is_retried(self):
        incomplete = np.zeros((rsa.LATTICE_SIZE**2 - 1, rsa.DIMENSIONS))
        complete = np.zeros((rsa.LATTICE_SIZE**2, rsa.DIMENSIONS))

        with patch.object(
            rsa.LatticeGenerator,
            "generate_rsa",
            side_effect=[incomplete, complete],
        ) as generate:
            _, points, attempts, accepted_seed, _ = (
                rsa.generate_exact_rsa_pattern(12345, max_realization_attempts=2)
            )

        self.assertEqual(generate.call_count, 2)
        self.assertEqual(points.shape, (rsa.LATTICE_SIZE**2, rsa.DIMENSIONS))
        self.assertEqual(attempts, 2)
        self.assertEqual(
            accepted_seed, rsa.realization_attempt_seeds(12345, 2)[1]
        )

    def test_retry_limit_fails_loudly(self):
        incomplete = np.zeros((rsa.LATTICE_SIZE**2 - 1, rsa.DIMENSIONS))
        with patch.object(
            rsa.LatticeGenerator,
            "generate_rsa",
            return_value=incomplete,
        ) as generate:
            with self.assertRaisesRegex(RuntimeError, "best count: 224"):
                rsa.generate_exact_rsa_pattern(
                    12345, max_realization_attempts=3
                )

        self.assertEqual(generate.call_count, 3)

    def test_aggregate_rejects_incomplete_realization(self):
        result = {
            "ens_idx": 0,
            "n_placed": rsa.LATTICE_SIZE**2 - 1,
            "generation_attempts": 1,
            "accepted_seed": 12345,
            "results": {},
        }
        with self.assertRaisesRegex(ValueError, "incomplete RSA realizations"):
            rsa.aggregate([result])


if __name__ == "__main__":
    unittest.main()
