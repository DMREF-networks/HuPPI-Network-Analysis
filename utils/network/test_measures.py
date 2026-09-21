"""Focused checks for the weighted Ollivier-Ricci implementation."""

import unittest

import numpy as np

from utils.network.measures import Network_Measures


class OllivierRicciCurvatureTests(unittest.TestCase):
    def setUp(self):
        self.measures = Network_Measures()

    def test_equilateral_triangle_has_half_curvature(self):
        edges = np.asarray(
            [[0, 1, 1.0], [1, 2, 1.0], [0, 2, 1.0]], dtype=float
        )
        result = self.measures.ollivier_ricci_curvature(edges)
        np.testing.assert_allclose(result[:, 2], 0.5, atol=1e-12)

    def test_uniform_length_rescaling_leaves_curvature_unchanged(self):
        edges = np.asarray(
            [
                [0, 1, 0.7],
                [1, 2, 1.1],
                [2, 3, 1.3],
                [3, 0, 0.9],
                [0, 2, 1.5],
            ],
            dtype=float,
        )
        scaled = edges.copy()
        scaled[:, 2] *= 4.25
        original_result = self.measures.ollivier_ricci_curvature(edges)
        scaled_result = self.measures.ollivier_ricci_curvature(scaled)
        np.testing.assert_allclose(
            original_result[:, 2], scaled_result[:, 2], atol=1e-12
        )

    def test_non_geodesic_edge_uses_shortest_path_denominator(self):
        edges = np.asarray(
            [[0, 1, 10.0], [0, 2, 1.0], [2, 1, 1.0]], dtype=float
        )
        result = self.measures.ollivier_ricci_curvature(edges)
        self.assertAlmostEqual(result[0, 2], 10.0 / 11.0, places=12)


if __name__ == "__main__":
    unittest.main()
