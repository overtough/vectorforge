import math
import unittest

from vectorforge import metrics
from vectorforge.metrics import (
    HIGHER_IS_BETTER,
    METRICS,
    cosine_similarity,
    distance_to_score,
    dot,
    euclidean,
    metric_distance,
    metric_score,
    score_to_distance,
)


class TestMetrics(unittest.TestCase):
    def test_dot(self):
        self.assertAlmostEqual(dot([1, 2, 3], [4, 5, 6]), 32.0)
        self.assertEqual(dot([], []), 0.0)

    def test_euclidean(self):
        self.assertAlmostEqual(euclidean([0, 0], [3, 4]), 5.0)
        self.assertAlmostEqual(euclidean([1, 2, 3], [4, 5, 6]), math.sqrt(27.0))
        self.assertEqual(euclidean([1.5, -2.0], [1.5, -2.0]), 0.0)

    def test_cosine(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [-1, 0]), -1.0)
        self.assertAlmostEqual(
            cosine_similarity([1, 2, 3], [4, 5, 6]),
            32.0 / (math.sqrt(14.0) * math.sqrt(77.0)),
        )

    def test_cosine_zero_vector_is_defined(self):
        self.assertEqual(cosine_similarity([0, 0, 0], [1, 2, 3]), 0.0)
        self.assertEqual(cosine_similarity([1, 2, 3], [0, 0, 0]), 0.0)
        self.assertEqual(cosine_similarity([0, 0], [0, 0]), 0.0)

    def test_dimension_mismatch_raises(self):
        for fn in (dot, euclidean, cosine_similarity):
            with self.assertRaises(ValueError):
                fn([1, 2], [1, 2, 3])

    def test_metric_score_dispatch(self):
        a, b = [1.0, 2.0], [3.0, 4.0]
        self.assertAlmostEqual(metric_score("dot", a, b), 11.0)
        self.assertAlmostEqual(metric_score("euclidean", a, b), math.sqrt(8.0))
        self.assertAlmostEqual(metric_score("cosine", a, b), 11.0 / (math.sqrt(5.0) * 5.0))
        with self.assertRaises(ValueError):
            metric_score("hamming", a, b)

    def test_distance_ordering_matches_score_ordering(self):
        a, b, c = [1.0, 0.0], [0.9, 0.1], [-1.0, 0.0]
        for metric in METRICS:
            sd = [metric_distance(metric, a, x) for x in (b, c)]
            sc = [metric_score(metric, a, x) for x in (b, c)]
            higher = HIGHER_IS_BETTER[metric]
            self.assertLess(sd[0], sd[1], metric)
            self.assertEqual(sc[0] > sc[1], higher, metric)

    def test_score_distance_round_trip(self):
        for metric in METRICS:
            for score in (0.0, 0.25, 1.0, 2.5, 100.0):
                if metric == "cosine" and score > 1.0:
                    continue
                back = distance_to_score(metric, score_to_distance(metric, score))
                self.assertAlmostEqual(back, score, places=9, msg=metric)

    def test_euclidean_internal_distance_is_squared(self):
        self.assertAlmostEqual(metric_distance("euclidean", [0, 0], [3, 4]), 25.0)
        self.assertAlmostEqual(distance_to_score("euclidean", 25.0), 5.0)

    def test_cosine_distance_clamped(self):
        self.assertLessEqual(distance_to_score("cosine", -1e-9), 1.0)
        self.assertGreaterEqual(distance_to_score("cosine", 2.0 + 1e-9), -1.0)

    def test_invalid_metric(self):
        with self.assertRaises(ValueError):
            score_to_distance("manhattan", 1.0)
        with self.assertRaises(ValueError):
            distance_to_score("manhattan", 1.0)
        with self.assertRaises(ValueError):
            metrics.validate_metric("manhattan")


if __name__ == "__main__":
    unittest.main()
