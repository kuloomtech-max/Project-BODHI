import unittest
from bodhi.tokenizer.structures.pair_stats import count_pairs, PairStats

class TestPairStats(unittest.TestCase):
    def test_overlapping_occurrences(self):
        self.assertEqual(count_pairs([[1, 1, 1]]), {(1, 1): 2})
    def test_document_boundaries(self):
        self.assertEqual(count_pairs([[1], [2]]), {})
    def test_deterministic_tie(self):
        stats = PairStats(); stats.increment((5, 1)); stats.increment((2, 9))
        self.assertEqual(stats.best_pair(), ((2, 9), 1))

if __name__ == "__main__": unittest.main()
