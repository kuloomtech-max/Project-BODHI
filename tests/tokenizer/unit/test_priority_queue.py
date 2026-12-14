import unittest
from bodhi.tokenizer.structures.priority_queue import PairPriorityQueue

class TestPriorityQueue(unittest.TestCase):
    def test_highest_count_and_lexicographic_tie(self):
        q = PairPriorityQueue(); q.set_count((3, 4), 2); q.set_count((1, 9), 2); q.set_count((0, 1), 1)
        self.assertEqual(q.peek_best(), ((1, 9), 2))
    def test_lazy_invalidation(self):
        q = PairPriorityQueue(); q.set_count((1, 2), 8); q.set_count((1, 2), 1)
        self.assertEqual(q.peek_best(), ((1, 2), 1))
        q.set_count((1, 2), 0); self.assertEqual(q.peek_best(), (None, 0))

if __name__ == "__main__": unittest.main()
