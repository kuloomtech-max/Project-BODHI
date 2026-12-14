import unittest
from bodhi.tokenizer.structures.sequence import LinkedSequence

class TestLinkedSequence(unittest.TestCase):
    def test_merge_keeps_order(self):
        seq = LinkedSequence(0, [1, 2, 3, 4])
        seq.merge(1, 10); self.assertEqual(seq.to_token_ids(), [1, 10, 4]); seq.validate()
    def test_empty(self):
        seq = LinkedSequence(0, []); self.assertEqual(seq.to_token_ids(), []); seq.validate()

if __name__ == "__main__": unittest.main()
