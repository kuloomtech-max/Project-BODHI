import unittest
from bodhi.tokenizer.vocabulary.vocabulary import Vocabulary
from bodhi.tokenizer.vocabulary.merge_rules import MergeRule, MergeRules
from bodhi.tokenizer.errors import VocabularyError

class TestVocabulary(unittest.TestCase):
    def test_fixed_byte_id_mapping(self):
        vocab = Vocabulary()
        self.assertEqual(vocab.bytes_for(16), b"\x00")
        self.assertEqual(vocab.bytes_for(271), b"\xff")
        self.assertEqual(vocab.size, 272)
    def test_sequential_merge(self):
        vocab = Vocabulary()
        self.assertEqual(vocab.add_merge(16 + ord("a"), 16 + ord("b")), 272)
        self.assertEqual(vocab.bytes_for(272), b"ab")
    def test_invalid_merge_id(self):
        vocab = Vocabulary()
        with self.assertRaises(VocabularyError): vocab.add_merge(16, 17, 300)
    def test_merge_rule_order(self):
        rules = MergeRules([MergeRule(97, 98, 272, 2, 0)])
        self.assertEqual(len(rules), 1)
        with self.assertRaises(VocabularyError): rules.add(MergeRule(98, 97, 273, 1, 0))

if __name__ == "__main__": unittest.main()
