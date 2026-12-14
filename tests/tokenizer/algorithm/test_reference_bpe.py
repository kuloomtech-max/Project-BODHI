import unittest
from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.training.trainer import BPETrainer

class TestReferenceBPE(unittest.TestCase):
    def test_learns_repeated_pair(self):
        config = TokenizerConfig(vocab_size=275, min_frequency=2)
        tokenizer = BPETrainer(config).train(["abab", "abab"], implementation="reference")
        self.assertEqual(len(tokenizer.merge_rules), 2)
        self.assertEqual(tokenizer.decode(tokenizer.encode("abab")), "abab")
    def test_documents_do_not_join(self):
        config = TokenizerConfig(vocab_size=273, min_frequency=2)
        tokenizer = BPETrainer(config).train(["a", "b"], implementation="reference")
        self.assertEqual(len(tokenizer.merge_rules), 0)

if __name__ == "__main__": unittest.main()
