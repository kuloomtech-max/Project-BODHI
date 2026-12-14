import unittest
from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.training.trainer import BPETrainer

class TestDifferentialBPE(unittest.TestCase):
    def test_reference_and_incremental_match(self):
        corpus = ["abababab", "ababacaba", "aaaaaa", "hello hello", "中文😀中文", "abab"]
        config = TokenizerConfig(vocab_size=290, min_frequency=1, diagnostic_interval=1)
        reference = BPETrainer(config).train(corpus, implementation="reference")
        incremental = BPETrainer(config).train(corpus, implementation="incremental")
        self.assertEqual(reference.merge_rules.to_list(), incremental.merge_rules.to_list())
        for text in corpus + ["unseen text😀"]:
            self.assertEqual(reference.encode(text), incremental.encode(text))
            self.assertEqual(incremental.decode(incremental.encode(text)), text)

if __name__ == "__main__": unittest.main()
