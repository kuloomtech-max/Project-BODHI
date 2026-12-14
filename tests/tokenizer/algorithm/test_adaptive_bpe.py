import unittest
from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.training.adaptive_bpe import AdaptiveBPETrainer

class TestAdaptiveBPE(unittest.TestCase):
    def test_multilingual_weighted_training_roundtrip(self):
        trainer = AdaptiveBPETrainer(TokenizerConfig(vocab_size=290, min_frequency=1))
        tokenizer = trainer.train(
            {"English": ["abababab", "hello hello"], "Indonesian": ["bahasa indonesia", "abab"]},
            {"English": 2, "Indonesian": 3},
        )
        for text in ["hello Bodhi", "bahasa indonesia", "中文😀"]:
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

if __name__ == "__main__": unittest.main()
