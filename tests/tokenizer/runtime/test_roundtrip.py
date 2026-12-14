import unittest
from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.training.trainer import BPETrainer

class TestRuntimeRoundTrip(unittest.TestCase):
    def test_unicode_roundtrip(self):
        corpus = ["hello hello", "Indonesia العربية हिन्दी 中文 日本語 😀"]
        tokenizer = BPETrainer(TokenizerConfig(vocab_size=290, min_frequency=1)).train(corpus)
        for text in corpus + ["new input with emoji 🧠"]:
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
    def test_special_tokens_are_not_auto_recognized(self):
        tokenizer = BPETrainer(TokenizerConfig(vocab_size=272)).train(["abc"])
        text = "<|eos|>"
        encoded = tokenizer.encode(text)
        self.assertNotIn(3, encoded)
        self.assertEqual(tokenizer.decode(encoded), text)
    def test_configured_nfc_normalization(self):
        config = TokenizerConfig(vocab_size=272, normalization="NFC")
        tokenizer = BPETrainer(config).train(["é"] )
        self.assertEqual(tokenizer.decode(tokenizer.encode("e\u0301")), "é")
    def test_authorized_special_token(self):
        tokenizer = BPETrainer(TokenizerConfig(vocab_size=272)).train(["abc"])
        ids = tokenizer.encode("A<|eos|>B", allow_special_tokens=True)
        self.assertIn(3, ids)
        self.assertEqual(tokenizer.decode(ids), "A<|eos|>B")

if __name__ == "__main__": unittest.main()
