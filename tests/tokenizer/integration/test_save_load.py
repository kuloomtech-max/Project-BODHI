import tempfile
import unittest
from pathlib import Path
from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.training.trainer import BPETrainer
from bodhi.tokenizer.serialization.save import save_tokenizer
from bodhi.tokenizer.serialization.load import load_tokenizer

class TestSaveLoad(unittest.TestCase):
    def test_model_roundtrip(self):
        tokenizer = BPETrainer(TokenizerConfig(vocab_size=285, min_frequency=1)).train(["banana banana", "bandana"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            save_tokenizer(tokenizer, path); loaded = load_tokenizer(path)
            self.assertEqual(loaded.merge_rules.to_list(), tokenizer.merge_rules.to_list())
            self.assertEqual(loaded.encode("banana"), tokenizer.encode("banana"))

if __name__ == "__main__": unittest.main()
