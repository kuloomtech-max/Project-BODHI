import tempfile
import unittest
from pathlib import Path
from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.training.trainer import BPETrainer

class TestCheckpoint(unittest.TestCase):
    def test_training_checkpoint_resume(self):
        config = TokenizerConfig(vocab_size=285, min_frequency=1, checkpoint_interval=2)
        corpus = ["abababab", "abcabc", "banana banana"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.json"
            original = BPETrainer(config).train(corpus, implementation="incremental", checkpoint_path=path)
            resumed = BPETrainer.resume(path, implementation="incremental")
            self.assertEqual(original.merge_rules.to_list(), resumed.merge_rules.to_list())

if __name__ == "__main__": unittest.main()
