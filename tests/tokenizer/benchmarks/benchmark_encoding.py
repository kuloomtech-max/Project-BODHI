"""Simple tokenizer throughput benchmark."""

import time
from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.training.trainer import BPETrainer


def main() -> None:
    training = ["Bodhi builds a tokenizer from byte-level merge statistics. " * 100]
    tokenizer = BPETrainer(TokenizerConfig(vocab_size=2_000)).train(training)
    text = "The quick brown fox jumps over the lazy dog. 😀 " * 1000
    start = time.perf_counter(); ids = tokenizer.encode(text); encode_time = time.perf_counter() - start
    start = time.perf_counter(); decoded = tokenizer.decode(ids); decode_time = time.perf_counter() - start
    assert decoded == text
    print(f"characters={len(text)} tokens={len(ids)} encode={encode_time:.4f}s decode={decode_time:.4f}s")

if __name__ == "__main__": main()
