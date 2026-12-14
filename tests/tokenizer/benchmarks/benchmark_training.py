"""Run with: python -m tests.tokenizer.benchmarks.benchmark_training"""

import platform
import time
import tracemalloc

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.training.trainer import BPETrainer


def main() -> None:
    corpus = [
        ("Bodhi is an independent AI research project. " * 100),
        ("Tokenizer benchmarks measure correctness and speed. " * 100),
        ("Indonesia العربية हिन्दी 中文 日本語 한국어 😀 " * 100),
    ]
    config = TokenizerConfig(vocab_size=2_000, min_frequency=2, diagnostic_interval=100)
    print(f"Python: {platform.python_version()} | Platform: {platform.platform()}")
    for implementation in ("reference", "incremental"):
        tracemalloc.start(); start = time.perf_counter()
        tokenizer = BPETrainer(config).train(corpus, implementation=implementation)
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        print(f"{implementation}: {elapsed:.3f}s | peak={peak / 1024 / 1024:.2f} MiB | vocab={tokenizer.vocab_size}")

if __name__ == "__main__": main()
