"""Train and save a Bodhi tokenizer from UTF-8 text files.

Example:
    python scripts/train_tokenizer.py data/corpus.txt --vocab-size 32000 --implementation incremental
"""

import argparse
from pathlib import Path

from bodhi.tokenizer import BPETrainer, TokenizerConfig
from bodhi.tokenizer.serialization.save import save_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Bodhi byte-level BPE tokenizer.")
    parser.add_argument("corpus", nargs="+", help="UTF-8 text files; each file is a separate document")
    parser.add_argument("--output", default="artifacts/bodhi_tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--normalization", choices=("none", "NFC", "NFKC"), default="none")
    parser.add_argument("--implementation", choices=("reference", "incremental"), default="incremental")
    parser.add_argument("--checkpoint", default=None, help="optional training checkpoint path")
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    parser.add_argument("--diagnostic-interval", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    documents = []
    for filename in args.corpus:
        path = Path(filename)
        if not path.is_file():
            raise SystemExit(f"Corpus file not found: {path}")
        documents.append(path.read_text(encoding="utf-8"))

    config = TokenizerConfig(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        normalization=args.normalization,
        checkpoint_interval=args.checkpoint_interval,
        diagnostic_interval=args.diagnostic_interval,
    )
    tokenizer = BPETrainer(config).train(
        documents,
        implementation=args.implementation,
        checkpoint_path=args.checkpoint,
    )
    save_tokenizer(tokenizer, args.output)
    print(f"Saved tokenizer: {args.output}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Learned merges: {len(tokenizer.merge_rules)}")


if __name__ == "__main__":
    main()
