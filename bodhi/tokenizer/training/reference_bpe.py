"""Straightforward reference BPE trainer using a full recount per merge."""

from pathlib import Path

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.preprocessing.byte_codec import ByteCodec
from bodhi.tokenizer.structures.pair_stats import count_pairs
from bodhi.tokenizer.vocabulary.merge_rules import MergeRule, MergeRules
from bodhi.tokenizer.vocabulary.vocabulary import Vocabulary
from bodhi.tokenizer.tokenizer import Tokenizer
from bodhi.tokenizer.serialization.checkpoint import save_training_checkpoint


def apply_merge(sequences: list[list[int]], pair: tuple[int, int], new_id: int) -> None:
    """Replace pair occurrences left-to-right, without overlapping merges."""
    left_id, right_id = pair
    for doc_index, sequence in enumerate(sequences):
        output: list[int] = []
        index = 0
        while index < len(sequence):
            if index + 1 < len(sequence) and sequence[index] == left_id and sequence[index + 1] == right_id:
                output.append(new_id)
                index += 2
            else:
                output.append(sequence[index])
                index += 1
        sequences[doc_index] = output


class ReferenceBPETrainer:
    def __init__(self, config: TokenizerConfig):
        self.config = config

    def train(
        self, documents: list[bytes] | None = None, *,
        initial_sequences: list[list[int]] | None = None,
        initial_rules: list[MergeRule] | None = None,
        fingerprint: str = "", checkpoint_path: str | Path | None = None,
    ) -> Tokenizer:
        if initial_sequences is None:
            if documents is None:
                raise ValueError("documents are required for a new training run")
            codec = ByteCodec()
            sequences = [codec.encode_bytes(document) for document in documents]
        else:
            sequences = [list(sequence) for sequence in initial_sequences]
        rules = list(initial_rules or [])
        if len(rules) > self.config.max_merges:
            raise ValueError("checkpoint already exceeds configured vocabulary size")

        while len(rules) < self.config.max_merges:
            counts = count_pairs(sequences)
            if not counts:
                break
            frequency = max(counts.values())
            if frequency < self.config.min_frequency:
                break
            pair = min(pair for pair, count in counts.items() if count == frequency)
            new_id = 272 + len(rules)
            rules.append(MergeRule(pair[0], pair[1], new_id, frequency, len(rules)))
            apply_merge(sequences, pair, new_id)
            if checkpoint_path and self.config.checkpoint_interval and len(rules) % self.config.checkpoint_interval == 0:
                save_training_checkpoint(checkpoint_path, self.config, sequences, rules, fingerprint, "reference")

        if checkpoint_path:
            save_training_checkpoint(checkpoint_path, self.config, sequences, rules, fingerprint, "reference")
        return _build_tokenizer(self.config, rules)


def _build_tokenizer(config: TokenizerConfig, rules: list[MergeRule]) -> Tokenizer:
    vocab = Vocabulary(config.special_tokens)
    merge_rules = MergeRules()
    for rule in rules:
        vocab.add_merge(rule.left_id, rule.right_id, rule.new_id)
        merge_rules.add(rule)
    return Tokenizer(vocab, merge_rules, config)
