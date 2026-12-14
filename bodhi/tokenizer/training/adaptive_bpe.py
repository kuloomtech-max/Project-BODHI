"""Experimental multilingual weighted-frequency BPE trainer."""

from collections import Counter
from collections.abc import Mapping, Iterable

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.preprocessing.corpus import prepare_corpus
from bodhi.tokenizer.structures.pair_stats import count_pairs
from bodhi.tokenizer.training.reference_bpe import apply_merge, _build_tokenizer
from bodhi.tokenizer.vocabulary.merge_rules import MergeRule


class AdaptiveBPETrainer:
    """Experimental trainer; integer language weights keep scoring deterministic."""

    def __init__(self, config: TokenizerConfig):
        self.config = config

    def train(
        self, corpora: Mapping[str, Iterable[str | bytes]],
        language_weights: Mapping[str, int],
    ):
        if not corpora:
            raise ValueError("at least one language corpus is required")
        if set(corpora) - set(language_weights):
            raise ValueError("every language must have an integer weight")
        if any(type(weight) is not int or weight < 0 for weight in language_weights.values()):
            raise ValueError("language weights must be non-negative integers")
        sequences_by_language: dict[str, list[list[int]]] = {}
        for language, corpus in corpora.items():
            docs, _ = prepare_corpus(corpus, self.config)
            from bodhi.tokenizer.preprocessing.byte_codec import ByteCodec
            codec = ByteCodec()
            sequences_by_language[language] = [codec.encode_bytes(doc) for doc in docs]
        rules: list[MergeRule] = []
        while len(rules) < self.config.max_merges:
            aggregate: Counter[tuple[int, int]] = Counter()
            raw_total: Counter[tuple[int, int]] = Counter()
            for language, sequences in sequences_by_language.items():
                counts = count_pairs(sequences)
                for pair, count in counts.items():
                    aggregate[pair] += count * language_weights[language]
                    raw_total[pair] += count
            if not aggregate:
                break
            best_score = max(aggregate.values())
            pair = min(pair for pair, score in aggregate.items() if score == best_score)
            frequency = raw_total[pair]
            if frequency < self.config.min_frequency or best_score <= 0:
                break
            new_id = 272 + len(rules)
            rules.append(MergeRule(pair[0], pair[1], new_id, frequency, len(rules)))
            for sequences in sequences_by_language.values():
                apply_merge(sequences, pair, new_id)
        return _build_tokenizer(self.config, rules)
