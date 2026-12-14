"""Incremental BPE trainer using linked nodes, an occurrence index, and a lazy heap."""

from pathlib import Path

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.structures.sequence import LinkedSequence
from bodhi.tokenizer.structures.pair_index import PairIndex
from bodhi.tokenizer.structures.pair_stats import PairStats, count_pairs
from bodhi.tokenizer.structures.priority_queue import PairPriorityQueue
from bodhi.tokenizer.vocabulary.merge_rules import MergeRule
from bodhi.tokenizer.training.reference_bpe import _build_tokenizer
from bodhi.tokenizer.serialization.checkpoint import save_training_checkpoint
from bodhi.tokenizer.errors import TrainingError


class IncrementalBPETrainer:
    def __init__(self, config: TokenizerConfig):
        self.config = config
        self.pair_index = PairIndex()
        self.pair_stats = PairStats()
        self.priority_queue = PairPriorityQueue()

    def _add_edge(self, sequence: LinkedSequence, left_node_id: int) -> None:
        left = sequence.node(left_node_id)
        if left is None or not left.active or left.next_id is None:
            return
        right = sequence.node(left.next_id)
        pair = (left.token_id, right.token_id)
        self.pair_index.add(pair, sequence.document_id, left.node_id)
        count = self.pair_stats.increment(pair)
        self.priority_queue.set_count(pair, count)

    def _remove_edge(self, sequence: LinkedSequence, left_node_id: int) -> None:
        left = sequence.node(left_node_id)
        if left is None or not left.active or left.next_id is None:
            return
        right = sequence.node(left.next_id)
        pair = (left.token_id, right.token_id)
        self.pair_index.remove(pair, sequence.document_id, left.node_id)
        count = self.pair_stats.decrement(pair)
        self.priority_queue.set_count(pair, count)

    def _merge_at(self, sequence: LinkedSequence, left_node_id: int, new_id: int) -> None:
        left = sequence.node(left_node_id)
        if left is None or not left.active or left.next_id is None:
            return
        right = sequence.node(left.next_id)
        if right is None or not right.active:
            return
        prev_id, next_id = left.prev_id, right.next_id
        if prev_id is not None:
            self._remove_edge(sequence, prev_id)
        self._remove_edge(sequence, left_node_id)
        self._remove_edge(sequence, right.node_id)
        sequence.merge(left_node_id, new_id)
        if prev_id is not None:
            self._add_edge(sequence, prev_id)
        if next_id is not None:
            self._add_edge(sequence, left_node_id)

    def _build_indexes(self, sequences: list[LinkedSequence]) -> None:
        self.pair_index = PairIndex()
        self.pair_stats = PairStats()
        self.priority_queue = PairPriorityQueue()
        for sequence in sequences:
            for left, _ in sequence.iter_edges():
                self._add_edge(sequence, left.node_id)

    def _diagnose(self, sequences: list[LinkedSequence]) -> None:
        actual = [sequence.to_token_ids() for sequence in sequences]
        expected = count_pairs(actual)
        if dict(expected) != dict(self.pair_stats.counts):
            raise TrainingError("incremental pair counts disagree with a full recount")
        indexed = {pair: self.pair_index.count(pair) for pair in self.pair_index.pairs()}
        if indexed != dict(self.pair_stats.counts):
            raise TrainingError("pair occurrence index disagrees with pair statistics")
        for sequence in sequences:
            sequence.validate()

    def train(
        self, documents: list[bytes] | None = None, *,
        initial_sequences: list[list[int]] | None = None,
        initial_rules: list[MergeRule] | None = None,
        fingerprint: str = "", checkpoint_path: str | Path | None = None,
    ):
        if initial_sequences is None:
            if documents is None:
                raise ValueError("documents are required for a new training run")
            from bodhi.tokenizer.preprocessing.byte_codec import ByteCodec
            codec = ByteCodec()
            raw_sequences = [codec.encode_bytes(document) for document in documents]
        else:
            raw_sequences = [list(sequence) for sequence in initial_sequences]
        sequences = [LinkedSequence(doc_id, tokens) for doc_id, tokens in enumerate(raw_sequences)]
        rules = list(initial_rules or [])
        if len(rules) > self.config.max_merges:
            raise ValueError("checkpoint already exceeds configured vocabulary size")
        self._build_indexes(sequences)

        while len(rules) < self.config.max_merges:
            pair, frequency = self.priority_queue.peek_best()
            if pair is None or frequency < self.config.min_frequency:
                break
            occurrences = sorted(
                self.pair_index.occurrences(pair),
                key=lambda item: (item[0], sequences[item[0]].node(item[1]).offset, item[1]),
            )
            if not occurrences:
                raise TrainingError("priority queue selected a pair with no indexed occurrences")
            new_id = 272 + len(rules)
            rules.append(MergeRule(pair[0], pair[1], new_id, frequency, len(rules)))
            for document_id, left_node_id in occurrences:
                sequence = sequences[document_id]
                left = sequence.node(left_node_id)
                if left is None or not left.active or left.next_id is None:
                    continue
                right = sequence.node(left.next_id)
                if right is None or not right.active:
                    continue
                if (left.token_id, right.token_id) != pair:
                    continue
                self._merge_at(sequence, left_node_id, new_id)
            if self.config.diagnostic_interval and len(rules) % self.config.diagnostic_interval == 0:
                self._diagnose(sequences)
            if checkpoint_path and self.config.checkpoint_interval and len(rules) % self.config.checkpoint_interval == 0:
                save_training_checkpoint(
                    checkpoint_path, self.config, [seq.to_token_ids() for seq in sequences],
                    rules, fingerprint, "incremental"
                )

        self._diagnose(sequences)
        if checkpoint_path:
            save_training_checkpoint(
                checkpoint_path, self.config, [seq.to_token_ids() for seq in sequences],
                rules, fingerprint, "incremental"
            )
        return _build_tokenizer(self.config, rules)
