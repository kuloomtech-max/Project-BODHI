"""Ordered BPE merge history."""

from dataclasses import asdict, dataclass
from typing import Any, Iterable

from bodhi.tokenizer.errors import VocabularyError


@dataclass(frozen=True, slots=True)
class MergeRule:
    left_id: int
    right_id: int
    new_id: int
    frequency: int = 0
    rank: int = 0

    @property
    def pair(self) -> tuple[int, int]:
        return (self.left_id, self.right_id)


class MergeRules:
    def __init__(self, rules: Iterable[MergeRule] = ()):
        self.rules: list[MergeRule] = []
        self.pair_to_rule: dict[tuple[int, int], MergeRule] = {}
        for rule in rules:
            self.add(rule)

    def add(self, rule: MergeRule) -> None:
        if rule.pair in self.pair_to_rule:
            raise VocabularyError(f"duplicate BPE pair in merge history: {rule.pair}")
        expected_rank = len(self.rules)
        if rule.rank != expected_rank:
            raise VocabularyError(f"merge rank must be {expected_rank}, got {rule.rank}")
        if rule.new_id != 272 + expected_rank:
            raise VocabularyError(f"merge token ID must be {272 + expected_rank}, got {rule.new_id}")
        self.rules.append(rule)
        self.pair_to_rule[rule.pair] = rule

    def __len__(self) -> int:
        return len(self.rules)

    def __iter__(self):
        return iter(self.rules)

    def to_list(self) -> list[dict[str, Any]]:
        return [asdict(rule) for rule in self.rules]

    @classmethod
    def from_list(cls, values: list[dict[str, Any]]) -> "MergeRules":
        return cls(MergeRule(**value) for value in values)
