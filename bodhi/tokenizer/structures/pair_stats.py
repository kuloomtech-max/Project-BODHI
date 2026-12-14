"""Pair-frequency counting for reference and diagnostic implementations."""

from collections import Counter


def count_pairs(sequences: list[list[int]]) -> Counter[tuple[int, int]]:
    """Count every adjacent occurrence, including overlapping occurrences."""
    counts: Counter[tuple[int, int]] = Counter()
    for sequence in sequences:
        for index in range(len(sequence) - 1):
            counts[(sequence[index], sequence[index + 1])] += 1
    return counts


class PairStats:
    def __init__(self):
        self.counts: Counter[tuple[int, int]] = Counter()

    def increment(self, pair: tuple[int, int]) -> int:
        self.counts[pair] += 1
        return self.counts[pair]

    def decrement(self, pair: tuple[int, int]) -> int:
        if self.counts[pair] <= 0:
            raise ValueError(f"cannot decrement missing pair {pair}")
        self.counts[pair] -= 1
        if self.counts[pair] == 0:
            del self.counts[pair]
        return self.counts.get(pair, 0)

    def get(self, pair: tuple[int, int]) -> int:
        return self.counts.get(pair, 0)

    def best_pair(self) -> tuple[tuple[int, int] | None, int]:
        if not self.counts:
            return None, 0
        best_count = max(self.counts.values())
        best_pair = min(pair for pair, count in self.counts.items() if count == best_count)
        return best_pair, best_count
