"""Index of adjacent pair occurrences in linked token sequences."""

from collections import defaultdict


class PairIndex:
    def __init__(self):
        self._occurrences: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)

    def add(self, pair: tuple[int, int], document_id: int, left_node_id: int) -> None:
        self._occurrences[pair].add((document_id, left_node_id))

    def remove(self, pair: tuple[int, int], document_id: int, left_node_id: int) -> None:
        occurrences = self._occurrences.get(pair)
        key = (document_id, left_node_id)
        if occurrences is None or key not in occurrences:
            raise KeyError(f"pair occurrence not indexed: {pair} at {key}")
        occurrences.remove(key)
        if not occurrences:
            del self._occurrences[pair]

    def occurrences(self, pair: tuple[int, int]) -> set[tuple[int, int]]:
        return set(self._occurrences.get(pair, ()))

    def count(self, pair: tuple[int, int]) -> int:
        return len(self._occurrences.get(pair, ()))

    def pairs(self):
        return self._occurrences.keys()
