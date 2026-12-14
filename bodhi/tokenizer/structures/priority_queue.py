"""Max-priority queue with deterministic ties and lazy invalidation."""

import heapq


class PairPriorityQueue:
    """Highest count wins; lexicographically smallest token pair breaks ties."""

    def __init__(self):
        self._heap: list[tuple[int, int, int, int]] = []
        self._versions: dict[tuple[int, int], int] = {}
        self._counts: dict[tuple[int, int], int] = {}

    def set_count(self, pair: tuple[int, int], count: int) -> None:
        if count < 0:
            raise ValueError("priority count cannot be negative")
        version = self._versions.get(pair, 0) + 1
        self._versions[pair] = version
        if count == 0:
            self._counts.pop(pair, None)
            return
        self._counts[pair] = count
        heapq.heappush(self._heap, (-count, pair[0], pair[1], version))

    def _discard_stale(self) -> None:
        while self._heap:
            negative_count, left, right, version = self._heap[0]
            pair = (left, right)
            if self._versions.get(pair) == version and self._counts.get(pair) == -negative_count:
                return
            heapq.heappop(self._heap)

    def peek_best(self) -> tuple[tuple[int, int] | None, int]:
        self._discard_stale()
        if not self._heap:
            return None, 0
        neg_count, left, right, _ = self._heap[0]
        return (left, right), -neg_count

    def __len__(self) -> int:
        return len(self._counts)
