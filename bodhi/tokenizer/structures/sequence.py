"""Doubly linked token sequence used by the incremental BPE trainer."""

from dataclasses import dataclass
from collections.abc import Iterator


@dataclass(slots=True)
class SequenceNode:
    node_id: int
    token_id: int
    offset: int
    prev_id: int | None = None
    next_id: int | None = None
    active: bool = True


class LinkedSequence:
    def __init__(self, document_id: int, token_ids: list[int]):
        self.document_id = document_id
        self.nodes: dict[int, SequenceNode] = {}
        self.head_id: int | None = None
        self.tail_id: int | None = None
        previous: int | None = None
        for offset, token_id in enumerate(token_ids):
            node_id = offset
            node = SequenceNode(node_id, token_id, offset, prev_id=previous)
            self.nodes[node_id] = node
            if previous is None:
                self.head_id = node_id
            else:
                self.nodes[previous].next_id = node_id
            previous = node_id
        self.tail_id = previous

    def node(self, node_id: int | None) -> SequenceNode | None:
        if node_id is None:
            return None
        return self.nodes[node_id]

    def iter_nodes(self) -> Iterator[SequenceNode]:
        current = self.head_id
        while current is not None:
            node = self.nodes[current]
            if node.active:
                yield node
            current = node.next_id

    def iter_edges(self):
        for node in self.iter_nodes():
            if node.next_id is not None:
                yield node, self.nodes[node.next_id]

    def to_token_ids(self) -> list[int]:
        return [node.token_id for node in self.iter_nodes()]

    def merge(self, left_id: int, new_token_id: int) -> tuple[int | None, int, int, int | None]:
        """Merge left node with its next node; return (prev,left,right,next)."""
        left = self.nodes[left_id]
        if not left.active or left.next_id is None:
            raise ValueError("cannot merge an inactive node or sequence tail")
        right = self.nodes[left.next_id]
        if not right.active:
            raise ValueError("right merge node is inactive")
        previous_id, next_id = left.prev_id, right.next_id
        left.token_id = new_token_id
        left.next_id = next_id
        if next_id is None:
            self.tail_id = left_id
        else:
            self.nodes[next_id].prev_id = left_id
        right.active = False
        right.prev_id = None
        right.next_id = None
        return previous_id, left_id, right.node_id, next_id

    def validate(self) -> None:
        seen: set[int] = set()
        previous = None
        current = self.head_id
        while current is not None:
            if current in seen:
                raise AssertionError("linked sequence contains a cycle")
            seen.add(current)
            node = self.nodes[current]
            if not node.active or node.prev_id != previous:
                raise AssertionError("linked sequence links are inconsistent")
            previous = current
            current = node.next_id
        if previous != self.tail_id:
            raise AssertionError("linked sequence tail is inconsistent")
