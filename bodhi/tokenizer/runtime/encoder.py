"""Rank-priority BPE encoder using an indexed linked array and lazy heap."""

import heapq

from bodhi.tokenizer.preprocessing.byte_codec import ByteCodec
from bodhi.tokenizer.vocabulary.vocabulary import Vocabulary
from bodhi.tokenizer.vocabulary.merge_rules import MergeRules


class Encoder:
    def __init__(self, vocabulary: Vocabulary, merge_rules: MergeRules):
        self.vocabulary = vocabulary
        self.merge_rules = merge_rules
        self.codec = ByteCodec()

    def _encode_bytes(self, raw: bytes) -> list[int]:
        tokens = self.codec.encode_bytes(raw)
        if len(tokens) < 2 or not self.merge_rules.rules:
            return tokens
        size = len(tokens)
        previous = [i - 1 for i in range(size)]
        following = [i + 1 if i + 1 < size else -1 for i in range(size)]
        active = [True] * size
        versions = [0] * size
        heap: list[tuple[int, int, int]] = []
        pair_to_rule = self.merge_rules.pair_to_rule

        def push(index: int) -> None:
            if index < 0 or not active[index]:
                return
            versions[index] += 1
            right = following[index]
            if right < 0 or not active[right]:
                return
            rule = pair_to_rule.get((tokens[index], tokens[right]))
            if rule is not None:
                heapq.heappush(heap, (rule.rank, index, versions[index]))

        for index in range(size - 1):
            push(index)

        while heap:
            rank, left, version = heapq.heappop(heap)
            if not active[left] or versions[left] != version:
                continue
            right = following[left]
            if right < 0 or not active[right]:
                continue
            rule = pair_to_rule.get((tokens[left], tokens[right]))
            if rule is None or rule.rank != rank:
                continue
            prev = previous[left]
            nxt = following[right]
            tokens[left] = rule.new_id
            following[left] = nxt
            if nxt >= 0:
                previous[nxt] = left
            active[right] = False
            previous[right] = -1
            following[right] = -1
            push(prev)
            push(left)

        output: list[int] = []
        current = 0
        while current >= 0:
            if active[current]:
                output.append(tokens[current])
                current = following[current]
            else:
                current = following[current]
        return output

    def encode(self, text: str, *, allow_special_tokens: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Encoder.encode() expects a string")
        if not allow_special_tokens:
            return self._encode_bytes(text.encode("utf-8"))
        # Scan explicitly authorized special-token spellings; otherwise text remains ordinary bytes.
        special_strings = sorted(self.vocabulary.special_to_id, key=len, reverse=True)
        output: list[int] = []
        cursor = 0
        segment_start = 0
        while cursor < len(text):
            match = next((token for token in special_strings if text.startswith(token, cursor)), None)
            if match is None:
                cursor += 1
                continue
            if segment_start < cursor:
                output.extend(self._encode_bytes(text[segment_start:cursor].encode("utf-8")))
            output.append(self.vocabulary.special_to_id[match])
            cursor += len(match)
            segment_start = cursor
        if segment_start < len(text):
            output.extend(self._encode_bytes(text[segment_start:].encode("utf-8")))
        return output
