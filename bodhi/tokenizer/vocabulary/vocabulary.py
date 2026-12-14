"""Token-ID to byte-sequence mapping."""

import base64
from typing import Any

from bodhi.tokenizer.errors import VocabularyError
from bodhi.tokenizer.vocabulary.special_tokens import (
    BYTE_TOKEN_OFFSET, FIRST_MERGE_TOKEN_ID, DEFAULT_SPECIAL_TOKENS,
)


class Vocabulary:
    """Vocabulary with 16 special IDs, 256 byte IDs, then learned tokens."""

    def __init__(self, special_tokens: tuple[str, ...] | list[str] = DEFAULT_SPECIAL_TOKENS):
        if len(special_tokens) != 16 or len(set(special_tokens)) != 16:
            raise VocabularyError("exactly 16 unique special tokens are required")
        self.special_tokens = tuple(special_tokens)
        self.special_to_id = {token: i for i, token in enumerate(self.special_tokens)}
        self.id_to_special = {i: token for i, token in enumerate(self.special_tokens)}
        self.id_to_bytes: dict[int, bytes] = {
            BYTE_TOKEN_OFFSET + value: bytes((value,)) for value in range(256)
        }
        self._next_id = FIRST_MERGE_TOKEN_ID

    @property
    def size(self) -> int:
        return self._next_id

    @property
    def next_id(self) -> int:
        return self._next_id

    def add_merge(self, left_id: int, right_id: int, new_id: int | None = None) -> int:
        if left_id not in self.id_to_bytes or right_id not in self.id_to_bytes:
            raise VocabularyError(f"merge references unknown byte token: ({left_id}, {right_id})")
        expected = self._next_id
        if new_id is None:
            new_id = expected
        if new_id != expected:
            raise VocabularyError(f"new token ID must be sequential: expected {expected}, got {new_id}")
        self.id_to_bytes[new_id] = self.id_to_bytes[left_id] + self.id_to_bytes[right_id]
        self._next_id += 1
        return new_id

    def bytes_for(self, token_id: int) -> bytes:
        try:
            return self.id_to_bytes[token_id]
        except (KeyError, TypeError) as exc:
            raise VocabularyError(f"token ID {token_id!r} has no byte representation") from exc

    def special_id(self, token: str) -> int:
        try:
            return self.special_to_id[token]
        except KeyError as exc:
            raise VocabularyError(f"unknown special token {token!r}") from exc

    def special_string(self, token_id: int) -> str:
        try:
            return self.id_to_special[token_id]
        except KeyError as exc:
            raise VocabularyError(f"token ID {token_id!r} is not a special token") from exc

    def is_special(self, token_id: int) -> bool:
        return token_id in self.id_to_special

    def to_dict(self) -> dict[str, Any]:
        learned = [
            {"id": token_id, "bytes_b64": base64.b64encode(value).decode("ascii")}
            for token_id, value in sorted(self.id_to_bytes.items())
            if token_id >= FIRST_MERGE_TOKEN_ID
        ]
        return {"special_tokens": list(self.special_tokens), "learned_tokens": learned}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Vocabulary":
        vocab = cls(data["special_tokens"])
        for item in data.get("learned_tokens", []):
            token_id = int(item["id"])
            raw = base64.b64decode(item["bytes_b64"], validate=True)
            if token_id != vocab._next_id:
                raise VocabularyError("learned token IDs must be contiguous and ordered")
            vocab.id_to_bytes[token_id] = raw
            vocab._next_id += 1
        return vocab
