"""Decoder for learned byte tokens and explicitly reserved special tokens."""

from collections.abc import Iterable
from typing import Literal

from bodhi.tokenizer.errors import InvalidTokenIdError, InvalidUTF8Error
from bodhi.tokenizer.vocabulary.vocabulary import Vocabulary


class Decoder:
    def __init__(self, vocabulary: Vocabulary):
        self.vocabulary = vocabulary

    def decode(
        self, token_ids: Iterable[int], *,
        errors: Literal["strict", "replace"] = "strict",
        skip_special_tokens: bool = False,
    ) -> str:
        if errors not in {"strict", "replace"}:
            raise ValueError("errors must be 'strict' or 'replace'")
        output: list[str] = []
        byte_buffer = bytearray()

        def flush() -> None:
            if not byte_buffer:
                return
            try:
                output.append(bytes(byte_buffer).decode("utf-8", errors=errors))
            except UnicodeDecodeError as exc:
                raise InvalidUTF8Error("token sequence contains malformed UTF-8") from exc
            byte_buffer.clear()

        for position, token_id in enumerate(token_ids):
            if type(token_id) is not int:
                raise InvalidTokenIdError(f"token at position {position} is not an integer")
            if self.vocabulary.is_special(token_id):
                flush()
                if not skip_special_tokens:
                    output.append(self.vocabulary.special_string(token_id))
                continue
            try:
                byte_buffer.extend(self.vocabulary.bytes_for(token_id))
            except Exception as exc:
                if isinstance(exc, InvalidTokenIdError):
                    raise
                raise InvalidTokenIdError(f"unknown token ID {token_id} at position {position}") from exc
        flush()
        return "".join(output)
