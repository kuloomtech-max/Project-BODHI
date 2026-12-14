"""UTF-8 byte encoding and decoding for Bodhi."""

from collections.abc import Iterable
from typing import Literal

from bodhi.tokenizer.errors import CodecInputError, InvalidTokenIdError, InvalidUTF8Error


class ByteCodec:
    BYTE_TOKEN_OFFSET = 16
    BYTE_VOCAB_SIZE = 256
    FIRST_BYTE_TOKEN_ID = 16
    LAST_BYTE_TOKEN_ID = 271

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise CodecInputError("encode() expects a string")
        try:
            return self.encode_bytes(text.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise CodecInputError("input cannot be encoded as UTF-8") from exc

    def encode_bytes(self, data: bytes | bytearray | memoryview) -> list[int]:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise CodecInputError("encode_bytes() expects bytes-like input")
        return [value + self.BYTE_TOKEN_OFFSET for value in bytes(data)]

    def token_ids_to_bytes(self, token_ids: Iterable[int]) -> bytes:
        try:
            iterator = iter(token_ids)
        except TypeError as exc:
            raise CodecInputError("token_ids must be iterable") from exc
        output = bytearray()
        for position, token_id in enumerate(iterator):
            if type(token_id) is not int or not (16 <= token_id <= 271):
                raise InvalidTokenIdError(
                    f"invalid byte token ID {token_id!r} at position {position}; expected 16..271"
                )
            output.append(token_id - self.BYTE_TOKEN_OFFSET)
        return bytes(output)

    def decode(self, token_ids: Iterable[int], errors: Literal["strict", "replace"] = "strict") -> str:
        if errors not in {"strict", "replace"}:
            raise CodecInputError("errors must be 'strict' or 'replace'")
        raw = self.token_ids_to_bytes(token_ids)
        try:
            return raw.decode("utf-8", errors=errors)
        except UnicodeDecodeError as exc:
            raise InvalidUTF8Error("byte tokens contain malformed UTF-8") from exc
