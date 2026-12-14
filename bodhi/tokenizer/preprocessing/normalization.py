"""Explicit, optional Unicode normalization."""

import unicodedata

from bodhi.tokenizer.errors import CodecInputError


class Normalizer:
    def __init__(self, mode: str = "none"):
        if mode not in {"none", "NFC", "NFKC"}:
            raise ValueError("normalization mode must be none, NFC, or NFKC")
        self.mode = mode

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            raise CodecInputError("normalizer expects a string")
        if self.mode == "none":
            return text
        return unicodedata.normalize(self.mode, text)
