"""Corpus preparation with explicit per-document boundaries."""

import hashlib
from collections.abc import Iterable

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.errors import CodecInputError
from bodhi.tokenizer.preprocessing.normalization import Normalizer


def prepare_corpus(corpus: Iterable[str | bytes], config: TokenizerConfig) -> tuple[list[bytes], str]:
    """Normalize and encode documents; returns independent byte strings and a SHA-256 fingerprint."""
    normalizer = Normalizer(config.normalization)
    documents: list[bytes] = []
    digest = hashlib.sha256()
    for index, document in enumerate(corpus):
        if isinstance(document, str):
            raw = normalizer.normalize(document).encode("utf-8")
        elif isinstance(document, bytes):
            raw = document
        else:
            raise CodecInputError(
                f"corpus document {index} must be str or bytes, got {type(document).__name__}"
            )
        documents.append(raw)
        digest.update(index.to_bytes(8, "big"))
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return documents, digest.hexdigest()
