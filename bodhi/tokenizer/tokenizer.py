"""High-level Bodhi tokenizer API."""

from typing import Any

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.vocabulary.vocabulary import Vocabulary
from bodhi.tokenizer.vocabulary.merge_rules import MergeRules
from bodhi.tokenizer.runtime.encoder import Encoder
from bodhi.tokenizer.runtime.decoder import Decoder
from bodhi.tokenizer.preprocessing.normalization import Normalizer


class Tokenizer:
    def __init__(self, vocabulary: Vocabulary, merge_rules: MergeRules, config: TokenizerConfig):
        self.vocabulary = vocabulary
        self.merge_rules = merge_rules
        self.config = config
        self.encoder = Encoder(vocabulary, merge_rules)
        self.decoder = Decoder(vocabulary)
        self.normalizer = Normalizer(config.normalization)

    @property
    def vocab_size(self) -> int:
        return self.vocabulary.size

    def encode(self, text: str, *, allow_special_tokens: bool = False) -> list[int]:
        normalized = self.normalizer.normalize(text)
        return self.encoder.encode(normalized, allow_special_tokens=allow_special_tokens)

    def decode(
        self, token_ids, *, errors: str = "strict", skip_special_tokens: bool = False
    ) -> str:
        return self.decoder.decode(
            token_ids, errors=errors, skip_special_tokens=skip_special_tokens
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "bodhi-tokenizer",
            "format_version": 1,
            "config": self.config.to_dict(),
            "vocabulary": self.vocabulary.to_dict(),
            "merge_rules": self.merge_rules.to_list(),
        }
