"""Configuration for Bodhi's tokenizer."""

from dataclasses import asdict, dataclass, field
from typing import Any

from bodhi.tokenizer.vocabulary.special_tokens import DEFAULT_SPECIAL_TOKENS


@dataclass(slots=True)
class TokenizerConfig:
    """Stable, serializable tokenizer and BPE-training configuration."""

    vocab_size: int = 32_000
    min_frequency: int = 2
    normalization: str = "none"
    checkpoint_interval: int = 0
    diagnostic_interval: int = 100
    special_tokens: tuple[str, ...] = field(
        default_factory=lambda: tuple(DEFAULT_SPECIAL_TOKENS)
    )

    BYTE_TOKEN_OFFSET = 16
    BYTE_VOCAB_SIZE = 256
    FIRST_MERGE_TOKEN_ID = BYTE_TOKEN_OFFSET + BYTE_VOCAB_SIZE

    def __post_init__(self) -> None:
        if not isinstance(self.vocab_size, int) or isinstance(self.vocab_size, bool):
            raise TypeError("vocab_size must be an integer")
        if self.vocab_size < self.FIRST_MERGE_TOKEN_ID:
            raise ValueError("vocab_size must be at least 272")
        if self.min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval cannot be negative")
        if self.diagnostic_interval < 0:
            raise ValueError("diagnostic_interval cannot be negative")
        if self.normalization not in {"none", "NFC", "NFKC"}:
            raise ValueError("normalization must be 'none', 'NFC', or 'NFKC'")
        if len(self.special_tokens) != 16:
            raise ValueError("Bodhi's reserved-token layout requires exactly 16 special tokens")
        if len(set(self.special_tokens)) != 16:
            raise ValueError("special token strings must be unique")
        if any(not isinstance(token, str) or not token for token in self.special_tokens):
            raise ValueError("special token strings must be non-empty strings")

    @property
    def max_merges(self) -> int:
        return self.vocab_size - self.FIRST_MERGE_TOKEN_ID

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["special_tokens"] = list(self.special_tokens)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TokenizerConfig":
        values = dict(data)
        values["special_tokens"] = tuple(values.get("special_tokens", DEFAULT_SPECIAL_TOKENS))
        return cls(**values)
