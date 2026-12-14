"""Custom exceptions raised by Bodhi tokenizer components."""


class TokenizerError(Exception):
    """Base class for tokenizer errors."""


class CodecInputError(TokenizerError):
    """Invalid input supplied to the byte codec."""


class InvalidTokenIdError(TokenizerError):
    """A token ID is unknown or invalid for the requested operation."""


class InvalidUTF8Error(TokenizerError):
    """A byte sequence is not valid UTF-8."""


class VocabularyError(TokenizerError):
    """The vocabulary or a merge rule violates an invariant."""


class TrainingError(TokenizerError):
    """BPE training failed or encountered inconsistent state."""


class CheckpointError(TokenizerError):
    """A training checkpoint is invalid or corrupt."""
