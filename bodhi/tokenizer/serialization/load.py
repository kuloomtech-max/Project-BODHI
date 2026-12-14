"""Load and validate a serialized Bodhi tokenizer."""

import json
from pathlib import Path

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.errors import CheckpointError
from bodhi.tokenizer.tokenizer import Tokenizer
from bodhi.tokenizer.vocabulary.vocabulary import Vocabulary
from bodhi.tokenizer.vocabulary.merge_rules import MergeRules


def load_tokenizer(path: str | Path) -> Tokenizer:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("format") != "bodhi-tokenizer" or data.get("format_version") != 1:
            raise CheckpointError("unsupported tokenizer file format")
        config = TokenizerConfig.from_dict(data["config"])
        vocabulary = Vocabulary.from_dict(data["vocabulary"])
        rules = MergeRules.from_list(data["merge_rules"])
        if vocabulary.size != 272 + len(rules):
            raise CheckpointError("vocabulary size does not agree with merge history")
        # Rebuild a canonical vocabulary from merge history and compare token bytes.
        rebuilt = Vocabulary(config.special_tokens)
        for rule in rules:
            rebuilt.add_merge(rule.left_id, rule.right_id, rule.new_id)
        if rebuilt.id_to_bytes != vocabulary.id_to_bytes:
            raise CheckpointError("stored vocabulary bytes do not agree with merge history")
        return Tokenizer(vocabulary, rules, config)
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"could not load tokenizer from {path}: {exc}") from exc
