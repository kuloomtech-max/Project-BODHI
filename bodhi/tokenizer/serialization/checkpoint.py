"""Checksummed, atomic training checkpoints."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.errors import CheckpointError
from bodhi.tokenizer.vocabulary.merge_rules import MergeRule


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def save_training_checkpoint(
    path: str | Path, config: TokenizerConfig, sequences: list[list[int]],
    rules: list[MergeRule], fingerprint: str, trainer: str,
) -> None:
    payload = {
        "format": "bodhi-bpe-checkpoint",
        "format_version": 1,
        "config": config.to_dict(),
        "sequences": sequences,
        "merge_rules": [
            {"left_id": r.left_id, "right_id": r.right_id, "new_id": r.new_id,
             "frequency": r.frequency, "rank": r.rank}
            for r in rules
        ],
        "corpus_fingerprint": fingerprint,
        "trainer": trainer,
    }
    payload["sha256"] = hashlib.sha256(_canonical(payload)).hexdigest()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def load_training_checkpoint(path: str | Path) -> dict[str, Any]:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        checksum = payload.pop("sha256")
        actual = hashlib.sha256(_canonical(payload)).hexdigest()
        if checksum != actual:
            raise CheckpointError("checkpoint checksum mismatch")
        if payload.get("format") != "bodhi-bpe-checkpoint" or payload.get("format_version") != 1:
            raise CheckpointError("unsupported checkpoint format")
        config = TokenizerConfig.from_dict(payload["config"])
        sequences = payload["sequences"]
        if not isinstance(sequences, list) or any(
            not isinstance(seq, list) or any(type(token) is not int or token < 16 for token in seq)
            for seq in sequences
        ):
            raise CheckpointError("checkpoint token sequences are malformed")
        rules = [MergeRule(**entry) for entry in payload["merge_rules"]]
        for rank, rule in enumerate(rules):
            if rule.rank != rank or rule.new_id != 272 + rank:
                raise CheckpointError("checkpoint merge history is not sequential")
        if len(rules) > config.max_merges:
            raise CheckpointError("checkpoint contains more merges than configured vocabulary size")
        return {
            "config": config.to_dict(),
            "sequences": sequences,
            "merge_rules": rules,
            "corpus_fingerprint": payload.get("corpus_fingerprint", ""),
            "trainer": payload.get("trainer", "reference"),
        }
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"could not load training checkpoint: {exc}") from exc
