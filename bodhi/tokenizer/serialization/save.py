"""Atomic tokenizer model serialization."""

import json
import os
from pathlib import Path

from bodhi.tokenizer.tokenizer import Tokenizer


def _atomic_json_write(path: str | Path, payload: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def save_tokenizer(tokenizer: Tokenizer, path: str | Path) -> None:
    _atomic_json_write(path, tokenizer.to_dict())
