"""Public BPE training facade, including checkpoint resume."""

from pathlib import Path
from collections.abc import Iterable

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.preprocessing.corpus import prepare_corpus
from bodhi.tokenizer.training.reference_bpe import ReferenceBPETrainer
from bodhi.tokenizer.training.incremental_bpe import IncrementalBPETrainer
from bodhi.tokenizer.serialization.checkpoint import load_training_checkpoint


class BPETrainer:
    def __init__(self, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig()

    def train(
        self, corpus: Iterable[str | bytes], *,
        implementation: str = "reference", checkpoint_path: str | Path | None = None,
    ):
        documents, fingerprint = prepare_corpus(corpus, self.config)
        if implementation == "reference":
            trainer = ReferenceBPETrainer(self.config)
        elif implementation == "incremental":
            trainer = IncrementalBPETrainer(self.config)
        else:
            raise ValueError("implementation must be 'reference' or 'incremental'")
        return trainer.train(documents, fingerprint=fingerprint, checkpoint_path=checkpoint_path)

    @classmethod
    def resume(cls, checkpoint_path: str | Path, *, implementation: str | None = None):
        state = load_training_checkpoint(checkpoint_path)
        config = TokenizerConfig.from_dict(state["config"])
        chosen = implementation or state["trainer"]
        if chosen == "reference":
            trainer = ReferenceBPETrainer(config)
        elif chosen == "incremental":
            trainer = IncrementalBPETrainer(config)
        else:
            raise ValueError("implementation must be 'reference' or 'incremental'")
        return trainer.train(
            initial_sequences=state["sequences"],
            initial_rules=state["merge_rules"],
            fingerprint=state.get("corpus_fingerprint", ""),
            checkpoint_path=checkpoint_path,
        )
