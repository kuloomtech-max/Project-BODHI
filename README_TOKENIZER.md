# Bodhi tokenizer implementation

This package implements the Bodhi byte-level BPE tokenizer subsystem. It is not the complete Transformer/LLM.

## Layout

- `bodhi/tokenizer/`: configuration, UTF-8 byte codec, vocabulary, reference and incremental BPE training, runtime encoding/decoding, serialization and training checkpoints.
- `tests/tokenizer/`: unit, algorithm, runtime, integration and benchmark tests.

## Requirements

Python 3.10 or newer. Runtime and tests use only the Python standard library.

## Run tests

From the repository root:

```powershell
python -m unittest discover -s tests/tokenizer -p "test_*.py" -v
```

## Train a tokenizer

```python
from bodhi.tokenizer import BPETrainer, TokenizerConfig

config = TokenizerConfig(vocab_size=32000, min_frequency=2)
trainer = BPETrainer(config)
tokenizer = trainer.train(["first document", "second document"], implementation="incremental")
ids = tokenizer.encode("hello Bodhi")
text = tokenizer.decode(ids)
```

## Save/load

```python
from bodhi.tokenizer.serialization.save import save_tokenizer
from bodhi.tokenizer.serialization.load import load_tokenizer

save_tokenizer(tokenizer, "bodhi_tokenizer.json")
loaded = load_tokenizer("bodhi_tokenizer.json")
```

Special-token spellings in ordinary text are treated as normal text. To recognize them explicitly, call `tokenizer.encode(text, allow_special_tokens=True)`.
