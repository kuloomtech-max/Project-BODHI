"""Reserved special-token IDs. These strings are not auto-recognized in text."""

DEFAULT_SPECIAL_TOKENS = (
    "<|pad|>",
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
    "<|sep|>",
    "<|cls|>",
    "<|mask|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|im_start|>",
    "<|im_sep|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
)

SPECIAL_TOKEN_START_ID = 0
SPECIAL_TOKEN_COUNT = 16
BYTE_TOKEN_OFFSET = 16
BYTE_TOKEN_COUNT = 256
FIRST_MERGE_TOKEN_ID = 272
