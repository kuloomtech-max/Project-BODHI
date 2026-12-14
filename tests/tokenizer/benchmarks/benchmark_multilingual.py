"""Multilingual byte round-trip and token-count report."""

from bodhi.tokenizer.config import TokenizerConfig
from bodhi.tokenizer.training.trainer import BPETrainer


def main() -> None:
    samples = {
        "English": "The tokenizer preserves the original text.",
        "Indonesian": "Saya sedang membangun Bodhi dari awal.",
        "Arabic": "اللغة العربية اختبار للترميز",
        "Hindi": "यह एक बहुभाषी परीक्षण है।",
        "Chinese": "这是一个多语言测试。",
        "Japanese": "これは多言語テストです。",
        "Korean": "다국어 토크나이저 테스트입니다.",
        "Emoji": "Bodhi 🧠🚀🌏",
    }
    tokenizer = BPETrainer(TokenizerConfig(vocab_size=600, min_frequency=1)).train(list(samples.values()))
    for language, text in samples.items():
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text
        print(f"{language:12} chars={len(text):4} bytes={len(text.encode('utf-8')):4} tokens={len(ids):4}")

if __name__ == "__main__": main()
