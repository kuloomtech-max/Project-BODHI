import unittest
from bodhi.tokenizer.preprocessing.byte_codec import ByteCodec
from bodhi.tokenizer.errors import CodecInputError, InvalidTokenIdError, InvalidUTF8Error

class TestByteCodec(unittest.TestCase):
    def setUp(self): self.codec = ByteCodec()
    def test_empty(self): self.assertEqual(self.codec.encode(""), [])
    def test_ascii(self):
        text = "Bodhi byte codec"
        self.assertEqual(self.codec.decode(self.codec.encode(text)), text)
    def test_multilingual(self):
        text = "Hello Indonesia العربية हिन्दी 中文 日本語 한국어 😀"
        self.assertEqual(self.codec.decode(self.codec.encode(text)), text)
    def test_all_bytes(self):
        raw = bytes(range(256))
        ids = self.codec.encode_bytes(raw)
        self.assertEqual(ids, list(range(16, 272)))
        self.assertEqual(self.codec.token_ids_to_bytes(ids), raw)
    def test_reject_special_id(self):
        with self.assertRaises(InvalidTokenIdError): self.codec.token_ids_to_bytes([15])
    def test_reject_learned_id(self):
        with self.assertRaises(InvalidTokenIdError): self.codec.token_ids_to_bytes([272])
    def test_reject_bool(self):
        with self.assertRaises(InvalidTokenIdError): self.codec.token_ids_to_bytes([True])
    def test_invalid_utf8(self):
        with self.assertRaises(InvalidUTF8Error): self.codec.decode([271])
        self.assertEqual(self.codec.decode([271], errors="replace"), "\ufffd")
    def test_invalid_input(self):
        with self.assertRaises(CodecInputError): self.codec.encode(12)

if __name__ == "__main__": unittest.main()
