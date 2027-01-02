import sys
import types
import unittest

# sft_data imports the training stack (datasets, tqdm, the SentencePiece
# tokenizer via data.py). Stub those so this test only exercises the pure
# turn-normalization logic and runs anywhere.
for name in ("datasets", "tqdm"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["datasets"].load_dataset = lambda *a, **k: None
sys.modules["tqdm"].tqdm = lambda rows, **k: rows
data_stub = types.ModuleType("data")
data_stub.Tokenizer = object
data_stub.SPECIAL_TOKENS = {
    "<unk>": 0, "<bos>": 1, "<eos>": 2,
    "<|user|>": 3, "<|assistant|>": 4,
}
sys.modules["data"] = data_stub

import sft_data


def messages_row():
    return {"messages": [
        {"role": "system", "content": "Answer in French."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Bonjour"},
    ]}


class SystemTurnTests(unittest.TestCase):
    def test_system_turn_survives_turns_from(self):
        turns = sft_data.turns_from(messages_row(), "messages")
        self.assertEqual(turns[0], ("system", "Answer in French."))

    def test_fold_puts_system_into_first_user_turn(self):
        turns = sft_data.turns_from(messages_row(), "messages")
        turns = sft_data.apply_system(turns, "fold", 220)
        turns = sft_data.collapse(turns)
        self.assertEqual(turns, [
            ("user", "Answer in French.\n\nHello"),
            ("assistant", "Bonjour"),
        ])

    def test_drop_still_removes_system_turn(self):
        turns = sft_data.turns_from(messages_row(), "messages")
        turns = sft_data.apply_system(turns, "drop", 220)
        self.assertEqual(turns, [
            ("user", "Hello"),
            ("assistant", "Bonjour"),
        ])


if __name__ == "__main__":
    unittest.main()
