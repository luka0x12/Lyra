import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chat


class FakeTokenizer:
    user_token_id = 3
    assistant_token_id = 4
    eos_token_id = 2

    def encode(self, text):
        return list(text.encode())


class RetryTests(unittest.TestCase):
    def test_retry_replaces_last_turn_and_reuses_prompt(self):
        prompts = []

        def respond(model, tok, prompt_ids, block, device, settings, emit):
            prompts.append(list(prompt_ids))
            return f"reply {len(prompts)}", 1, 1.0, False

        with tempfile.TemporaryDirectory() as tmp:
            transcript = Path(tmp) / "history.json"
            commands = ["first", "second", "/retry", "/retry", f"/save {transcript}", "/exit"]
            settings = dict(chat.DEFAULTS, color=False, stream=False)
            with (
                patch("sys.argv", ["chat.py"]),
                patch("builtins.input", side_effect=commands),
                patch.object(chat, "load_config", return_value=(settings, False)),
                patch.object(chat, "pick_device", return_value="cpu"),
                patch.object(chat, "load_release", return_value=(None, FakeTokenizer(), SimpleNamespace(block_size=512))),
                patch.object(chat, "header", return_value=""),
                patch.object(chat, "readline", None),
                patch.object(chat, "respond", side_effect=respond),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                chat.main()
            history = json.loads(transcript.read_text())

        self.assertEqual(len(prompts), 4)
        self.assertEqual(prompts[1:], [prompts[1]] * 3)
        self.assertEqual(history, [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply 1"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "reply 4"},
        ])


if __name__ == "__main__":
    unittest.main()
