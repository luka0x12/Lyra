import contextlib
import io
import signal
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from checkpoint import TrainingInterrupt


class TrainingInterruptTests(unittest.TestCase):
    def test_no_signal_does_not_save(self):
        TrainingInterrupt().stop_if_requested(
            lambda _: self.fail("unexpected save"), "last.pt", 1
        )

    def test_sigint_defers_save_and_updates_resume_checkpoint(self):
        with TemporaryDirectory() as directory:
            last = Path(directory) / "last.pt"
            best = Path(directory) / "best.pt"
            last.write_bytes(b"old progress")
            best.write_bytes(b"best model")
            interrupt = TrainingInterrupt()
            previous = signal.signal(signal.SIGINT, interrupt.request)
            try:
                signal.raise_signal(signal.SIGINT)
                self.assertEqual(last.read_bytes(), b"old progress")
            finally:
                signal.signal(signal.SIGINT, previous)

            def save(path):
                self.assertNotEqual(Path(path), last)
                Path(path).write_bytes(b"step 840")

            output = io.StringIO()
            with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exit:
                interrupt.stop_if_requested(save, last, 840)
            self.assertEqual(exit.exception.code, 130)
            self.assertEqual(last.read_bytes(), b"step 840")
            self.assertEqual(best.read_bytes(), b"best model")
            self.assertEqual(len(list(Path(directory).iterdir())), 2)
            self.assertIn("saved last.pt", output.getvalue())

    def test_failed_save_keeps_previous_progress(self):
        with TemporaryDirectory() as directory:
            last = Path(directory) / "last.pt"
            last.write_bytes(b"old checkpoint")
            interrupt = TrainingInterrupt()
            interrupt.request(None, None)

            def save(path):
                Path(path).write_bytes(b"incomplete")
                raise OSError("disk full")

            output = io.StringIO()
            with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exit:
                interrupt.stop_if_requested(save, last, 3)
            self.assertEqual(exit.exception.code, 130)
            self.assertEqual(last.read_bytes(), b"old checkpoint")
            self.assertEqual(list(Path(directory).iterdir()), [last])
            self.assertIn("could not save last.pt", output.getvalue())
