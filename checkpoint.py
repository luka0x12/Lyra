"""Record a Ctrl+C request; checkpoint at an optimizer-step boundary."""

from pathlib import Path
from tempfile import NamedTemporaryFile


class TrainingInterrupt:
    def __init__(self):
        self.requested = False

    def request(self, signum, frame):
        # Avoid serializing CUDA tensors or a partially updated optimizer
        # from the signal handler itself.
        self.requested = True

    def stop_if_requested(self, save, last_path, step):
        if not self.requested:
            return

        last_path = Path(last_path)
        try:
            with NamedTemporaryFile(dir=last_path.parent, suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
            try:
                save(str(temporary))
                temporary.replace(last_path)
            finally:
                temporary.unlink(missing_ok=True)
        except Exception as exc:
            print(f"\n[train] interrupted at step {step}; could not save {last_path.name}: {exc}")
        else:
            print(f"\n[train] interrupted at step {step}; saved {last_path.name}")
        raise SystemExit(130)
