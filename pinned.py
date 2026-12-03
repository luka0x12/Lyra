"""Rotating pinned host buffers for non_blocking host-to-device copies."""
import torch


class PinnedSlots:
    """Pinned host buffers for non_blocking H2D copies, used in turn.

    A non_blocking copy from pinned memory runs when the GPU reaches it in the
    stream, which can be well after copy_() returns: the CPU is usually ahead.
    Writing the same host buffer again before then hands the GPU the newer
    data instead (with one buffer, most micro-batches of an accumulation step
    were replaced by a later one). Each slot records an event after its copies,
    and a slot is written again only once that event has completed. Two slots
    let the CPU prepare the next batch while the current one is copied."""
    def __init__(self, n_bufs, shape, slots=2):
        self.slots = [[torch.empty(shape, dtype=torch.long).pin_memory() for _ in range(n_bufs)]
                      for _ in range(slots)]
        self.events = [None] * slots
        self.i = 0

    def acquire(self):
        """Host buffers that are safe to write now."""
        ev = self.events[self.i]
        if ev is not None:
            ev.synchronize()
        return self.slots[self.i]

    def copied(self):
        """Call after the non_blocking copies from the acquired buffers are enqueued."""
        if torch.cuda.is_available():
            self.events[self.i] = torch.cuda.Event()
            self.events[self.i].record()
        self.i = (self.i + 1) % len(self.slots)
