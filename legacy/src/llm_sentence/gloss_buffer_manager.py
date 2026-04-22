"""
GlossBufferManager
==================
Manages accepted glosses from the live recognition pipeline.

Rules:
- Only accepts glosses that pass the stability threshold (caller decides).
- Same-word cooldown prevents a single sustained gesture from
  flooding the buffer.
- Deduplication: identical consecutive glosses are merged into one.
- Buffer can be reset manually or via the SentenceTrigger.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class GlossBufferManager:
    """
    Parameters
    ----------
    cooldown_sec : float
        Minimum seconds before the same gloss can be accepted again.
    max_buffer_size : int
        If the buffer reaches this length it is treated as auto-trigger-ready
        (the UI/SentenceTrigger decides what to do with it).
    on_accepted : Callable[[str, list[str]], None] | None
        Optional callback fired whenever a gloss is accepted.
        Receives (gloss, current_buffer_copy).
    """

    cooldown_sec: float = 2.0
    max_buffer_size: int = 10
    on_accepted: Callable[[str, list[str]], None] | None = None

    # internal state
    _buffer: list[str] = field(default_factory=list, init=False, repr=False)
    _last_seen: dict[str, float] = field(default_factory=dict, init=False, repr=False)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def try_accept(self, gloss: str) -> bool:
        """
        Attempt to add `gloss` to the buffer.

        Returns True if accepted, False if rejected (cooldown or duplicate).
        """
        gloss = gloss.strip().upper()
        if not gloss:
            return False

        now = time.monotonic()
        last = self._last_seen.get(gloss, 0.0)

        if now - last < self.cooldown_sec:
            return False

        self._last_seen[gloss] = now
        self._buffer.append(gloss)

        if self.on_accepted is not None:
            self.on_accepted(gloss, list(self._buffer))

        return True

    def get_buffer(self) -> list[str]:
        """Return a copy of the current buffer."""
        return list(self._buffer)

    def buffer_length(self) -> int:
        return len(self._buffer)

    def is_full(self) -> bool:
        return len(self._buffer) >= self.max_buffer_size

    def reset(self) -> list[str]:
        """
        Clear buffer AND cooldown table.
        Returns the glosses that were cleared.
        """
        cleared = list(self._buffer)
        self._buffer.clear()
        self._last_seen.clear()
        return cleared

    def pop_buffer(self) -> list[str]:
        """
        Return current buffer then clear it (keeps cooldown entries so
        you cannot re-add the same word immediately after a sentence commit).
        """
        popped = list(self._buffer)
        self._buffer.clear()
        return popped
