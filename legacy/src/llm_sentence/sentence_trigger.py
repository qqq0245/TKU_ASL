"""
SentenceTrigger
===============
Decides when the accumulated gloss buffer should be flushed and sent to
the LLM rewriter.

Three trigger modes (all active simultaneously – first to fire wins):

1. **Pause trigger**   – fires when no new gloss has arrived for
                         `pause_sec` seconds AND there are enough glosses.
2. **Max-word trigger** – fires as soon as the buffer reaches
                         `max_words` glosses.
3. **Manual trigger**  – caller invokes `force_trigger()` at any time
                         (e.g. button press).

Usage
-----
    trigger = SentenceTrigger(buffer, on_trigger=send_to_llm)
    # call tick() in the main loop (e.g. every 0.1 s)
    trigger.tick()
    # or force it via UI button:
    trigger.force_trigger()
"""

from __future__ import annotations

import time
from typing import Callable

from .gloss_buffer_manager import GlossBufferManager


class SentenceTrigger:
    """
    Parameters
    ----------
    buffer : GlossBufferManager
        Shared buffer this trigger monitors and pops from.
    on_trigger : Callable[[list[str], str], None]
        Called with (gloss_list, trigger_reason) when a sentence should
        be generated.  The buffer is already popped before this fires.
    pause_sec : float
        Seconds of inactivity before a pause-trigger fires.
    min_words : int
        Minimum glosses required for pause-trigger (manual trigger ignores
        this).
    max_words : int
        Buffer length at which an implicit max-word trigger fires.
    """

    def __init__(
        self,
        buffer: GlossBufferManager,
        on_trigger: Callable[[list[str], str], None],
        pause_sec: float = 3.0,
        min_words: int = 2,
        max_words: int = 8,
    ) -> None:
        self._buffer = buffer
        self._on_trigger = on_trigger
        self.pause_sec = pause_sec
        self.min_words = min_words
        self.max_words = max_words

        self._last_activity_ts: float = time.monotonic()

        # Hook into buffer so we track activity time
        original_on_accepted = buffer.on_accepted

        def _track_activity(gloss: str, buf: list[str]) -> None:
            self._last_activity_ts = time.monotonic()
            if original_on_accepted is not None:
                original_on_accepted(gloss, buf)

        buffer.on_accepted = _track_activity

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def tick(self) -> bool:
        """
        Should be called periodically (e.g. every 100 ms from the main loop).
        Returns True if a trigger fired.
        """
        n = self._buffer.buffer_length()
        if n == 0:
            return False

        # Max-word trigger
        if n >= self.max_words:
            return self._fire("max_words")

        # Pause trigger
        elapsed = time.monotonic() - self._last_activity_ts
        if n >= self.min_words and elapsed >= self.pause_sec:
            return self._fire("pause")

        return False

    def force_trigger(self) -> bool:
        """
        Manual trigger (e.g. UI button press).
        Fires even if min_words is not met (but only if buffer is non-empty).
        """
        if self._buffer.buffer_length() == 0:
            return False
        return self._fire("manual")

    def notify_activity(self) -> None:
        """Call this whenever the recogniser produces any output, even
        if the gloss was rejected by the buffer – so the pause timer
        correctly reflects 'hand still active'."""
        self._last_activity_ts = time.monotonic()

    # ------------------------------------------------------------------ #
    # Private                                                              #
    # ------------------------------------------------------------------ #

    def _fire(self, reason: str) -> bool:
        glosses = self._buffer.pop_buffer()
        if not glosses:
            return False
        self._last_activity_ts = time.monotonic()
        self._on_trigger(glosses, reason)
        return True
