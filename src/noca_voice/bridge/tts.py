"""MCP-safe TTS prompt backend with mandatory post-speech cooldown."""

from __future__ import annotations

import asyncio
import shutil
import sys
from collections.abc import Awaitable, Callable
from typing import TextIO


class TTSBackend:
    """Speak concise approval prompts via optional macOS ``say`` or noop fallback.

    Prompt text is written to stderr so stdout stays safe for MCP stdio transport.
    When ``enabled`` is true, ``post_tts_cooldown_ms`` is always awaited after speaking
    (even on the noop fallback) so the microphone never picks up its own prompt.
    """

    def __init__(
        self,
        enabled: bool = True,
        post_tts_cooldown_ms: int = 3000,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        speaker_fn: Callable[[str], Awaitable[None]] | None = None,
        stderr_stream: TextIO | None = None,
    ) -> None:
        if post_tts_cooldown_ms < 0:
            raise ValueError("post_tts_cooldown_ms must be >= 0")
        self.enabled = enabled
        self.post_tts_cooldown_ms = post_tts_cooldown_ms
        self._sleep_fn = sleep_fn
        self._speaker_fn = speaker_fn
        self._stderr_stream = stderr_stream

    async def speak(self, text: str) -> None:
        """Emit ``text`` to stderr, optionally synthesize speech, and enforce cooldown."""
        stream = self._stderr_stream if self._stderr_stream is not None else sys.stderr
        stream.write(f"[tts] {text}\n")
        stream.flush()

        if not self.enabled:
            return

        try:
            if self._speaker_fn is not None:
                await self._speaker_fn(text)
            elif sys.platform == "darwin" and shutil.which("say") is not None:
                proc = await asyncio.create_subprocess_exec(
                    "say",
                    text,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await proc.wait()
        finally:
            if self.post_tts_cooldown_ms > 0:
                await self._sleep_fn(self.post_tts_cooldown_ms / 1000.0)


__all__ = ["TTSBackend"]
