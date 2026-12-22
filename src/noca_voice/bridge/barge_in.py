"""Strict single-word voice barge-in classification and task interruption handler."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from noca_voice.bridge.noca_cli import NocaCLI, NocaCLIError
from noca_voice.types import TranscriptResult, VoiceEventType

BargeInAction = Literal["stop", "pause", "none"]

STOP_TOKENS: frozenset[str] = frozenset({"stop", "abort", "halt"})
PAUSE_TOKENS: frozenset[str] = frozenset({"pause", "hold"})

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def classify_barge_in(transcript: str) -> BargeInAction:
    """Classify an exact normalized barge-in command without matching prose sentences."""
    cleaned = _SPACE_RE.sub(" ", _PUNCT_RE.sub(" ", transcript.lower())).strip()
    if cleaned in STOP_TOKENS:
        return "stop"
    if cleaned in PAUSE_TOKENS:
        return "pause"
    return "none"


class BargeInHandler:
    """Immediately stop or pause an active NOCA task on strict barge-in commands."""

    def __init__(
        self,
        cli: NocaCLI,
        *,
        on_event: Callable[[VoiceEventType, dict[str, Any]], None] | None = None,
    ) -> None:
        self.cli = cli
        self._on_event = on_event

    def _emit(
        self,
        action: Literal["stop", "pause"],
        sandbox: str,
        task_id: str,
        text: str,
        error: str | None = None,
    ) -> None:
        if self._on_event is not None:
            data = {"sandbox": sandbox, "task_id": task_id, "action": action, "transcript": text}
            if error is not None:
                data["error"] = error
            self._on_event("barge_in", data)

    async def handle_transcript(self, sandbox: str, task_id: str, transcript: str) -> BargeInAction:
        """Inspect ``transcript`` and invoke ``task_stop`` / ``task_pause`` when matched."""
        action = classify_barge_in(transcript)
        if action == "none":
            return action
        try:
            if action == "stop":
                await self.cli.task_stop(sandbox, task_id)
            else:
                await self.cli.task_pause(sandbox, task_id)
        except NocaCLIError as exc:
            # NOCA 0.0.1 can queue the stop yet fail its own 30 s status check; report the error
            # and keep listening so the operator can repeat the command (stop is idempotent).
            self._emit(action, sandbox, task_id, transcript, error=str(exc))
            return "none"
        self._emit(action, sandbox, task_id, transcript)
        return action


class BargeInLoop:
    """Continuously listen for strict single-word voice barge-in commands."""

    def __init__(
        self,
        handler: BargeInHandler,
        listen_fn: Callable[[], Awaitable[TranscriptResult]],
        *,
        mic_lock: asyncio.Lock | None = None,
        idle_backoff_s: float = 0.05,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if idle_backoff_s < 0:
            raise ValueError("idle_backoff_s must be >= 0")
        self.handler = handler
        self.listen_fn = listen_fn
        self.mic_lock = mic_lock
        self.idle_backoff_s = idle_backoff_s
        self._sleep_fn = sleep_fn

    async def run(
        self,
        sandbox: str,
        task_id: str,
        *,
        stop_event: asyncio.Event | None = None,
        max_iterations: int | None = None,
    ) -> list[BargeInAction]:
        """Listen until stopped, ``max_iterations`` reached, or a ``stop`` command fires."""
        actions: list[BargeInAction] = []
        iterations = 0

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if max_iterations is not None and iterations >= max_iterations:
                    break

                if self.mic_lock is not None:
                    async with self.mic_lock:
                        if stop_event is not None and stop_event.is_set():
                            break
                        result = await self.listen_fn()
                else:
                    result = await self.listen_fn()
                iterations += 1

                action: BargeInAction = "none"
                if not result.timed_out and result.text.strip():
                    action = await self.handler.handle_transcript(
                        sandbox,
                        task_id,
                        result.text,
                    )
                    if action == "stop":
                        actions.append(action)
                        return actions
                    if action == "pause":
                        actions.append(action)

                if stop_event is not None and stop_event.is_set():
                    break
                if max_iterations is not None and iterations >= max_iterations:
                    break
                if action == "none":
                    await self._sleep_fn(self.idle_backoff_s)
        except asyncio.CancelledError:
            raise

        return actions


__all__ = [
    "BargeInAction",
    "BargeInHandler",
    "BargeInLoop",
    "PAUSE_TOKENS",
    "STOP_TOKENS",
    "classify_barge_in",
]
