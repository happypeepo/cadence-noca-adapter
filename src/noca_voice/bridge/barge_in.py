"""Strict single-word voice barge-in classification and task interruption handler."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal

from noca_voice.bridge.noca_cli import NocaCLI
from noca_voice.types import VoiceEventType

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
    ) -> None:
        if self._on_event is not None:
            self._on_event(
                "barge_in",
                {
                    "sandbox": sandbox,
                    "task_id": task_id,
                    "action": action,
                    "transcript": text,
                },
            )

    async def handle_transcript(self, sandbox: str, task_id: str, transcript: str) -> BargeInAction:
        """Inspect ``transcript`` and invoke ``task_stop`` / ``task_pause`` when matched."""
        action = classify_barge_in(transcript)
        if action == "stop":
            await self.cli.task_stop(sandbox, task_id)
            self._emit("stop", sandbox, task_id, transcript)
        elif action == "pause":
            await self.cli.task_pause(sandbox, task_id)
            self._emit("pause", sandbox, task_id, transcript)
        return action


__all__ = [
    "BargeInAction",
    "BargeInHandler",
    "PAUSE_TOKENS",
    "STOP_TOKENS",
    "classify_barge_in",
]
