"""Frozen shared types, protocols, and fail-closed confirmation grammar."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

ConfirmDecision = Literal["approve", "deny", "ambiguous", "timeout"]
VoiceEventType = Literal[
    "wake",
    "recording_started",
    "transcript",
    "approval_requested",
    "approval_resolved",
    "barge_in",
    "model_unloaded",
]

APPROVE_TOKENS: frozenset[str] = frozenset({"approve", "confirm", "yes"})
DENY_TOKENS: frozenset[str] = frozenset({"deny", "reject", "no", "cancel"})
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


class TranscriptResult(BaseModel):
    """Result returned by an ASR engine or listening session."""

    text: str
    duration_ms: int
    inference_ms: int
    timed_out: bool = False


class ConfirmResult(BaseModel):
    """Strict fail-closed outcome for spoken confirmation prompts."""

    decision: ConfirmDecision
    raw_transcript: str


class VoiceEvent(BaseModel):
    """Structured event published on the daemon SSE stream."""

    event: VoiceEventType
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)


class ModelSpec(BaseModel):
    """Metadata and integrity hashes for a local 3-bit Cadence ASR weight bundle."""

    variant: Literal["nano-q3-mlx", "nano-q3-gguf"]
    repo_id: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    license: str
    supporting_files: dict[str, str] = Field(default_factory=dict)
    cache_limit_mb: int | None = None

    def supporting_file_url(self, filename: str) -> str:
        """Return the Hugging Face download URL for a supporting file in ``repo_id``."""
        return f"https://huggingface.co/{self.repo_id}/resolve/main/{filename}"


@runtime_checkable
class ASREngine(Protocol):
    """Protocol implemented by local and mock ASR engines."""

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def transcribe_pcm(self, pcm_16k_mono: bytes) -> TranscriptResult: ...

    def transcribe_file(self, path: Path) -> TranscriptResult: ...


@runtime_checkable
class EngineManagerLike(Protocol):
    """Minimal manager interface consumed by the HTTP server and DevEx tools."""

    @property
    def is_loaded(self) -> bool: ...

    @property
    def idle_seconds(self) -> float: ...

    def transcribe_pcm(
        self, pcm_16k_mono: bytes, *, normalize: bool = False
    ) -> TranscriptResult: ...

    def transcribe_file(self, path: Path, *, normalize: bool = False) -> TranscriptResult: ...

    def unload(self) -> None: ...


def classify_confirmation(transcript: str, *, timed_out: bool = False) -> ConfirmResult:
    """Classify a spoken confirmation response using a strict fail-closed grammar.

    Only exact single-word matches (after lowercasing and punctuation stripping) for
    ``approve`` / ``confirm`` / ``yes`` map to ``approve``, and
    ``deny`` / ``reject`` / ``no`` / ``cancel`` map to ``deny``. Everything else
    maps to ``ambiguous`` so the system never auto-approves uncertain speech.
    """
    if timed_out:
        return ConfirmResult(decision="timeout", raw_transcript=transcript)

    cleaned = _SPACE_RE.sub(" ", _PUNCT_RE.sub(" ", transcript.lower())).strip()
    if cleaned in APPROVE_TOKENS:
        return ConfirmResult(decision="approve", raw_transcript=transcript)
    if cleaned in DENY_TOKENS:
        return ConfirmResult(decision="deny", raw_transcript=transcript)
    return ConfirmResult(decision="ambiguous", raw_transcript=transcript)


__all__ = [
    "APPROVE_TOKENS",
    "ASREngine",
    "ConfirmDecision",
    "ConfirmResult",
    "DENY_TOKENS",
    "EngineManagerLike",
    "ModelSpec",
    "TranscriptResult",
    "VoiceEvent",
    "VoiceEventType",
    "classify_confirmation",
]
