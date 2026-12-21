"""Two-line Python SDK for local voice transcription and fail-closed confirmations."""

from __future__ import annotations

import sys
from collections.abc import Iterable

from noca_voice.config import Settings, load_settings
from noca_voice.core.audio import AudioCapture
from noca_voice.core.engine import EngineManager, build_engine_manager
from noca_voice.core.vad import EndpointingVAD, VADConfig
from noca_voice.types import ConfirmResult, TranscriptResult, classify_confirmation


def listen_result(
    timeout_seconds: int = 15,
    normalize: bool = True,
    *,
    silence_ms: int = 800,
    settings: Settings | None = None,
    engine_manager: EngineManager | None = None,
    audio_frames: Iterable[bytes] | None = None,
) -> TranscriptResult:
    """Capture one utterance and return its ``TranscriptResult``."""
    resolved_settings = settings if settings is not None else load_settings()
    manager = (
        engine_manager if engine_manager is not None else build_engine_manager(resolved_settings)
    )
    timeout_ms = max(0, int(timeout_seconds * 1000))
    vad = EndpointingVAD(VADConfig(silence_ms=silence_ms, timeout_ms=timeout_ms))

    if audio_frames is not None:
        vad_result = vad.capture_utterance(audio_frames)
    else:
        capture = AudioCapture()
        with capture:
            vad_result = vad.capture_utterance(
                capture.iter_frames(timeout_s=float(timeout_seconds))
            )

    if vad_result.timed_out:
        return TranscriptResult(
            text="",
            duration_ms=vad_result.duration_ms,
            inference_ms=0,
            timed_out=True,
        )

    if not vad_result.speech_detected or not vad_result.pcm_16k_mono:
        return TranscriptResult(
            text="",
            duration_ms=vad_result.duration_ms,
            inference_ms=0,
            timed_out=False,
        )

    return manager.transcribe_pcm(vad_result.pcm_16k_mono, normalize=normalize)


def listen(
    timeout_seconds: int = 15,
    normalize: bool = True,
    *,
    silence_ms: int = 800,
    settings: Settings | None = None,
    engine_manager: EngineManager | None = None,
    audio_frames: Iterable[bytes] | None = None,
) -> str:
    """Capture one utterance and return the transcribed text."""
    return listen_result(
        timeout_seconds=timeout_seconds,
        normalize=normalize,
        silence_ms=silence_ms,
        settings=settings,
        engine_manager=engine_manager,
        audio_frames=audio_frames,
    ).text


def confirm(
    prompt: str,
    timeout_seconds: int = 15,
    *,
    silence_ms: int = 800,
    settings: Settings | None = None,
    engine_manager: EngineManager | None = None,
    audio_frames: Iterable[bytes] | None = None,
) -> ConfirmResult:
    """Prompt the user on stderr and classify their spoken response fail-closed."""
    print(prompt, file=sys.stderr, flush=True)
    result = listen_result(
        timeout_seconds=timeout_seconds,
        normalize=False,
        silence_ms=silence_ms,
        settings=settings,
        engine_manager=engine_manager,
        audio_frames=audio_frames,
    )
    return classify_confirmation(result.text, timed_out=result.timed_out)


__all__ = ["confirm", "listen", "listen_result"]
