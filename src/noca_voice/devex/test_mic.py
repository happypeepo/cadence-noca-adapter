"""Live microphone diagnostic with Rich VU meter, latency, and RSS telemetry."""

from __future__ import annotations

import resource
import sys
import time
from collections.abc import Callable, Iterable

from pydantic import BaseModel
from rich.console import Console
from rich.live import Live
from rich.text import Text

from noca_voice.config import Settings, load_settings
from noca_voice.types import TranscriptResult

_SAMPLE_RATE = 16000
_SAMPLE_WIDTH_BYTES = 2
_BYTES_PER_MS = (_SAMPLE_RATE * _SAMPLE_WIDTH_BYTES) // 1000


class MicTestReport(BaseModel):
    """Summary returned after running the live microphone diagnostic."""

    transcript: str
    duration_ms: int
    inference_ms: int
    rss_mb: float
    peak_rms: float
    timed_out: bool = False


def get_process_rss_mb() -> float:
    """Return current process max RSS in megabytes across macOS and Linux."""
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(raw_rss) / (1024.0 * 1024.0)
    return float(raw_rss) / 1024.0


def render_vu_bar(rms: float, width: int = 30) -> str:
    """Render a clamped ``[0.0, 1.0]`` RMS value as a fixed-width VU meter bar."""
    if width <= 0:
        return "[]"
    clamped = max(0.0, min(1.0, rms))
    filled = round(clamped * width)
    return f"[{'█' * filled}{'░' * (width - filled)}]"


def _default_compute_rms(pcm_16k_mono: bytes) -> float:
    from noca_voice.core.audio import compute_rms

    return compute_rms(pcm_16k_mono)


def _default_transcribe(settings: Settings, pcm_16k_mono: bytes) -> TranscriptResult:
    from noca_voice.core.engine import build_engine_manager

    manager = build_engine_manager(settings)
    try:
        return manager.transcribe_pcm(pcm_16k_mono, normalize=settings.normalize_dev_terms)
    finally:
        manager.unload()


def _iter_live_frames(duration_seconds: float) -> Iterable[bytes]:
    from noca_voice.core.audio import AudioCapture

    capture = AudioCapture()
    capture.start()
    try:
        deadline = time.monotonic() + max(0.0, duration_seconds)
        for frame in capture.iter_frames(timeout_s=max(0.1, duration_seconds)):
            if frame:
                yield frame
            if time.monotonic() >= deadline:
                break
    finally:
        capture.stop()


def run_test_mic(
    settings: Settings | None = None,
    *,
    duration_seconds: float = 3.0,
    console: Console | None = None,
    frames_iter: Iterable[bytes] | None = None,
    rms_fn: Callable[[bytes], float] | None = None,
    transcribe_fn: Callable[[bytes], TranscriptResult] | None = None,
) -> MicTestReport:
    """Capture audio with a live VU bar, transcribe it, and print latency and RSS stats."""
    cfg = settings if settings is not None else load_settings()
    out_console = console if console is not None else Console()
    compute_rms_fn = rms_fn if rms_fn is not None else _default_compute_rms

    pcm_buffer = bytearray()
    peak_rms = 0.0
    source = frames_iter if frames_iter is not None else _iter_live_frames(duration_seconds)

    with Live(
        Text(f"Mic {render_vu_bar(0.0)}  rms=0.000  peak=0.000"),
        console=out_console,
        refresh_per_second=12,
        transient=False,
    ) as live:
        for frame in source:
            if not frame:
                continue
            pcm_buffer.extend(frame)
            rms = compute_rms_fn(frame)
            if rms > peak_rms:
                peak_rms = rms
            live.update(Text(f"Mic {render_vu_bar(rms)}  rms={rms:.3f}  peak={peak_rms:.3f}"))

    pcm_bytes = bytes(pcm_buffer)
    duration_ms = len(pcm_bytes) // _BYTES_PER_MS

    if transcribe_fn is not None:
        result = transcribe_fn(pcm_bytes)
    else:
        result = _default_transcribe(cfg, pcm_bytes)

    rss_mb = get_process_rss_mb()

    out_console.print(f"Transcript: {result.text}")
    status_suffix = " (timed out)" if result.timed_out else ""
    out_console.print(
        f"Duration: {duration_ms} ms | Inference: {result.inference_ms} ms | "
        f"Peak RMS: {peak_rms:.3f} | RSS: {rss_mb:.2f} MB{status_suffix}"
    )

    return MicTestReport(
        transcript=result.text,
        duration_ms=duration_ms,
        inference_ms=result.inference_ms,
        rss_mb=rss_mb,
        peak_rms=peak_rms,
        timed_out=result.timed_out,
    )


__all__ = [
    "MicTestReport",
    "get_process_rss_mb",
    "render_vu_bar",
    "run_test_mic",
]
