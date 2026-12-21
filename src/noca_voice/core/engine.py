"""ASR engine implementations and thread-safe lazy-load / idle-unload manager."""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from noca_voice.config import Settings, resolve_model_spec
from noca_voice.core.audio import pcm_duration_ms, read_pcm_from_file
from noca_voice.core.cadence_runtime import load_cadence_runtime
from noca_voice.core.normalizer import normalize_dev_transcript
from noca_voice.types import ASREngine, ModelSpec, TranscriptResult

logger = logging.getLogger(__name__)


def default_model_dir(settings: Settings) -> Path:
    """Return the resolved model bundle directory under ``settings.model_cache_dir``."""
    spec = resolve_model_spec(settings.model_variant)
    return settings.model_cache_dir.expanduser() / spec.variant


class MockASREngine:
    """Deterministic in-memory ``ASREngine`` for tests and dry runs."""

    def __init__(
        self,
        responses: Sequence[str] | None = None,
        latency_ms: int = 0,
    ) -> None:
        if latency_ms < 0:
            raise ValueError("latency_ms must be non-negative")
        self._responses: tuple[str, ...] = (
            tuple(responses) if responses is not None else ("mock transcript",)
        )
        self.latency_ms = latency_ms
        self._loaded = False
        self.load_count = 0
        self.unload_count = 0
        self.transcribe_count = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self.load_count += 1

    def unload(self) -> None:
        if not self._loaded:
            return
        self._loaded = False
        self.unload_count += 1

    def transcribe_pcm(self, pcm_16k_mono: bytes) -> TranscriptResult:
        if not self._loaded:
            self.load()
        t0 = time.perf_counter()
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)
        if not self._responses:
            text = ""
        else:
            text = self._responses[self.transcribe_count % len(self._responses)]
        self.transcribe_count += 1
        inference_ms = int((time.perf_counter() - t0) * 1000)
        return TranscriptResult(
            text=text,
            duration_ms=pcm_duration_ms(len(pcm_16k_mono)),
            inference_ms=inference_ms,
            timed_out=False,
        )

    def transcribe_file(self, path: Path) -> TranscriptResult:
        pcm = read_pcm_from_file(Path(path))
        return self.transcribe_pcm(pcm)


class CadenceLocalEngine:
    """Local 3-bit Cadence ASR engine supporting MLX and GGUF runtimes with injectable hooks."""

    def __init__(
        self,
        model_variant: Literal["auto", "nano-q3-mlx", "nano-q3-gguf"] = "auto",
        model_cache_dir: Path | None = None,
        *,
        language: str = "en",
        mlx_host_bin: Path | None = None,
        gguf_host_bin: Path | None = None,
        weight_loader: Callable[[Path, ModelSpec], Any] | None = None,
        infer_fn: Callable[[Any, bytes], str] | None = None,
    ) -> None:
        self.spec: ModelSpec = resolve_model_spec(model_variant)
        self.model_cache_dir: Path = (
            model_cache_dir if model_cache_dir is not None else Path("~/.cache/noca-voice")
        ).expanduser()
        self.model_dir: Path = self.model_cache_dir / self.spec.variant
        self.language = language
        self.mlx_host_bin = mlx_host_bin
        self.gguf_host_bin = gguf_host_bin
        self._weight_loader = weight_loader
        self._infer_fn = infer_fn
        self._handle: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._handle is not None

    def _load_weights(self, model_dir: Path, spec: ModelSpec) -> Any:
        return load_cadence_runtime(
            model_dir,
            spec,
            language=self.language,
            mlx_host_bin=self.mlx_host_bin,
            gguf_host_bin=self.gguf_host_bin,
        )

    def _infer_pcm(self, handle: Any, pcm_16k_mono: bytes) -> str:
        return str(handle.transcribe(pcm_16k_mono, language=self.language))

    def load(self) -> None:
        if self._handle is not None:
            return
        if self._weight_loader is not None:
            self._handle = self._weight_loader(self.model_dir, self.spec)
        else:
            self._handle = self._load_weights(self.model_dir, self.spec)

    def unload(self) -> None:
        if self._handle is None:
            return
        handle = self._handle
        try:
            close_fn = getattr(handle, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception:
            logger.exception("Error closing Cadence runtime handle during unload")
        finally:
            self._handle = None
            gc.collect()

    def transcribe_pcm(self, pcm_16k_mono: bytes) -> TranscriptResult:
        if self._handle is None:
            self.load()
        t0 = time.perf_counter()
        if self._infer_fn is not None:
            text = self._infer_fn(self._handle, pcm_16k_mono)
        else:
            text = self._infer_pcm(self._handle, pcm_16k_mono)
        inference_ms = int((time.perf_counter() - t0) * 1000)
        return TranscriptResult(
            text=text,
            duration_ms=pcm_duration_ms(len(pcm_16k_mono)),
            inference_ms=inference_ms,
            timed_out=False,
        )

    def transcribe_file(self, path: Path) -> TranscriptResult:
        pcm = read_pcm_from_file(Path(path))
        return self.transcribe_pcm(pcm)


class EngineManager:
    """Thread-safe lazy loader with automatic idle weight unloading."""

    def __init__(
        self,
        engine: ASREngine,
        *,
        idle_unload_seconds: float = 300,
        normalize_dev_terms: bool = True,
        on_unload: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if idle_unload_seconds < 0:
            raise ValueError("idle_unload_seconds must be non-negative")
        self._engine = engine
        self._idle_unload_seconds = float(idle_unload_seconds)
        self._normalize_dev_terms = normalize_dev_terms
        self._on_unload = on_unload
        self._clock = clock
        self._lock = threading.RLock()
        self._last_used_at: float | None = None
        self._active_calls = 0
        self._timer_stop = threading.Event()
        self._timer_thread: threading.Thread | None = None

    @property
    def engine(self) -> ASREngine:
        return self._engine

    @property
    def normalize_dev_terms(self) -> bool:
        return self._normalize_dev_terms

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._engine.is_loaded

    @property
    def idle_seconds(self) -> float:
        with self._lock:
            if not self._engine.is_loaded or self._last_used_at is None:
                return 0.0
            return max(0.0, self._clock() - self._last_used_at)

    def _unload_locked(self) -> Callable[[], None] | None:
        if not self._engine.is_loaded:
            self._last_used_at = None
            return None
        self._engine.unload()
        self._last_used_at = None
        gc.collect()
        return self._on_unload

    def _ensure_timer_locked(self) -> None:
        if self._idle_unload_seconds <= 0:
            return
        if self._timer_thread is not None and self._timer_thread.is_alive():
            return
        self._timer_stop.clear()
        thread = threading.Thread(
            target=self._timer_loop,
            name="noca-voice-idle-unload",
            daemon=True,
        )
        self._timer_thread = thread
        thread.start()

    def _timer_loop(self) -> None:
        current = threading.current_thread()
        while not self._timer_stop.is_set():
            callback_to_call: Callable[[], None] | None = None
            should_exit = False
            wait_seconds = 0.05
            with self._lock:
                if not self._engine.is_loaded or self._last_used_at is None:
                    if self._timer_thread is current:
                        self._timer_thread = None
                    return
                if self._active_calls > 0:
                    wait_seconds = max(0.005, min(0.05, self._idle_unload_seconds / 4))
                else:
                    elapsed = self._clock() - self._last_used_at
                    remaining = self._idle_unload_seconds - elapsed
                    if remaining <= 0:
                        callback_to_call = self._unload_locked()
                        if self._timer_thread is current:
                            self._timer_thread = None
                        should_exit = True
                    else:
                        wait_seconds = max(0.005, min(remaining, 0.25))

            if callback_to_call is not None:
                try:
                    callback_to_call()
                except Exception:
                    logger.exception("Error in EngineManager on_unload callback")
            if should_exit:
                return
            self._timer_stop.wait(timeout=wait_seconds)

    def transcribe_pcm(self, pcm_16k_mono: bytes, *, normalize: bool = False) -> TranscriptResult:
        return self._execute(lambda: self._engine.transcribe_pcm(pcm_16k_mono), normalize=normalize)

    def transcribe_file(self, path: Path, *, normalize: bool = False) -> TranscriptResult:
        return self._execute(lambda: self._engine.transcribe_file(Path(path)), normalize=normalize)

    def _execute(
        self,
        fn: Callable[[], TranscriptResult],
        *,
        normalize: bool,
    ) -> TranscriptResult:
        callback_to_call: Callable[[], None] | None = None
        result: TranscriptResult | None = None
        try:
            with self._lock:
                self._active_calls += 1
                try:
                    if not self._engine.is_loaded:
                        self._engine.load()
                    self._last_used_at = self._clock()
                    raw_result = fn()
                    text = normalize_dev_transcript(
                        raw_result.text,
                        enabled=self._normalize_dev_terms and normalize,
                    )
                    result = raw_result.model_copy(update={"text": text})
                finally:
                    self._active_calls -= 1
                    if self._engine.is_loaded:
                        self._last_used_at = self._clock()
                    if self._idle_unload_seconds == 0:
                        if self._active_calls == 0:
                            callback_to_call = self._unload_locked()
                    elif self._active_calls == 0 and self._engine.is_loaded:
                        self._ensure_timer_locked()
        finally:
            if callback_to_call is not None:
                callback_to_call()
        assert result is not None
        return result

    def unload(self) -> None:
        callback_to_call: Callable[[], None] | None = None
        with self._lock:
            callback_to_call = self._unload_locked()
        if callback_to_call is not None:
            callback_to_call()


def build_engine_manager(
    settings: Settings,
    on_unload: Callable[[], None] | None = None,
) -> EngineManager:
    """Construct an ``EngineManager`` from zero-config ``Settings``."""
    engine: ASREngine
    if settings.backend == "mock":
        engine = MockASREngine()
    else:
        engine = CadenceLocalEngine(
            model_variant=settings.model_variant,
            model_cache_dir=settings.model_cache_dir,
            language=settings.language,
            mlx_host_bin=settings.cadence_mlx_host_bin,
            gguf_host_bin=settings.cadence_gguf_host_bin,
        )
    return EngineManager(
        engine,
        idle_unload_seconds=settings.idle_unload_seconds,
        normalize_dev_terms=settings.normalize_dev_terms,
        on_unload=on_unload,
    )


__all__ = [
    "CadenceLocalEngine",
    "EngineManager",
    "MockASREngine",
    "build_engine_manager",
    "default_model_dir",
]
