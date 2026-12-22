"""16kHz 16-bit mono PCM audio capture, ring buffering, RMS energy, and file decoding."""

from __future__ import annotations

import queue
import threading
import time
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Self

import numpy as np

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
DEFAULT_BLOCK_MS = 30
BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH_BYTES


class AudioDecodeError(ValueError):
    """Raised when an audio file cannot be decoded to 16 kHz mono PCM."""


def pcm_duration_ms(num_bytes: int) -> int:
    """Return the duration in milliseconds for 16kHz 16-bit mono PCM bytes."""
    if num_bytes <= 0:
        return 0
    return (num_bytes * 1000) // BYTES_PER_SECOND


def compute_rms(pcm_16k_mono: bytes) -> float:
    """Compute normalized RMS amplitude in ``[0.0, 1.0]`` for int16 PCM bytes.

    Returns ``0.0`` when the buffer is empty or has an odd byte length.
    """
    if not pcm_16k_mono or len(pcm_16k_mono) % SAMPLE_WIDTH_BYTES != 0:
        return 0.0
    samples = np.frombuffer(pcm_16k_mono, dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(samples * samples)) / 32768.0)
    if rms < 0.0:
        return 0.0
    if rms > 1.0:
        return 1.0
    return rms


def _resample_int16_mono(samples: np.ndarray[Any, np.dtype[np.float64]], src_rate: int) -> bytes:
    """Linearly resample mono float64 samples in int16 range to ``SAMPLE_RATE``."""
    if samples.size == 0:
        return b""
    if src_rate != SAMPLE_RATE:
        target_len = max(1, round(samples.size * SAMPLE_RATE / src_rate))
        src_positions = np.linspace(0.0, float(samples.size - 1), num=samples.size)
        dst_positions = np.linspace(0.0, float(samples.size - 1), num=target_len)
        samples = np.interp(dst_positions, src_positions, samples)
    clipped = np.clip(np.rint(samples), -32768.0, 32767.0).astype(np.int16)
    return clipped.tobytes()


def read_pcm_from_file(path: Path) -> bytes:
    """Load a WAV file (decoded/resampled to 16kHz 16-bit mono PCM) or raw PCM bytes."""
    file_path = Path(path)
    raw = file_path.read_bytes()
    is_wav = file_path.suffix.lower() == ".wav" or (
        len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    )
    if not is_wav:
        return raw

    try:
        with wave.open(str(file_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioDecodeError(f"Malformed WAV file: {exc or type(exc).__name__}") from exc

    if not frames:
        return b""

    if sample_width == 1:
        samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float64) - 128.0) * 256.0
    elif sample_width == 2:
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float64)
    elif sample_width == 4:
        samples = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 65536.0
    else:
        raise AudioDecodeError(f"Unsupported WAV sample width: {sample_width} bytes")

    if n_channels > 1:
        usable = (samples.size // n_channels) * n_channels
        samples = samples[:usable].reshape(-1, n_channels).mean(axis=1)

    return _resample_int16_mono(samples, framerate)


class AudioRingBuffer:
    """Thread-safe ring buffer holding recent 16kHz 16-bit mono PCM bytes."""

    def __init__(self, max_duration_ms: int = 30_000) -> None:
        if max_duration_ms <= 0:
            raise ValueError("max_duration_ms must be positive")
        raw_max_bytes = (max_duration_ms * BYTES_PER_SECOND) // 1000
        self._max_bytes = max(
            SAMPLE_WIDTH_BYTES, raw_max_bytes - (raw_max_bytes % SAMPLE_WIDTH_BYTES)
        )
        self._buffer = bytearray()
        self._lock = threading.Lock()

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def duration_ms(self) -> int:
        with self._lock:
            return pcm_duration_ms(len(self._buffer))

    def write(self, chunk: bytes) -> None:
        """Append PCM bytes, evicting the oldest bytes if capacity is exceeded."""
        if not chunk:
            return
        with self._lock:
            if len(chunk) >= self._max_bytes:
                self._buffer = bytearray(chunk[-self._max_bytes :])
                return
            self._buffer.extend(chunk)
            overflow = len(self._buffer) - self._max_bytes
            if overflow > 0:
                del self._buffer[:overflow]

    def read_all(self) -> bytes:
        """Return a snapshot of all buffered PCM bytes, oldest first."""
        with self._lock:
            return bytes(self._buffer)

    def clear(self) -> None:
        """Discard all buffered audio."""
        with self._lock:
            self._buffer.clear()


class AudioCapture:
    """Capture 16kHz 16-bit mono PCM frames using a lazily imported ``sounddevice`` stream."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        block_ms: int = DEFAULT_BLOCK_MS,
        buffer_duration_ms: int = 30_000,
        rms_callback: Callable[[float], None] | None = None,
        stream_factory: Callable[..., Any] | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if channels <= 0:
            raise ValueError("channels must be positive")
        if block_ms <= 0:
            raise ValueError("block_ms must be positive")

        self.sample_rate = sample_rate
        self.channels = channels
        self.block_ms = block_ms
        self._rms_callback = rms_callback
        self._stream_factory = stream_factory
        self._buffer = AudioRingBuffer(max_duration_ms=buffer_duration_ms)
        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._stream: Any = None
        self._running = False
        self._lock = threading.Lock()

    @property
    def ring_buffer(self) -> AudioRingBuffer:
        return self._buffer

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _on_audio(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info, status
        chunk = bytes(indata)
        if not chunk:
            return
        self._buffer.write(chunk)
        self._queue.put(chunk)
        if self._rms_callback is not None:
            self._rms_callback(compute_rms(chunk))

    def start(self) -> None:
        """Open and start the PCM input stream."""
        with self._lock:
            if self._running:
                return
            self._queue = queue.Queue()
            factory = self._stream_factory
            if factory is None:
                import sounddevice as sd

                factory = sd.RawInputStream

            blocksize = max(1, (self.sample_rate * self.block_ms) // 1000)
            stream = factory(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=blocksize,
                callback=self._on_audio,
            )
            stream.start()
            self._stream = stream
            self._running = True

    def stop(self) -> None:
        """Stop and close the PCM input stream, waking any ``iter_frames`` consumer."""
        with self._lock:
            stream = self._stream
            self._stream = None
            was_running = self._running
            self._running = False
        if stream is not None:
            try:
                stream.stop()
            finally:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    close_fn()
        if was_running:
            self._queue.put(None)

    def iter_frames(self, timeout_s: float = 15.0) -> Iterator[bytes]:
        """Yield captured PCM frames until ``stop()`` is called or ``timeout_s`` elapses."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            poll = min(0.1, remaining)
            try:
                item = self._queue.get(timeout=poll)
            except queue.Empty:
                if not self.is_running:
                    break
                continue
            if item is None:
                break
            yield item

    def read_bytes(self) -> bytes:
        """Return all PCM bytes currently retained in the ring buffer."""
        return self._buffer.read_all()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.stop()


def check_microphone_access() -> tuple[bool, str]:
    """Safely probe whether PortAudio and a microphone input device are available."""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        return (False, f"PortAudio/sounddevice unavailable: {exc}")

    try:
        devices = sd.query_devices()
    except Exception as exc:
        return (False, f"Microphone query failed: {exc}")

    input_devices = [
        dev
        for dev in devices
        if isinstance(dev, dict) and int(dev.get("max_input_channels", 0)) > 0
    ]
    if not input_devices:
        return (False, "No microphone input device detected.")

    try:
        default_input = sd.query_devices(kind="input")
        if isinstance(default_input, dict) and int(default_input.get("max_input_channels", 0)) > 0:
            name = str(default_input.get("name", "default"))
            return (True, f"Microphone available: {name}")
    except Exception:
        pass

    name = str(input_devices[0].get("name", "unknown"))
    return (True, f"Microphone available: {name}")


__all__ = [
    "BYTES_PER_SECOND",
    "CHANNELS",
    "DEFAULT_BLOCK_MS",
    "SAMPLE_RATE",
    "SAMPLE_WIDTH_BYTES",
    "AudioCapture",
    "AudioDecodeError",
    "AudioRingBuffer",
    "check_microphone_access",
    "compute_rms",
    "pcm_duration_ms",
    "read_pcm_from_file",
]
