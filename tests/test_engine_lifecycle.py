"""Unit tests for audio capture, VAD, normalizer, ASR engines, lifecycle manager, and SDK."""

from __future__ import annotations

import builtins
import gc
import io
import math
import struct
import sys
import threading
import time
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from noca_voice.config import Settings
from noca_voice.core import (
    CHANNELS,
    DEFAULT_BLOCK_MS,
    SAMPLE_RATE,
    SAMPLE_WIDTH_BYTES,
    AudioCapture,
    AudioRingBuffer,
    CadenceLocalEngine,
    EndpointingVAD,
    EngineManager,
    MockASREngine,
    SpeechDetector,
    VADConfig,
    build_engine_manager,
    check_microphone_access,
    compute_rms,
    default_model_dir,
    normalize_dev_transcript,
    pcm_duration_ms,
    read_pcm_from_file,
)
from noca_voice.sdk import confirm, listen, listen_result
from noca_voice.types import ASREngine, EngineManagerLike, ModelSpec


def _make_pcm_frame(amplitude: int, duration_ms: int = DEFAULT_BLOCK_MS) -> bytes:
    """Create a constant-amplitude int16 mono 16kHz PCM frame."""
    num_samples = (SAMPLE_RATE * duration_ms) // 1000
    clamped = max(-32768, min(32767, amplitude))
    return struct.pack(f"<{num_samples}h", *([clamped] * num_samples))


def _make_sine_pcm(
    amplitude: int = 8000,
    freq_hz: float = 440.0,
    duration_ms: int = 90,
    sample_rate: int = SAMPLE_RATE,
) -> bytes:
    num_samples = (sample_rate * duration_ms) // 1000
    samples = [
        int(amplitude * math.sin(2.0 * math.pi * freq_hz * idx / sample_rate))
        for idx in range(num_samples)
    ]
    return struct.pack(f"<{num_samples}h", *samples)


def _write_wav(
    path: Path,
    pcm_bytes: bytes,
    *,
    channels: int = 1,
    sample_width: int = 2,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return path


class _FakeRawInputStream:
    """Minimal fake matching ``sounddevice.RawInputStream`` for tests."""

    def __init__(
        self,
        *,
        samplerate: int,
        channels: int,
        dtype: str,
        blocksize: int,
        callback: Any,
    ) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.blocksize = blocksize
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True

    def push(self, pcm: bytes) -> None:
        self.callback(pcm, len(pcm) // SAMPLE_WIDTH_BYTES, None, None)


# ---------------------------------------------------------------------------
# Audio constants, RMS, RingBuffer, AudioCapture, Mic probe
# ---------------------------------------------------------------------------


def test_audio_constants_and_duration() -> None:
    assert SAMPLE_RATE == 16000
    assert CHANNELS == 1
    assert SAMPLE_WIDTH_BYTES == 2
    assert DEFAULT_BLOCK_MS == 30
    assert pcm_duration_ms(0) == 0
    assert pcm_duration_ms(-10) == 0
    assert pcm_duration_ms(32000) == 1000
    assert pcm_duration_ms(960) == 30


def test_compute_rms_edge_cases_and_amplitude() -> None:
    assert compute_rms(b"") == 0.0
    assert compute_rms(b"\x01\x02\x03") == 0.0  # odd byte length
    assert compute_rms(_make_pcm_frame(0)) == 0.0
    half = compute_rms(_make_pcm_frame(16384))
    assert half == pytest.approx(0.5, abs=1e-4)
    full_neg = compute_rms(_make_pcm_frame(-32768))
    assert full_neg == pytest.approx(1.0, abs=1e-6)


def test_audio_ring_buffer_wrap_clear_and_thread_safety() -> None:
    buf = AudioRingBuffer(max_duration_ms=100)  # 3200 bytes
    assert buf.max_bytes == 3200
    assert buf.duration_ms == 0

    chunk1 = b"\x01\x00" * 1000  # 2000 bytes
    chunk2 = b"\x02\x00" * 1000  # 2000 bytes
    buf.write(chunk1)
    assert buf.duration_ms == 62  # 2000 * 1000 // 32000
    buf.write(chunk2)
    data = buf.read_all()
    assert len(data) == 3200
    assert data == chunk1[800:] + chunk2
    assert buf.duration_ms == 100

    oversized = b"\x03\x00" * 2500  # 5000 bytes > 3200
    buf.write(oversized)
    assert buf.read_all() == oversized[-3200:]

    buf.clear()
    assert buf.read_all() == b""
    assert buf.duration_ms == 0

    # Concurrent writers must not corrupt buffer length or raise.
    errors: list[Exception] = []

    def writer(val: int) -> None:
        try:
            payload = struct.pack("<200h", *([val] * 200))
            for _ in range(50):
                buf.write(payload)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(buf.read_all()) == 3200


def test_audio_capture_with_fake_stream_factory() -> None:
    created: list[_FakeRawInputStream] = []
    rms_values: list[float] = []

    def factory(**kwargs: Any) -> _FakeRawInputStream:
        stream = _FakeRawInputStream(**kwargs)
        created.append(stream)
        return stream

    frame_quiet = _make_pcm_frame(0)
    frame_loud = _make_pcm_frame(16384)

    capture = AudioCapture(rms_callback=rms_values.append, stream_factory=factory)
    with capture:
        assert capture.is_running is True
        assert len(created) == 1
        stream = created[0]
        assert stream.started is True
        assert stream.samplerate == 16000
        assert stream.channels == 1
        assert stream.dtype == "int16"
        assert stream.blocksize == 480

        stream.push(frame_quiet)
        stream.push(frame_loud)

        def stop_soon() -> None:
            time.sleep(0.05)
            capture.stop()

        stopper = threading.Thread(target=stop_soon, daemon=True)
        stopper.start()
        frames = list(capture.iter_frames(timeout_s=1.0))
        stopper.join(timeout=1.0)

    assert capture.is_running is False
    assert created[0].stopped is True
    assert created[0].closed is True
    assert frames == [frame_quiet, frame_loud]
    assert capture.read_bytes() == frame_quiet + frame_loud
    assert len(rms_values) == 2
    assert rms_values[0] == 0.0
    assert rms_values[1] == pytest.approx(0.5, abs=1e-4)


def test_check_microphone_access_when_portaudio_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    ok, message = check_microphone_access()
    assert ok is False
    assert "PortAudio" in message or "sounddevice" in message


def test_check_microphone_access_with_fake_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sd = types.ModuleType("sounddevice")

    def query_devices(kind: str | None = None) -> Any:
        if kind == "input":
            return {"name": "Built-in Mic", "max_input_channels": 2}
        return [{"name": "Built-in Mic", "max_input_channels": 2}]

    fake_sd.query_devices = query_devices  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    ok, message = check_microphone_access()
    assert ok is True
    assert "Built-in Mic" in message

    fake_sd.query_devices = lambda kind=None: []  # type: ignore[attr-defined]
    ok_empty, msg_empty = check_microphone_access()
    assert ok_empty is False
    assert "No microphone" in msg_empty


def test_read_pcm_from_file_wav_and_raw(tmp_path: Path) -> None:
    pcm = _make_sine_pcm(amplitude=6000, duration_ms=100)
    wav_path = _write_wav(tmp_path / "sample.wav", pcm)
    assert read_pcm_from_file(wav_path) == pcm

    # Stereo 8kHz WAV downmixes to mono and resamples to 16kHz.
    mono_8k = np.frombuffer(_make_sine_pcm(duration_ms=100, sample_rate=8000), dtype="<i2")
    stereo_8k = np.column_stack([mono_8k, mono_8k]).reshape(-1).astype("<i2").tobytes()
    stereo_wav = _write_wav(tmp_path / "stereo8k.wav", stereo_8k, channels=2, sample_rate=8000)
    decoded = read_pcm_from_file(stereo_wav)
    assert pcm_duration_ms(len(decoded)) == 100

    # Raw PCM bytes pass through unchanged.
    raw_path = tmp_path / "raw.pcm"
    raw_path.write_bytes(pcm)
    assert read_pcm_from_file(raw_path) == pcm


# ---------------------------------------------------------------------------
# VAD
# ---------------------------------------------------------------------------


def test_speech_detector_fallback_to_rms(tmp_path: Path) -> None:
    detector = SpeechDetector(energy_threshold=0.02, silero_model_path=tmp_path / "missing.onnx")
    assert detector.backend == "rms_energy"
    assert detector.using_silero is False
    assert detector.is_speech(_make_pcm_frame(0)) is False
    assert detector.is_speech(_make_pcm_frame(4000)) is True


def test_vad_end_of_speech_after_silence() -> None:
    silence = _make_pcm_frame(0, duration_ms=30)
    speech = _make_pcm_frame(5000, duration_ms=30)
    # 3 silent -> 5 speech (150ms >= 90ms) -> 30 silent (900ms >= 800ms) -> extra frames ignored.
    frames = [silence] * 3 + [speech] * 5 + [silence] * 30 + [speech] * 5
    vad = EndpointingVAD(
        VADConfig(silence_ms=800, timeout_ms=15000, energy_threshold=0.015, min_speech_ms=90)
    )
    result = vad.capture_utterance(frames)

    assert result.speech_detected is True
    assert result.timed_out is False
    # Stops at 27th silent frame (27 * 30 = 810ms >= 800ms) -> 5 + 27 = 32 frames = 960ms.
    assert result.duration_ms == 960
    assert len(result.pcm_16k_mono) == len(speech) * 32


def test_vad_ignores_brief_click_before_real_speech() -> None:
    silence = _make_pcm_frame(0, duration_ms=30)
    speech = _make_pcm_frame(5000, duration_ms=30)
    # Single 30ms click < min_speech_ms=90, followed by silence, then real speech.
    frames = [speech] + [silence] * 5 + [speech] * 4 + [silence] * 27
    vad = EndpointingVAD(VADConfig(silence_ms=800, timeout_ms=15000, min_speech_ms=90))
    result = vad.capture_utterance(frames)

    assert result.speech_detected is True
    assert result.timed_out is False
    assert result.duration_ms == (4 + 27) * 30


def test_vad_timeout_with_fake_clock_and_silence_frames() -> None:
    silence = _make_pcm_frame(0, duration_ms=30)
    ticks = iter([0.0, 0.5, 1.0, 2.5])
    vad = EndpointingVAD(VADConfig(silence_ms=800, timeout_ms=2000))
    result = vad.capture_utterance([silence] * 5, clock=lambda: next(ticks))

    assert result.speech_detected is False
    assert result.timed_out is True
    assert result.pcm_16k_mono == b""
    assert result.duration_ms == 0

    # Also times out via frame durations when wall clock doesn't advance.
    vad_short = EndpointingVAD(VADConfig(silence_ms=800, timeout_ms=200))
    res_short = vad_short.capture_utterance([silence] * 10, clock=lambda: 0.0)
    assert res_short.speech_detected is False
    assert res_short.timed_out is True


def test_vad_silence_endpoint_via_fake_clock() -> None:
    silence = _make_pcm_frame(0, duration_ms=30)
    speech = _make_pcm_frame(5000, duration_ms=30)
    # start=0.0, s1=0.03, s2=0.06, s3=0.09 (speech confirmed), sil1=0.12, sil2=1.0 (0.88s >= 0.8s)
    ticks = iter([0.0, 0.03, 0.06, 0.09, 0.12, 1.0])
    vad = EndpointingVAD(VADConfig(silence_ms=800, timeout_ms=15000, min_speech_ms=90))
    result = vad.capture_utterance(
        [speech, speech, speech, silence, silence],
        clock=lambda: next(ticks),
    )

    assert result.speech_detected is True
    assert result.timed_out is False
    assert result.duration_ms == 150


# ---------------------------------------------------------------------------
# Normalizer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("start no ka daemon", "start noca daemon"),
        ("check noka status", "check noca status"),
        ("run dash dash json", "run --json"),
        ("pass standalone dash dash", "pass standalone --"),
        ("git commit dash dash amend", "git commit --amend"),
        ("write to slash tmp", "write to /tmp"),
        (
            "paths slash var slash etc slash usr slash app slash home "
            "slash sandbox slash opt slash v1",
            "paths /var /etc /usr /app /home /sandbox /opt /v1",
        ),
        ("do not touch backslash tmp", "do not touch backslash tmp"),
        ("launch with uv x over m c p and s s e", "launch with uvx over mcp and sse"),
        ("NO KA dash dash verbose slash tmp", "noca --verbose /tmp"),
    ],
)
def test_normalize_dev_transcript_rules(raw: str, expected: str) -> None:
    assert normalize_dev_transcript(raw, enabled=True) == expected


def test_normalize_dev_transcript_opt_out() -> None:
    raw = "run no ka with uv x dash dash flag slash tmp over m c p and s s e"
    assert normalize_dev_transcript(raw, enabled=False) == raw


# ---------------------------------------------------------------------------
# Engines & EngineManager lifecycle
# ---------------------------------------------------------------------------


def test_mock_asr_engine_pcm_and_file(tmp_path: Path) -> None:
    engine = MockASREngine(responses=["first line", "second line"], latency_ms=5)
    assert isinstance(engine, ASREngine)
    assert engine.is_loaded is False
    assert engine.load_count == 0

    pcm = _make_sine_pcm(duration_ms=120)
    first = engine.transcribe_pcm(pcm)
    assert engine.is_loaded is True
    assert engine.load_count == 1
    assert engine.transcribe_count == 1
    assert first.text == "first line"
    assert first.duration_ms == 120
    assert first.inference_ms >= 0

    wav_path = _write_wav(tmp_path / "clip.wav", pcm)
    second = engine.transcribe_file(wav_path)
    assert second.text == "second line"
    assert second.duration_ms == 120
    assert engine.transcribe_count == 2

    # Wraps deterministically.
    third = engine.transcribe_pcm(pcm)
    assert third.text == "first line"

    engine.unload()
    assert engine.is_loaded is False
    assert engine.unload_count == 1
    engine.unload()  # idempotent
    assert engine.unload_count == 1


def test_cadence_local_engine_default_not_implemented(tmp_path: Path) -> None:
    engine = CadenceLocalEngine(model_variant="nano-q3-gguf", model_cache_dir=tmp_path)
    assert isinstance(engine, ASREngine)
    assert engine.model_dir == tmp_path / "nano-q3-gguf"
    with pytest.raises(NotImplementedError, match="nano-q3-gguf"):
        engine.load()
    with pytest.raises(NotImplementedError):
        engine._infer_pcm(object(), b"")


def test_cadence_local_engine_injected_hooks_and_gc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded_args: list[tuple[Path, ModelSpec]] = []
    gc_calls: list[int] = []

    def loader(model_dir: Path, spec: ModelSpec) -> dict[str, str]:
        loaded_args.append((model_dir, spec))
        return {"variant": spec.variant}

    def infer(handle: Any, pcm: bytes) -> str:
        return f"{handle['variant']}:{len(pcm)}"

    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(1) or 0)

    engine = CadenceLocalEngine(
        model_variant="nano-q2-mlx",
        model_cache_dir=tmp_path,
        weight_loader=loader,
        infer_fn=infer,
    )
    pcm = _make_sine_pcm(duration_ms=60)
    wav_path = _write_wav(tmp_path / "test.wav", pcm)

    res = engine.transcribe_file(wav_path)
    assert engine.is_loaded is True
    assert len(loaded_args) == 1
    assert loaded_args[0][0] == tmp_path / "nano-q2-mlx"
    assert loaded_args[0][1].variant == "nano-q2-mlx"
    assert res.text == f"nano-q2-mlx:{len(pcm)}"
    assert res.duration_ms == 60

    engine.unload()
    assert engine.is_loaded is False
    assert len(gc_calls) >= 1


def test_engine_manager_lazy_load_and_idle_auto_unload(monkeypatch: pytest.MonkeyPatch) -> None:
    mock = MockASREngine(responses=["hello no ka dash dash json"])
    unloaded = threading.Event()
    gc_calls: list[int] = []
    real_collect = gc.collect

    def spy_collect() -> int:
        gc_calls.append(1)
        return real_collect()

    monkeypatch.setattr(gc, "collect", spy_collect)

    manager = EngineManager(
        mock,
        idle_unload_seconds=0.1,
        normalize_dev_terms=True,
        on_unload=unloaded.set,
    )
    assert isinstance(manager, EngineManagerLike)
    assert manager.is_loaded is False
    assert manager.idle_seconds == 0.0
    assert mock.load_count == 0

    pcm = _make_sine_pcm(duration_ms=60)
    res_norm = manager.transcribe_pcm(pcm, normalize=True)
    assert res_norm.text == "hello noca --json"
    assert manager.is_loaded is True
    assert mock.load_count == 1

    res_raw = manager.transcribe_pcm(pcm, normalize=False)
    assert res_raw.text == "hello no ka dash dash json"
    assert mock.load_count == 1

    assert unloaded.wait(timeout=1.5) is True
    assert manager.is_loaded is False
    assert mock.unload_count == 1
    assert len(gc_calls) >= 1


def test_engine_manager_zero_idle_unloads_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    mock = MockASREngine(responses=["ok"])
    callback_count = 0
    gc_calls: list[int] = []
    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(1) or 0)

    def on_unload() -> None:
        nonlocal callback_count
        callback_count += 1

    manager = EngineManager(mock, idle_unload_seconds=0, on_unload=on_unload)
    res = manager.transcribe_pcm(_make_sine_pcm(duration_ms=30))
    assert res.text == "ok"
    assert manager.is_loaded is False
    assert mock.load_count == 1
    assert mock.unload_count == 1
    assert callback_count == 1
    assert len(gc_calls) >= 1


def test_engine_manager_thread_safety_and_builder(tmp_path: Path) -> None:
    mock = MockASREngine(responses=["a", "b", "c"], latency_ms=2)
    manager = EngineManager(mock, idle_unload_seconds=5)
    pcm = _make_sine_pcm(duration_ms=30)
    results: list[str] = []
    errors: list[Exception] = []

    def worker() -> None:
        try:
            for _ in range(5):
                results.append(manager.transcribe_pcm(pcm).text)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(results) == 30
    assert mock.load_count == 1
    assert mock.transcribe_count == 30
    manager.unload()
    assert manager.is_loaded is False

    settings = Settings(
        backend="mock",
        model_variant="nano-q3-gguf",
        model_cache_dir=tmp_path,
        idle_unload_seconds=0,
    )
    assert default_model_dir(settings) == tmp_path / "nano-q3-gguf"
    built = build_engine_manager(settings)
    assert isinstance(built.engine, MockASREngine)


def test_engine_manager_normalize_dev_terms_gate() -> None:
    mock = MockASREngine(responses=["no ka dash dash test"])
    manager = EngineManager(mock, normalize_dev_terms=False, idle_unload_seconds=0)
    res = manager.transcribe_pcm(_make_sine_pcm(duration_ms=30), normalize=True)
    assert res.text == "no ka dash dash test"


# ---------------------------------------------------------------------------
# SDK
# ---------------------------------------------------------------------------


def _speech_frames(num_speech: int = 5, num_silence: int = 28) -> list[bytes]:
    speech = _make_pcm_frame(5000, duration_ms=30)
    silence = _make_pcm_frame(0, duration_ms=30)
    return [speech] * num_speech + [silence] * num_silence


def test_sdk_listen_and_listen_result() -> None:
    mock = MockASREngine(responses=["open slash tmp dash dash check"])
    manager = EngineManager(mock, idle_unload_seconds=0, normalize_dev_terms=True)

    result = listen_result(
        timeout_seconds=5,
        normalize=True,
        engine_manager=manager,
        audio_frames=_speech_frames(),
    )
    assert result.text == "open /tmp --check"
    assert result.timed_out is False
    assert result.duration_ms > 0

    raw_text = listen(
        timeout_seconds=5,
        normalize=False,
        engine_manager=manager,
        audio_frames=_speech_frames(),
    )
    assert raw_text == "open slash tmp dash dash check"


def test_sdk_listen_result_timeout() -> None:
    mock = MockASREngine(responses=["should not be used"])
    manager = EngineManager(mock, idle_unload_seconds=0)
    silence_frames = [_make_pcm_frame(0, duration_ms=30)] * 40  # 1200ms > 1000ms

    result = listen_result(
        timeout_seconds=1,
        engine_manager=manager,
        audio_frames=silence_frames,
    )
    assert result.timed_out is True
    assert result.text == ""
    assert mock.transcribe_count == 0


@pytest.mark.parametrize(
    ("response", "frames_kind", "expected_decision"),
    [
        ("yes", "speech", "approve"),
        ("Approve!", "speech", "approve"),
        ("cancel", "speech", "deny"),
        ("do not approve", "speech", "ambiguous"),
        ("maybe", "speech", "ambiguous"),
        ("yes", "timeout", "timeout"),
    ],
)
def test_sdk_confirm_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    response: str,
    frames_kind: str,
    expected_decision: str,
) -> None:
    stderr_buf = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr_buf)

    mock = MockASREngine(responses=[response])
    manager = EngineManager(mock, idle_unload_seconds=0)
    frames = (
        _speech_frames() if frames_kind == "speech" else [_make_pcm_frame(0, duration_ms=30)] * 40
    )

    outcome = confirm(
        "Deploy to prod?",
        timeout_seconds=1,
        engine_manager=manager,
        audio_frames=frames,
    )
    assert "Deploy to prod?" in stderr_buf.getvalue()
    assert outcome.decision == expected_decision
