"""Unit tests for audio capture, VAD, normalizer, ASR engines, lifecycle manager, and SDK."""

from __future__ import annotations

import builtins
import gc
import importlib.util
import io
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from noca_voice.config import MODEL_SPECS, Settings
from noca_voice.core import (
    CHANNELS,
    DEFAULT_BLOCK_MS,
    SAMPLE_RATE,
    SAMPLE_WIDTH_BYTES,
    AudioCapture,
    AudioRingBuffer,
    CadenceHostSession,
    CadenceLocalEngine,
    EndpointingVAD,
    EngineManager,
    MLXAudioSession,
    MockASREngine,
    RuntimeSession,
    SpeechDetector,
    TranscribeCLISession,
    VADConfig,
    build_engine_manager,
    check_microphone_access,
    compute_rms,
    default_model_dir,
    detect_available_runtime,
    find_cadence_gguf_host,
    find_cadence_mlx_host,
    find_transcribe_cli,
    load_cadence_runtime,
    normalize_dev_transcript,
    pcm16_to_float32_le,
    pcm_duration_ms,
    read_pcm_from_file,
    recv_cadence_msg,
    send_cadence_msg,
)
from noca_voice.core import cadence_runtime as cadence_runtime_mod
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
        VADConfig(
            silence_ms=800,
            timeout_ms=15000,
            energy_threshold=0.015,
            min_speech_ms=90,
            pre_roll_ms=0,
        )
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
    vad = EndpointingVAD(
        VADConfig(silence_ms=800, timeout_ms=15000, min_speech_ms=90, pre_roll_ms=0)
    )
    result = vad.capture_utterance(frames)

    assert result.speech_detected is True
    assert result.timed_out is False
    assert result.duration_ms == (4 + 27) * 30


def test_vad_keeps_pre_roll_so_soft_onsets_reach_asr() -> None:
    silence = _make_pcm_frame(0, duration_ms=30)
    soft = _make_pcm_frame(200, duration_ms=30)  # below threshold, like a quiet "a-" onset
    speech = _make_pcm_frame(5000, duration_ms=30)
    frames = [silence] * 20 + [soft] * 4 + [speech] * 4 + [silence] * 27
    vad = EndpointingVAD(VADConfig(silence_ms=800, timeout_ms=15000, min_speech_ms=90))
    result = vad.capture_utterance(frames)

    # Default 300 ms pre-roll = the 10 frames before detection: 6 silent + 4 soft.
    pre = silence * 6 + soft * 4
    assert result.pcm_16k_mono.startswith(pre + speech * 4)
    assert result.duration_ms == (10 + 4 + 27) * 30


def test_vad_silent_stream_ending_early_is_a_timeout() -> None:
    # Real mic iterators stop on their own deadline just before timeout_ms is reached.
    silence = _make_pcm_frame(0, duration_ms=30)
    result = EndpointingVAD(VADConfig(timeout_ms=15000)).capture_utterance([silence] * 10)
    assert result.speech_detected is False
    assert result.timed_out is True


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


def _touch_complete_model_bundle(cache_dir: Path, spec: ModelSpec) -> Path:
    model_dir = cache_dir / spec.variant
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / spec.filename).write_bytes(b"weights")
    for fname in spec.supporting_files:
        (model_dir / fname).write_text("{}", encoding="utf-8")
    return model_dir


def _write_fake_cadence_host(script_path: Path, *, mode: str = "unix") -> Path:
    """Create an executable fake Cadence host speaking the real 4-byte BE protocol."""
    use_tcp = mode == "tcp"
    script = f"""#!{sys.executable}
import argparse
import json
import os
import socket
import struct
import sys

def recv_exact(conn, size):
    chunks = []
    remaining = size
    while remaining > 0:
        data = conn.recv(remaining)
        if not data:
            raise ConnectionError("EOF")
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)

def recv_msg(conn):
    (header_len,) = struct.unpack(">I", recv_exact(conn, 4))
    header = json.loads(recv_exact(conn, header_len).decode("utf-8"))
    payload_bytes = header.get("payload_bytes", 0)
    payload = recv_exact(conn, payload_bytes) if payload_bytes else b""
    return header, payload

def send_msg(conn, header, payload=b""):
    wire = dict(header)
    wire["payload_bytes"] = len(payload)
    raw = json.dumps(wire).encode("utf-8")
    conn.sendall(struct.pack(">I", len(raw)) + raw + payload)

parser = argparse.ArgumentParser()
parser.add_argument("--socket", required=True)
parser.add_argument("--engine-id", required=True)
parser.add_argument("--model", required=True)
args = parser.parse_args()

if {use_tcp!r}:
    host, port_str = args.socket.rsplit(":", 1)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, int(port_str)))
else:
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.socket)

srv.listen(1)
print("READY", flush=True)
conn, _ = srv.accept()
try:
    while True:
        header, payload = recv_msg(conn)
        op = header.get("op")
        if op == "shutdown":
            send_msg(conn, {{"ok": True}})
            break
        if op == "transcribe":
            lang = header.get("language", "en")
            if lang == "fail":
                send_msg(conn, {{"ok": False, "error": "forced host failure"}})
                continue
            num_floats = len(payload) // 4
            vals = struct.unpack(f"<{{num_floats}}f", payload) if num_floats else ()
            first_val = round(vals[0], 4) if vals else 0.0
            last_val = round(vals[-1], 4) if vals else 0.0
            text = (
                f"  {{args.engine_id}}|{{os.path.basename(args.model)}}"
                f"|{{lang}}|{{num_floats}}|{{first_val}}|{{last_val}}  "
            )
            send_msg(conn, {{"ok": True, "transcript": {{"text": text}}}})
        else:
            send_msg(conn, {{"ok": False, "error": f"unknown op {{op}}"}})
finally:
    conn.close()
    srv.close()
"""
    script_path.write_text(script, encoding="utf-8")
    os.chmod(script_path, 0o755)
    return script_path


def test_pcm16_to_float32_le_conversion() -> None:
    assert pcm16_to_float32_le(b"") == b""
    assert pcm16_to_float32_le(b"\x01") == b""  # single odd byte dropped cleanly
    raw = struct.pack("<3h", -32768, 0, 32767) + b"\x7f"
    converted = pcm16_to_float32_le(raw)
    arr = np.frombuffer(converted, dtype="<f4")
    assert arr.shape == (3,)
    assert arr[0] == pytest.approx(-1.0, abs=1e-6)
    assert arr[1] == pytest.approx(0.0, abs=1e-6)
    assert arr[2] == pytest.approx(32767.0 / 32768.0, abs=1e-6)
    assert np.all((arr >= -1.0) & (arr <= 1.0))


def test_cadence_protocol_framing_and_errors() -> None:
    client, server = socket.socketpair()
    try:
        payload = b"\x00\x01\x02\x03"
        send_cadence_msg(client, {"op": "transcribe", "language": "en"}, payload)

        # Inspect raw wire prefix directly.
        raw_len = struct.unpack(">I", server.recv(4))[0]
        raw_header = server.recv(raw_len)
        parsed = json.loads(raw_header.decode("utf-8"))
        assert parsed == {"op": "transcribe", "language": "en", "payload_bytes": 4}
        assert server.recv(4) == payload

        # Round-trip via recv_cadence_msg.
        send_cadence_msg(server, {"ok": True, "transcript": {"text": "hi"}})
        header, body = recv_cadence_msg(client)
        assert header == {"ok": True, "transcript": {"text": "hi"}, "payload_bytes": 0}
        assert body == b""

        # Header > 1 MiB rejected on both send and receive.
        with pytest.raises(ValueError, match="exceeds maximum"):
            send_cadence_msg(client, {"pad": "x" * (1024 * 1024 + 10)})

        server.sendall(struct.pack(">I", 1024 * 1024 + 1))
        with pytest.raises(ValueError, match="Invalid Cadence header size"):
            recv_cadence_msg(client)

        # Invalid JSON and negative payload_bytes rejected.
        bad_json = b"{not-json"
        server.sendall(struct.pack(">I", len(bad_json)) + bad_json)
        with pytest.raises(ValueError, match="Malformed Cadence JSON header"):
            recv_cadence_msg(client)

        neg_payload = json.dumps({"payload_bytes": -1}).encode("utf-8")
        server.sendall(struct.pack(">I", len(neg_payload)) + neg_payload)
        with pytest.raises(ValueError, match="Invalid Cadence payload_bytes"):
            recv_cadence_msg(client)

        # Truncated read raises ConnectionError.
        server.sendall(struct.pack(">I", 10) + b"short")
        server.close()
        with pytest.raises(ConnectionError, match="closed"):
            recv_cadence_msg(client)
    finally:
        client.close()
        server.close()


def test_host_structured_error_reply_surfaces_message() -> None:
    client, server = socket.socketpair()
    try:
        session = object.__new__(cadence_runtime_mod.CadenceHostSession)
        session._lock = threading.Lock()
        session._closed = False
        session._sock = client
        send_cadence_msg(
            server,
            {"ok": False, "error": {"message": 'unknown op Some("bogus")', "type": "ValueError"}},
        )
        with pytest.raises(RuntimeError) as excinfo:
            session.transcribe(b"\x00\x00")
        assert str(excinfo.value) == 'Cadence host transcribe failed: unknown op Some("bogus")'
    finally:
        client.close()
        server.close()


def test_runtime_discovery_and_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mlx_override = tmp_path / "custom-mlx-host"
    mlx_env = tmp_path / "env-mlx-host"
    gguf_which = tmp_path / "which-gguf-host"
    cache_bin_dir = tmp_path / "cache-bin"
    cache_bin_dir.mkdir()
    transcribe_cached = cache_bin_dir / "transcribe"

    for p in (mlx_override, mlx_env, gguf_which, transcribe_cached):
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(p, 0o755)

    monkeypatch.setattr(cadence_runtime_mod, "DEFAULT_BIN_DIR", cache_bin_dir)
    monkeypatch.setattr(cadence_runtime_mod, "MACOS_CADENCE_APP_MLX_HOST", tmp_path / "no-app")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv(cadence_runtime_mod.CADENCE_MLX_HOST_ENV, raising=False)
    monkeypatch.delenv(cadence_runtime_mod.CADENCE_GGUF_HOST_ENV, raising=False)
    monkeypatch.delenv(cadence_runtime_mod.TRANSCRIBE_BIN_ENV, raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    assert find_cadence_mlx_host() is None
    assert find_cadence_gguf_host() is None
    assert find_transcribe_cli() == transcribe_cached

    # Override beats env.
    monkeypatch.setenv(cadence_runtime_mod.CADENCE_MLX_HOST_ENV, str(mlx_env))
    assert find_cadence_mlx_host() == mlx_env
    assert find_cadence_mlx_host(mlx_override) == mlx_override

    mlx_spec = MODEL_SPECS["nano-q3-mlx"]
    gguf_spec = MODEL_SPECS["nano-q3-gguf"]

    ok, detail = detect_available_runtime(mlx_spec, mlx_host_bin=mlx_override)
    assert ok is True
    assert "cadence-engine-host" in detail

    monkeypatch.delenv(cadence_runtime_mod.CADENCE_MLX_HOST_ENV, raising=False)
    ok_missing, detail_missing = detect_available_runtime(mlx_spec)
    assert ok_missing is False
    assert "noca-voice[mlx]" in detail_missing
    assert "cadence-engine-host" in detail_missing

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "mlx_audio" else None,
    )
    ok_mlx_audio, detail_mlx_audio = detect_available_runtime(mlx_spec)
    assert ok_mlx_audio is True
    assert "mlx-audio" in detail_mlx_audio

    ok_cli, detail_cli = detect_available_runtime(gguf_spec)
    assert ok_cli is True
    assert "transcribe" in detail_cli

    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(gguf_which) if name == "cadence-gguf-host" else None,
    )
    assert find_cadence_gguf_host() == gguf_which
    ok_gguf, detail_gguf = detect_available_runtime(gguf_spec)
    assert ok_gguf is True
    assert "cadence-gguf-host" in detail_gguf

    # Missing both GGUF host and transcribe CLI gives actionable hint.
    monkeypatch.setattr(shutil, "which", lambda name: None)
    transcribe_cached.unlink()
    ok_gguf_miss, detail_gguf_miss = detect_available_runtime(gguf_spec)
    assert ok_gguf_miss is False
    assert "cadence-gguf-host" in detail_gguf_miss
    assert "transcribe" in detail_gguf_miss


def test_cadence_local_engine_missing_weights_and_supporting_files(tmp_path: Path) -> None:
    gguf_engine = CadenceLocalEngine(model_variant="nano-q3-gguf", model_cache_dir=tmp_path)
    assert isinstance(gguf_engine, ASREngine)
    assert gguf_engine.model_dir == tmp_path / "nano-q3-gguf"
    with pytest.raises(FileNotFoundError, match="noca-voice init"):
        gguf_engine.load()

    # For nano-q3-mlx, primary weight alone without supporting files must fail clearly.
    mlx_dir = tmp_path / "nano-q3-mlx"
    mlx_dir.mkdir()
    (mlx_dir / MODEL_SPECS["nano-q3-mlx"].filename).write_bytes(b"weights")
    mlx_engine = CadenceLocalEngine(model_variant="nano-q3-mlx", model_cache_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="config.json") as exc_info:
        mlx_engine.load()
    assert "tokenizer.json" in str(exc_info.value)
    assert "noca-voice init" in str(exc_info.value)


def test_cadence_local_engine_missing_runtime_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cadence_runtime_mod, "find_cadence_mlx_host", lambda override=None: None)
    monkeypatch.setattr(cadence_runtime_mod, "find_cadence_gguf_host", lambda override=None: None)
    monkeypatch.setattr(cadence_runtime_mod, "find_transcribe_cli", lambda override=None: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    _touch_complete_model_bundle(tmp_path, MODEL_SPECS["nano-q3-mlx"])
    _touch_complete_model_bundle(tmp_path, MODEL_SPECS["nano-q3-gguf"])

    mlx_engine = CadenceLocalEngine(model_variant="nano-q3-mlx", model_cache_dir=tmp_path)
    with pytest.raises(RuntimeError, match="noca-voice\\[mlx\\]"):
        mlx_engine.load()

    gguf_engine = CadenceLocalEngine(model_variant="nano-q3-gguf", model_cache_dir=tmp_path)
    with pytest.raises(RuntimeError, match="cadence-gguf-host"):
        gguf_engine.load()


def test_load_cadence_runtime_priority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mlx_dir = _touch_complete_model_bundle(tmp_path, MODEL_SPECS["nano-q3-mlx"])
    gguf_dir = _touch_complete_model_bundle(tmp_path, MODEL_SPECS["nano-q3-gguf"])
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _FakeHost:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            calls.append(("host", args, kwargs))

        def transcribe(self, pcm_16k_mono: bytes, language: str = "en") -> str:
            return "host"

        def close(self) -> None:
            return None

    class _FakeMLX:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            calls.append(("mlx", args, kwargs))

        def transcribe(self, pcm_16k_mono: bytes, language: str = "en") -> str:
            return "mlx"

        def close(self) -> None:
            return None

    class _FakeCLI:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            calls.append(("cli", args, kwargs))

        def transcribe(self, pcm_16k_mono: bytes, language: str = "en") -> str:
            return "cli"

        def close(self) -> None:
            return None

    monkeypatch.setattr(cadence_runtime_mod, "CadenceHostSession", _FakeHost)
    monkeypatch.setattr(cadence_runtime_mod, "MLXAudioSession", _FakeMLX)
    monkeypatch.setattr(cadence_runtime_mod, "TranscribeCLISession", _FakeCLI)

    fake_mlx_host = tmp_path / "cadence-engine-host"
    fake_gguf_host = tmp_path / "cadence-gguf-host"
    fake_cli = tmp_path / "transcribe"

    # MLX prefers cadence-engine-host over mlx-audio.
    monkeypatch.setattr(
        cadence_runtime_mod,
        "find_cadence_mlx_host",
        lambda override=None: fake_mlx_host,
    )
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    session = load_cadence_runtime(mlx_dir, MODEL_SPECS["nano-q3-mlx"])
    assert isinstance(session, RuntimeSession)
    assert calls[-1][0] == "host"
    assert calls[-1][1] == (fake_mlx_host, mlx_dir, "nano-q3-mlx")

    # MLX falls back to mlx-audio when host is absent.
    monkeypatch.setattr(cadence_runtime_mod, "find_cadence_mlx_host", lambda override=None: None)
    load_cadence_runtime(mlx_dir, MODEL_SPECS["nano-q3-mlx"])
    assert calls[-1][0] == "mlx"
    assert calls[-1][2] == {"cache_limit_mb": 12}

    # GGUF prefers cadence-gguf-host over transcribe CLI.
    monkeypatch.setattr(
        cadence_runtime_mod,
        "find_cadence_gguf_host",
        lambda override=None: fake_gguf_host,
    )
    monkeypatch.setattr(cadence_runtime_mod, "find_transcribe_cli", lambda override=None: fake_cli)
    load_cadence_runtime(gguf_dir, MODEL_SPECS["nano-q3-gguf"])
    assert calls[-1][0] == "host"
    assert calls[-1][1] == (
        fake_gguf_host,
        gguf_dir / MODEL_SPECS["nano-q3-gguf"].filename,
        "nano-q3-gguf",
    )

    # GGUF falls back to transcribe CLI when host is absent.
    monkeypatch.setattr(cadence_runtime_mod, "find_cadence_gguf_host", lambda override=None: None)
    load_cadence_runtime(gguf_dir, MODEL_SPECS["nano-q3-gguf"])
    assert calls[-1][0] == "cli"
    assert calls[-1][1] == (fake_cli, gguf_dir / MODEL_SPECS["nano-q3-gguf"].filename)


def test_cadence_host_session_unix_socket_end_to_end(tmp_path: Path) -> None:
    host_script = _write_fake_cadence_host(tmp_path / "fake-host.py", mode="unix")
    model_file = tmp_path / "nano-Q3_K_M-text.gguf"
    model_file.write_bytes(b"gguf")

    session = CadenceHostSession(
        host_script,
        model_file,
        "nano-q3-gguf",
        startup_timeout_s=5.0,
        request_timeout_s=5.0,
        use_tcp=False,
    )
    assert isinstance(session, RuntimeSession)
    tmpdir_path = Path(session._tmpdir.name) if session._tmpdir is not None else None
    proc = session._proc
    assert tmpdir_path is not None and tmpdir_path.exists()
    assert proc is not None

    try:
        pcm = struct.pack("<4h", -32768, 0, 16384, 32767)
        transcript = session.transcribe(pcm, language="en")
        assert transcript == "nano-q3-gguf|nano-Q3_K_M-text.gguf|en|4|-1.0|1.0"

        with pytest.raises(RuntimeError, match="forced host failure"):
            session.transcribe(pcm, language="fail")
    finally:
        session.close()

    # Shutdown cleaned up subprocess and temp socket dir; repeated close is idempotent.
    assert proc.poll() == 0
    assert not tmpdir_path.exists()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.transcribe(b"")


def test_cadence_host_session_tcp_and_early_exit(tmp_path: Path) -> None:
    tcp_host = _write_fake_cadence_host(tmp_path / "fake-tcp-host.py", mode="tcp")
    model_file = tmp_path / "model.safetensors"
    model_file.write_bytes(b"mlx")

    session = CadenceHostSession(
        tcp_host,
        model_file,
        "nano-q3-mlx",
        startup_timeout_s=5.0,
        request_timeout_s=5.0,
        use_tcp=True,
    )
    try:
        pcm = struct.pack("<2h", 0, 16384)
        assert session.transcribe(pcm, language="de") == (
            "nano-q3-mlx|model.safetensors|de|2|0.0|0.5"
        )
    finally:
        session.close()

    broken_host = tmp_path / "broken-host.py"
    broken_host.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "print('boom: bad model', file=sys.stderr, flush=True)\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )
    os.chmod(broken_host, 0o755)
    with pytest.raises(RuntimeError, match="boom: bad model"):
        CadenceHostSession(broken_host, model_file, "nano-q3-gguf", startup_timeout_s=5.0)


def test_mlx_audio_session_cache_limit_fallback_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []
    gc_calls: list[int] = []
    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(1) or 0)

    class _FakeModelClean:
        def generate(self, audio: np.ndarray, *, language: str, transcript_mode: str) -> Any:
            events.append(("generate_clean", (audio.dtype, language, transcript_mode, audio.shape)))
            return types.SimpleNamespace(text="  clean transcript  ")

    class _FakeMX:
        def set_cache_limit(self, limit: int) -> None:
            events.append(("set_cache_limit", limit))

        def clear_cache(self) -> None:
            events.append(("clear_cache", None))

    class _FakeSTT:
        def load(self, model_dir: str) -> _FakeModelClean:
            events.append(("load", model_dir))
            return _FakeModelClean()

    session = MLXAudioSession(
        tmp_path,
        cache_limit_mb=12,
        mx_module=_FakeMX(),
        stt_module=_FakeSTT(),
    )
    assert isinstance(session, RuntimeSession)
    assert events[0] == ("set_cache_limit", 12 * 1024 * 1024)
    assert events[1] == ("load", str(tmp_path))

    pcm = struct.pack("<2h", -32768, 16384)
    assert session.transcribe(pcm, language="fr") == "clean transcript"
    assert events[2] == ("generate_clean", (np.dtype("<f4"), "fr", "clean", (2,)))

    session.close()
    assert ("clear_cache", None) in events
    assert len(gc_calls) >= 1
    session.close()  # idempotent

    # TypeError fallback when model.generate does not accept transcript_mode, plus mx.metal.*.
    metal_events: list[tuple[str, Any]] = []

    class _FakeModelLegacy:
        def generate(self, audio: np.ndarray, *, language: str) -> str:
            metal_events.append(("generate_legacy", (language, float(audio[0]))))
            return "  legacy output  "

    class _FakeMXMetal:
        class _Metal:
            @staticmethod
            def set_cache_limit(limit: int) -> None:
                metal_events.append(("metal_set_limit", limit))

            @staticmethod
            def clear_cache() -> None:
                metal_events.append(("metal_clear_cache", None))

        metal = _Metal()

    class _FakeSTTLegacy:
        def load(self, model_dir: str) -> _FakeModelLegacy:
            return _FakeModelLegacy()

    legacy_session = MLXAudioSession(
        tmp_path,
        cache_limit_mb=12,
        mx_module=_FakeMXMetal(),
        stt_module=_FakeSTTLegacy(),
    )
    assert metal_events[0] == ("metal_set_limit", 12 * 1024 * 1024)
    assert legacy_session.transcribe(struct.pack("<1h", 0), language="en") == "legacy output"
    legacy_session.close()
    assert ("metal_clear_cache", None) in metal_events


def test_transcribe_cli_session_argv_wav_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli_bin = tmp_path / "transcribe"
    model_path = tmp_path / "nano-Q3_K_M-text.gguf"
    pcm = _make_sine_pcm(duration_ms=60)
    captured_argv: list[str] = []
    seen_wav_paths: list[Path] = []

    def fake_run(
        argv: list[str],
        *,
        capture_output: bool,
        text: bool,
        timeout: float,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert capture_output is True
        assert text is True
        assert check is False
        assert timeout > 0
        captured_argv[:] = argv
        wav_path = Path(argv[argv.index("-f") + 1])
        seen_wav_paths.append(wav_path)
        assert wav_path.is_file()
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            assert wf.readframes(wf.getnframes()) == pcm
        return subprocess.CompletedProcess(argv, 0, stdout="  hello cli \n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    session = TranscribeCLISession(cli_bin, model_path)
    assert isinstance(session, RuntimeSession)
    assert session.transcribe(pcm, language="es") == "hello cli"
    assert captured_argv[0] == str(cli_bin)
    assert captured_argv[1:3] == ["-m", str(model_path)]
    assert captured_argv[3] == "-f"
    assert captured_argv[5:7] == ["-l", "es"]
    assert not seen_wav_paths[-1].exists()
    session.close()

    def failing_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        wav_path = Path(argv[argv.index("-f") + 1])
        seen_wav_paths.append(wav_path)
        return subprocess.CompletedProcess(argv, 2, stdout="", stderr="decode failed")

    monkeypatch.setattr(subprocess, "run", failing_run)
    with pytest.raises(RuntimeError, match="decode failed"):
        session.transcribe(pcm, language="en")
    assert not seen_wav_paths[-1].exists()


def test_cadence_local_engine_unload_calls_close_before_gc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    class _FakeRuntime:
        def transcribe(self, pcm_16k_mono: bytes, language: str = "en") -> str:
            return f"{language}:{len(pcm_16k_mono)}"

        def close(self) -> None:
            order.append("close")

    monkeypatch.setattr(gc, "collect", lambda: order.append("gc") or 0)
    engine = CadenceLocalEngine(
        model_variant="nano-q3-gguf",
        model_cache_dir=tmp_path,
        language="de",
        weight_loader=lambda model_dir, spec: _FakeRuntime(),
    )
    res = engine.transcribe_pcm(_make_sine_pcm(duration_ms=30))
    assert res.text == "de:960"
    engine.unload()
    assert engine.is_loaded is False
    assert order == ["close", "gc"]

    # Even if close() raises, handle is cleared and gc.collect() still executes.
    order.clear()

    class _ExplodingRuntime:
        def transcribe(self, pcm_16k_mono: bytes, language: str = "en") -> str:
            return "ok"

        def close(self) -> None:
            order.append("close")
            raise OSError("broken pipe")

    engine_err = CadenceLocalEngine(
        model_variant="nano-q3-mlx",
        model_cache_dir=tmp_path,
        weight_loader=lambda model_dir, spec: _ExplodingRuntime(),
    )
    engine_err.load()
    engine_err.unload()
    assert engine_err.is_loaded is False
    assert order == ["close", "gc"]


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
        model_variant="nano-q3-mlx",
        model_cache_dir=tmp_path,
        weight_loader=loader,
        infer_fn=infer,
    )
    pcm = _make_sine_pcm(duration_ms=60)
    wav_path = _write_wav(tmp_path / "test.wav", pcm)

    res = engine.transcribe_file(wav_path)
    assert engine.is_loaded is True
    assert len(loaded_args) == 1
    assert loaded_args[0][0] == tmp_path / "nano-q3-mlx"
    assert loaded_args[0][1].variant == "nano-q3-mlx"
    assert res.text == f"nano-q3-mlx:{len(pcm)}"
    assert res.duration_ms == 60

    engine.unload()
    assert engine.is_loaded is False
    assert len(gc_calls) >= 1


def test_build_engine_manager_forwards_cadence_runtime_settings(tmp_path: Path) -> None:
    mlx_bin = tmp_path / "cadence-engine-host"
    gguf_bin = tmp_path / "cadence-gguf-host"
    settings = Settings(
        backend="cadence_local",
        model_variant="nano-q3-mlx",
        model_cache_dir=tmp_path,
        language="ja",
        cadence_mlx_host_bin=mlx_bin,
        cadence_gguf_host_bin=gguf_bin,
        idle_unload_seconds=0,
    )
    manager = build_engine_manager(settings)
    assert isinstance(manager.engine, CadenceLocalEngine)
    assert manager.engine.spec.variant == "nano-q3-mlx"
    assert manager.engine.model_dir == tmp_path / "nano-q3-mlx"
    assert manager.engine.language == "ja"
    assert manager.engine.mlx_host_bin == mlx_bin
    assert manager.engine.gguf_host_bin == gguf_bin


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
