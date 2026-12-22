"""Wire-compatible local 3-bit Cadence ASR runtimes (MLX host, mlx-audio, GGUF host, CLI)."""

from __future__ import annotations

import contextlib
import gc
import importlib
import importlib.util
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from noca_voice.core.audio import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH_BYTES
from noca_voice.types import ModelSpec

MAX_HEADER_BYTES = 1024 * 1024  # 1 MiB
DEFAULT_STARTUP_TIMEOUT_S = 30.0
DEFAULT_REQUEST_TIMEOUT_S = 60.0
_MAX_STDERR_LINES = 50
_MAX_STDERR_CHARS = 500
_RECV_CHUNK_BYTES = 65536
_HEADER_LEN_STRUCT = struct.Struct(">I")

CADENCE_MLX_HOST_ENV = "NOCA_VOICE_CADENCE_MLX_HOST"
CADENCE_GGUF_HOST_ENV = "NOCA_VOICE_CADENCE_GGUF_HOST"
TRANSCRIBE_BIN_ENV = "NOCA_VOICE_TRANSCRIBE_BIN"
DEFAULT_BIN_DIR = Path("~/.cache/noca-voice/bin")
MACOS_CADENCE_APP_MLX_HOST = Path("/Applications/Cadence.app/Contents/MacOS/cadence-engine-host")


@runtime_checkable
class RuntimeSession(Protocol):
    """Protocol implemented by active local Cadence ASR runtime sessions."""

    def transcribe(self, pcm_16k_mono: bytes, language: str = "en") -> str: ...

    def close(self) -> None: ...


def send_cadence_msg(
    sock: socket.socket,
    header: dict[str, Any],
    payload: bytes = b"",
) -> None:
    """Send a framed Cadence host protocol message over ``sock``.

    Wire format: 4-byte big-endian uint32 header length, UTF-8 JSON header
    (with ``payload_bytes`` always set), and raw payload bytes.
    """
    wire_header = dict(header)
    wire_header["payload_bytes"] = len(payload)
    raw_header = json.dumps(wire_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw_header) > MAX_HEADER_BYTES:
        raise ValueError(
            f"Cadence header size {len(raw_header)} exceeds maximum of {MAX_HEADER_BYTES} bytes"
        )
    sock.sendall(_HEADER_LEN_STRUCT.pack(len(raw_header)) + raw_header)
    if payload:
        sock.sendall(payload)


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    """Read exactly ``size`` bytes from ``sock`` or raise ``ConnectionError``."""
    if size == 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(min(remaining, _RECV_CHUNK_BYTES))
        if not chunk:
            raise ConnectionError(
                f"Cadence host connection closed after reading {size - remaining} of {size} bytes"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_cadence_msg(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    """Receive and validate a framed Cadence host protocol message from ``sock``."""
    length_prefix = _recv_exact(sock, _HEADER_LEN_STRUCT.size)
    (header_len,) = _HEADER_LEN_STRUCT.unpack(length_prefix)
    if header_len <= 0 or header_len > MAX_HEADER_BYTES:
        raise ValueError(
            f"Invalid Cadence header size {header_len}; expected 1..{MAX_HEADER_BYTES} bytes"
        )
    raw_header = _recv_exact(sock, header_len)
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed Cadence JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("Cadence header must be a JSON object")

    payload_bytes = header.get("payload_bytes", 0)
    if isinstance(payload_bytes, bool) or not isinstance(payload_bytes, int) or payload_bytes < 0:
        raise ValueError(f"Invalid Cadence payload_bytes field: {payload_bytes!r}")
    payload = _recv_exact(sock, payload_bytes) if payload_bytes > 0 else b""
    return header, payload


def _trim_to_sample_width(pcm_16k_mono: bytes) -> bytes:
    usable = len(pcm_16k_mono) - (len(pcm_16k_mono) % SAMPLE_WIDTH_BYTES)
    return pcm_16k_mono[:usable]


def _pcm16_to_float32_array(pcm_16k_mono: bytes) -> npt.NDArray[np.float32]:
    trimmed = _trim_to_sample_width(pcm_16k_mono)
    if not trimmed:
        return np.empty(0, dtype="<f4")
    samples = np.frombuffer(trimmed, dtype="<i2").astype("<f4", copy=False)
    normalized = samples / np.float32(32768.0)
    clipped: npt.NDArray[np.float32] = np.clip(
        normalized,
        np.float32(-1.0),
        np.float32(1.0),
    ).astype("<f4", copy=False)
    return clipped


def pcm16_to_float32_le(pcm_16k_mono: bytes) -> bytes:
    """Convert 16 kHz int16 mono PCM bytes to little-endian float32 in ``[-1.0, 1.0]``."""
    return _pcm16_to_float32_array(pcm_16k_mono).tobytes()


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _find_binary(
    override: Path | None,
    env_var: str,
    binary_name: str,
    extra_paths: tuple[Path, ...] = (),
) -> Path | None:
    if override is not None:
        candidate = override.expanduser()
        if _is_executable_file(candidate):
            return candidate
    env_val = os.environ.get(env_var)
    if env_val:
        candidate = Path(env_val).expanduser()
        if _is_executable_file(candidate):
            return candidate
    found = shutil.which(binary_name)
    if found:
        return Path(found)
    cache_candidate = DEFAULT_BIN_DIR.expanduser() / binary_name
    if _is_executable_file(cache_candidate):
        return cache_candidate
    for extra in extra_paths:
        if _is_executable_file(extra):
            return extra
    return None


def find_cadence_mlx_host(override: Path | None = None) -> Path | None:
    """Locate ``cadence-engine-host`` for ``nano-q3-mlx`` inference."""
    return _find_binary(
        override,
        CADENCE_MLX_HOST_ENV,
        "cadence-engine-host",
        extra_paths=(MACOS_CADENCE_APP_MLX_HOST,),
    )


def find_cadence_gguf_host(override: Path | None = None) -> Path | None:
    """Locate ``cadence-gguf-host`` for ``nano-q3-gguf`` inference."""
    return _find_binary(override, CADENCE_GGUF_HOST_ENV, "cadence-gguf-host")


def find_transcribe_cli(override: Path | None = None) -> Path | None:
    """Locate the patched ``transcribe`` CLI fallback for ``nano-q3-gguf``."""
    return _find_binary(override, TRANSCRIBE_BIN_ENV, "transcribe")


def _mlx_audio_available() -> bool:
    try:
        return importlib.util.find_spec("mlx_audio") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def detect_available_runtime(
    spec: ModelSpec,
    *,
    mlx_host_bin: Path | None = None,
    gguf_host_bin: Path | None = None,
) -> tuple[bool, str]:
    """Check whether a local runtime is available for ``spec`` without importing MLX."""
    if spec.variant == "nano-q3-mlx":
        host = find_cadence_mlx_host(mlx_host_bin)
        if host is not None:
            return True, f"cadence-engine-host ({host})"
        if _mlx_audio_available():
            return True, "mlx-audio (in-process MLX runtime)"
        return (
            False,
            "No MLX runtime found for nano-q3-mlx. Install `noca-voice[mlx]` on Apple Silicon "
            "or install `cadence-engine-host` (set NOCA_VOICE_CADENCE_MLX_HOST or place in "
            "~/.cache/noca-voice/bin/).",
        )

    host = find_cadence_gguf_host(gguf_host_bin)
    if host is not None:
        return True, f"cadence-gguf-host ({host})"
    cli = find_transcribe_cli()
    if cli is not None:
        return True, f"transcribe CLI ({cli})"
    return (
        False,
        "No GGUF runtime found for nano-q3-gguf. Install `cadence-gguf-host` "
        "(set NOCA_VOICE_CADENCE_GGUF_HOST or place in ~/.cache/noca-voice/bin/) or install "
        "the patched `transcribe` CLI (set NOCA_VOICE_TRANSCRIBE_BIN).",
    )


def _allocate_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class CadenceHostSession:
    """Subprocess session speaking the framed Cadence host protocol over Unix socket or TCP."""

    def __init__(
        self,
        executable: Path,
        model_path: Path,
        engine_id: str,
        *,
        startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        use_tcp: bool | None = None,
    ) -> None:
        self._executable = Path(executable)
        self._model_path = Path(model_path)
        self._engine_id = engine_id
        self._startup_timeout_s = startup_timeout_s
        self._request_timeout_s = request_timeout_s
        self._use_tcp = (os.name == "nt") if use_tcp is None else use_tcp

        self._lock = threading.Lock()
        self._closed = False
        self._sock: socket.socket | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._stderr_lock = threading.Lock()
        self._stderr_lines: list[str] = []

        try:
            self._start()
        except Exception:
            self.close()
            raise

    def _record_stderr(self, line: str) -> None:
        text = line.rstrip()
        if not text:
            return
        with self._stderr_lock:
            self._stderr_lines.append(text)
            if len(self._stderr_lines) > _MAX_STDERR_LINES:
                del self._stderr_lines[:-_MAX_STDERR_LINES]

    def _format_stderr(self) -> str:
        with self._stderr_lock:
            joined = " | ".join(self._stderr_lines).strip()
        if not joined:
            return "no stderr output"
        if len(joined) > _MAX_STDERR_CHARS:
            return joined[-_MAX_STDERR_CHARS:]
        return joined

    def _start(self) -> None:
        if self._use_tcp:
            port = _allocate_loopback_port()
            socket_addr = f"127.0.0.1:{port}"
            family: int = socket.AF_INET
            connect_addr: str | tuple[str, int] = ("127.0.0.1", port)
        else:
            tmpdir = tempfile.TemporaryDirectory(prefix="noca-cad-")
            self._tmpdir = tmpdir
            sock_path = Path(tmpdir.name) / "cadence.sock"
            socket_addr = str(sock_path)
            family = socket.AF_UNIX
            connect_addr = socket_addr

        argv = [
            str(self._executable),
            "--socket",
            socket_addr,
            "--engine-id",
            self._engine_id,
            "--model",
            str(self._model_path),
        ]
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._proc = proc

        ready_event = threading.Event()
        stdout_eof = threading.Event()

        def _drain_stderr() -> None:
            pipe = proc.stderr
            if pipe is None:
                return
            for line in pipe:
                self._record_stderr(line)

        def _watch_stdout() -> None:
            pipe = proc.stdout
            if pipe is None:
                stdout_eof.set()
                return
            try:
                for line in pipe:
                    if line.strip() == "READY":
                        ready_event.set()
                        return
            finally:
                stdout_eof.set()

        stderr_thread = threading.Thread(
            target=_drain_stderr,
            name="cadence-host-stderr",
            daemon=True,
        )
        stdout_thread = threading.Thread(
            target=_watch_stdout,
            name="cadence-host-stdout",
            daemon=True,
        )
        stderr_thread.start()
        stdout_thread.start()

        deadline = time.monotonic() + self._startup_timeout_s
        while not ready_event.is_set():
            rc = proc.poll()
            if rc is not None:
                stderr_thread.join(timeout=0.2)
                raise RuntimeError(
                    f"Cadence host exited early with code {rc}: {self._format_stderr()}"
                )
            if stdout_eof.is_set() and not ready_event.is_set():
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.2)
                stderr_thread.join(timeout=0.2)
                raise RuntimeError(
                    f"Cadence host closed stdout before READY (exit={proc.poll()}): "
                    f"{self._format_stderr()}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stderr_thread.join(timeout=0.2)
                raise RuntimeError(
                    f"Cadence host did not report READY within {self._startup_timeout_s:.1f}s: "
                    f"{self._format_stderr()}"
                )
            ready_event.wait(timeout=min(0.05, remaining))

        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.settimeout(self._request_timeout_s)
        try:
            sock.connect(connect_addr)
        except OSError:
            sock.close()
            raise
        self._sock = sock

    def transcribe(self, pcm_16k_mono: bytes, language: str = "en") -> str:
        """Send normalized float32 PCM to the host subprocess and return cleaned transcript."""
        with self._lock:
            if self._closed or self._sock is None:
                raise RuntimeError("CadenceHostSession is closed")
            payload = pcm16_to_float32_le(pcm_16k_mono)
            send_cadence_msg(self._sock, {"op": "transcribe", "language": language}, payload)
            header, _ = recv_cadence_msg(self._sock)

        if not header.get("ok"):
            err = header.get("error") or header.get("message") or "unknown error"
            if isinstance(err, dict):  # real host: {"error": {"message": ..., "type": ...}}
                err = err.get("message") or err
            raise RuntimeError(f"Cadence host transcribe failed: {err}")
        transcript = header.get("transcript")
        if not isinstance(transcript, dict) or not isinstance(transcript.get("text"), str):
            raise RuntimeError(f"Malformed Cadence host reply missing transcript.text: {header!r}")
        return str(transcript["text"]).strip()

    def close(self) -> None:
        """Idempotently shut down the host subprocess, socket, and temporary directory."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sock = self._sock
            self._sock = None
            proc = self._proc
            self._proc = None
            tmpdir = self._tmpdir
            self._tmpdir = None

            if sock is not None:
                with contextlib.suppress(OSError, ValueError):
                    sock.settimeout(1.0)
                    send_cadence_msg(sock, {"op": "shutdown"})
                    recv_cadence_msg(sock)
                with contextlib.suppress(OSError):
                    sock.close()

            if proc is not None:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            with contextlib.suppress(subprocess.TimeoutExpired):
                                proc.wait(timeout=2.0)
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        with contextlib.suppress(OSError, ValueError):
                            pipe.close()

            if tmpdir is not None:
                with contextlib.suppress(OSError):
                    tmpdir.cleanup()


def _set_mlx_cache_limit(mx: Any, limit_bytes: int) -> None:
    fn = getattr(mx, "set_cache_limit", None)
    if callable(fn):
        fn(limit_bytes)
        return
    metal = getattr(mx, "metal", None)
    metal_fn = getattr(metal, "set_cache_limit", None) if metal is not None else None
    if callable(metal_fn):
        metal_fn(limit_bytes)


def _clear_mlx_cache(mx: Any) -> None:
    fn = getattr(mx, "clear_cache", None)
    if callable(fn):
        fn()
        return
    metal = getattr(mx, "metal", None)
    metal_fn = getattr(metal, "clear_cache", None) if metal is not None else None
    if callable(metal_fn):
        metal_fn()


class MLXAudioSession:
    """In-process ``mlx-audio`` session for ``nano-q3-mlx`` on Apple Silicon."""

    def __init__(
        self,
        model_dir: Path,
        *,
        cache_limit_mb: int | None = 12,
        mx_module: Any | None = None,
        stt_module: Any | None = None,
    ) -> None:
        self._model_dir = Path(model_dir)
        self._mx: Any = mx_module if mx_module is not None else importlib.import_module("mlx.core")
        stt: Any = (
            stt_module if stt_module is not None else importlib.import_module("mlx_audio.stt")
        )
        if cache_limit_mb is not None:
            _set_mlx_cache_limit(self._mx, cache_limit_mb * 1024 * 1024)
        self._model: Any = stt.load(str(self._model_dir))
        self._lock = threading.Lock()
        self._closed = False

    def transcribe(self, pcm_16k_mono: bytes, language: str = "en") -> str:
        """Transcribe int16 PCM via ``mlx-audio`` using clean transcript mode when supported."""
        with self._lock:
            if self._closed or self._model is None:
                raise RuntimeError("MLXAudioSession is closed")
            audio = _pcm16_to_float32_array(pcm_16k_mono)
            try:
                out = self._model.generate(audio, language=language, transcript_mode="clean")
            except TypeError:
                out = self._model.generate(audio, language=language)
        text = getattr(out, "text", out)
        return str(text).strip()

    def close(self) -> None:
        """Release the loaded model, clear the MLX buffer cache, and run ``gc.collect()``."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._model = None
            mx = self._mx
            self._mx = None
        if mx is not None:
            _clear_mlx_cache(mx)
        gc.collect()


class TranscribeCLISession:
    """Subprocess fallback session invoking the patched ``transcribe`` GGUF CLI."""

    def __init__(
        self,
        executable: Path,
        model_path: Path,
        *,
        timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    ) -> None:
        self._executable = Path(executable)
        self._model_path = Path(model_path)
        self._timeout_s = timeout_s

    def transcribe(self, pcm_16k_mono: bytes, language: str = "en") -> str:
        """Write a temporary 16 kHz mono WAV and invoke ``transcribe`` via argv list."""
        with tempfile.NamedTemporaryFile(prefix="noca-voice-", suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)
        try:
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(SAMPLE_WIDTH_BYTES)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(_trim_to_sample_width(pcm_16k_mono))
            completed = subprocess.run(
                [
                    str(self._executable),
                    "-m",
                    str(self._model_path),
                    "-f",
                    str(wav_path),
                    "-l",
                    language,
                ],
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
            )
        finally:
            wav_path.unlink(missing_ok=True)

        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "no output"
            raise RuntimeError(f"transcribe CLI exited with code {completed.returncode}: {detail}")
        return completed.stdout.strip()

    def close(self) -> None:
        """No persistent resources to release for the CLI fallback."""


def load_cadence_runtime(
    model_dir: Path,
    spec: ModelSpec,
    *,
    language: str = "en",
    mlx_host_bin: Path | None = None,
    gguf_host_bin: Path | None = None,
) -> RuntimeSession:
    """Validate local model files and launch the best available 3-bit Cadence runtime."""
    del language
    resolved_dir = Path(model_dir)
    primary_path = resolved_dir / spec.filename

    missing: list[str] = []
    if not primary_path.is_file():
        missing.append(spec.filename)
    for filename in spec.supporting_files:
        if not (resolved_dir / filename).is_file():
            missing.append(filename)
    if missing:
        missing_str = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing model file(s) for {spec.variant} in {resolved_dir}: {missing_str}. "
            "Run `noca-voice init` to download and verify them."
        )

    if spec.variant == "nano-q3-mlx":
        host = find_cadence_mlx_host(mlx_host_bin)
        if host is not None:
            return CadenceHostSession(host, resolved_dir, spec.variant)
        if _mlx_audio_available():
            return MLXAudioSession(resolved_dir, cache_limit_mb=spec.cache_limit_mb)
        raise RuntimeError(
            "No MLX runtime available for nano-q3-mlx. Install `noca-voice[mlx]` on Apple "
            "Silicon or install `cadence-engine-host` (set NOCA_VOICE_CADENCE_MLX_HOST or "
            "place in ~/.cache/noca-voice/bin/)."
        )

    host = find_cadence_gguf_host(gguf_host_bin)
    if host is not None:
        return CadenceHostSession(host, primary_path, spec.variant)
    cli = find_transcribe_cli()
    if cli is not None:
        return TranscribeCLISession(cli, primary_path)
    raise RuntimeError(
        "No GGUF runtime available for nano-q3-gguf. Install `cadence-gguf-host` "
        "(set NOCA_VOICE_CADENCE_GGUF_HOST or place in ~/.cache/noca-voice/bin/) or install "
        "the patched `transcribe` CLI (set NOCA_VOICE_TRANSCRIBE_BIN)."
    )


__all__ = [
    "CADENCE_GGUF_HOST_ENV",
    "CADENCE_MLX_HOST_ENV",
    "DEFAULT_BIN_DIR",
    "DEFAULT_REQUEST_TIMEOUT_S",
    "DEFAULT_STARTUP_TIMEOUT_S",
    "MACOS_CADENCE_APP_MLX_HOST",
    "MAX_HEADER_BYTES",
    "TRANSCRIBE_BIN_ENV",
    "CadenceHostSession",
    "MLXAudioSession",
    "RuntimeSession",
    "TranscribeCLISession",
    "detect_available_runtime",
    "find_cadence_gguf_host",
    "find_cadence_mlx_host",
    "find_transcribe_cli",
    "load_cadence_runtime",
    "pcm16_to_float32_le",
    "recv_cadence_msg",
    "send_cadence_msg",
]
