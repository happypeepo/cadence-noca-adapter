"""Tests for the loopback OpenAI-compatible HTTP and SSE server."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from noca_voice.config import Settings
from noca_voice.server import http as http_mod
from noca_voice.server.http import EventBus, ListenRequest, create_app, run_http_server
from noca_voice.types import TranscriptResult, VoiceEvent, VoiceEventType


class FakeEngineManager:
    """Minimal fake implementing EngineManagerLike for isolated HTTP tests."""

    def __init__(
        self,
        *,
        is_loaded: bool = True,
        idle_seconds: float = 12.5,
        text: str = "hello noca",
        duration_ms: int = 1500,
        inference_ms: int = 42,
        timed_out: bool = False,
    ) -> None:
        self._is_loaded = is_loaded
        self._idle_seconds = idle_seconds
        self._result = TranscriptResult(
            text=text,
            duration_ms=duration_ms,
            inference_ms=inference_ms,
            timed_out=timed_out,
        )
        self.calls: list[dict[str, Any]] = []
        self.seen_paths: list[Path] = []
        self.seen_suffixes: list[str] = []
        self.seen_payloads: list[bytes] = []
        self.unload_count = 0

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def idle_seconds(self) -> float:
        return self._idle_seconds

    def transcribe_pcm(self, pcm_16k_mono: bytes, *, normalize: bool = False) -> TranscriptResult:
        self.calls.append({"method": "pcm", "size": len(pcm_16k_mono), "normalize": normalize})
        return self._result

    def transcribe_file(self, path: Path, *, normalize: bool = False) -> TranscriptResult:
        self.seen_paths.append(path)
        self.seen_suffixes.append(path.suffix)
        self.seen_payloads.append(path.read_bytes())
        self.calls.append({"method": "file", "path": path, "normalize": normalize})
        return self._result

    def unload(self) -> None:
        self.unload_count += 1
        self._is_loaded = False


def _parse_sse_blocks(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data_raw = line.removeprefix("data: ")
        events.append((event_name, json.loads(data_raw)))
    return events


async def _wait_for_subscribers(bus: EventBus, expected: int = 1, timeout_s: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while bus.subscriber_count < expected:
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(f"Timed out waiting for {expected} SSE subscriber(s)")
        await asyncio.sleep(0.01)


async def test_health_with_fake_manager() -> None:
    settings = Settings(backend="mock", host="127.0.0.1", port=8091)
    manager = FakeEngineManager(is_loaded=True, idle_seconds=7.25)
    app = create_app(settings=settings, engine_manager=manager)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "idle_seconds": 7.25,
        "backend": "mock",
    }
    assert isinstance(app.state.event_bus, EventBus)
    assert app.state.settings == settings


async def test_health_without_engine_manager_does_not_load() -> None:
    settings = Settings(backend="cadence_local")
    app = create_app(settings=settings)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": False,
        "idle_seconds": 0.0,
        "backend": "cadence_local",
    }


async def test_transcriptions_json_format_and_cleanup() -> None:
    settings = Settings(backend="mock", normalize_dev_terms=True)
    manager = FakeEngineManager(text="run noca --verbose")
    bus = EventBus()
    queue = bus.subscribe()
    app = create_app(settings=settings, engine_manager=manager, event_bus=bus)

    audio_bytes = b"RIFFfakewavdata"
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        response = await client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", audio_bytes, "audio/wav")},
            data={"model": "cadence-nano", "response_format": "json"},
        )

    assert response.status_code == 200
    assert response.json() == {"text": "run noca --verbose"}
    assert manager.seen_suffixes == [".wav"]
    assert manager.seen_payloads == [audio_bytes]
    assert manager.calls[0]["normalize"] is True
    assert not manager.seen_paths[0].exists()

    emitted = queue.get_nowait()
    assert emitted.event == "transcript"
    assert emitted.data["text"] == "run noca --verbose"
    assert emitted.data["model"] == "cadence-nano"
    bus.unsubscribe(queue)


async def test_transcriptions_text_format() -> None:
    settings = Settings(backend="mock", normalize_dev_terms=False)
    manager = FakeEngineManager(text="plain transcript output")
    app = create_app(settings=settings, engine_manager=manager)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        response = await client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.flac", b"flac-bytes", "audio/flac")},
            data={"response_format": "text"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "plain transcript output"
    assert manager.seen_suffixes == [".flac"]
    assert manager.calls[0]["normalize"] is False
    assert not manager.seen_paths[0].exists()


async def test_transcriptions_verbose_json_openai_schema() -> None:
    settings = Settings(backend="mock")
    manager = FakeEngineManager(
        text="deploy /tmp/app",
        duration_ms=2340,
        inference_ms=85,
        timed_out=False,
    )
    app = create_app(settings=settings, engine_manager=manager)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        response = await client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", b"wav", "audio/wav")},
            data={"language": "fr", "response_format": "verbose_json"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "task": "transcribe",
        "language": "fr",
        "duration": 2.34,
        "text": "deploy /tmp/app",
        "inference_ms": 85,
        "timed_out": False,
    }


async def test_transcriptions_verbose_json_defaults_language_to_en() -> None:
    manager = FakeEngineManager(text="ok", duration_ms=1000, inference_ms=10, timed_out=True)
    app = create_app(settings=Settings(backend="mock"), engine_manager=manager)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        response = await client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", b"wav", "audio/wav")},
            data={"response_format": "verbose_json"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["language"] == "en"
    assert body["duration"] == 1.0
    assert body["timed_out"] is True


@pytest.mark.parametrize("payload", [b"junk", b"", b"RIFF\x00\x00\x00\x00WAVEfmt "])
async def test_transcriptions_malformed_wav_returns_400_and_cleans_up(payload: bytes) -> None:
    from noca_voice.core.engine import EngineManager, MockASREngine

    created: list[Path] = []
    real_write = http_mod._write_temp_audio

    def _spy(data: bytes, suffix: str) -> Path:
        created.append(real_write(data, suffix))
        return created[-1]

    app = create_app(
        settings=Settings(backend="mock"),
        engine_manager=EngineManager(MockASREngine(), idle_unload_seconds=0),
    )
    transport = httpx.ASGITransport(app=app)
    with patch.object(http_mod, "_write_temp_audio", _spy):
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as c:
            response = await c.post(
                "/v1/audio/transcriptions", files={"file": ("bad.wav", payload, "audio/wav")}
            )

    assert response.status_code == 400
    assert "WAV" in response.json()["detail"]
    assert created and not created[0].exists()


async def test_transcriptions_invalid_response_format_returns_422() -> None:
    manager = FakeEngineManager()
    app = create_app(settings=Settings(backend="mock"), engine_manager=manager)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        response = await client.post(
            "/v1/audio/transcriptions",
            files={"file": ("bad.wav", b"wav", "audio/wav")},
            data={"response_format": "srt"},
        )

    assert response.status_code == 422
    assert manager.calls == []


async def test_listen_emits_recording_started_and_transcript() -> None:
    seen_requests: list[ListenRequest] = []
    bus = EventBus()
    queue = bus.subscribe()

    async def fake_listen(req: ListenRequest) -> TranscriptResult:
        seen_requests.append(req)
        return TranscriptResult(text="approve", duration_ms=650, inference_ms=28, timed_out=False)

    app = create_app(
        settings=Settings(backend="mock"),
        engine_manager=FakeEngineManager(),
        listen_fn=fake_listen,
        event_bus=bus,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        response = await client.post(
            "/v1/listen",
            json={"timeout_ms": 5000, "silence_ms": 600, "normalize": False},
        )

    assert response.status_code == 200
    assert response.json() == {
        "text": "approve",
        "duration_ms": 650,
        "inference_ms": 28,
        "timed_out": False,
    }
    assert seen_requests == [ListenRequest(timeout_ms=5000, silence_ms=600, normalize=False)]

    first = queue.get_nowait()
    second = queue.get_nowait()
    assert first.event == "recording_started"
    assert first.data["timeout_ms"] == 5000
    assert first.data["silence_ms"] == 600
    assert first.data["normalize"] is False
    assert second.event == "transcript"
    assert second.data["text"] == "approve"
    bus.unsubscribe(queue)


async def test_sse_stream_with_max_events_and_threadsafe_events() -> None:
    bus = EventBus()
    app = create_app(
        settings=Settings(backend="mock"),
        engine_manager=FakeEngineManager(),
        event_bus=bus,
    )

    event_types: list[VoiceEventType] = [
        "wake",
        "approval_requested",
        "approval_resolved",
        "barge_in",
        "model_unloaded",
    ]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        stream_task = asyncio.create_task(client.get(f"/v1/events?max_events={len(event_types)}"))
        await _wait_for_subscribers(bus, expected=1)

        def emit_from_thread() -> None:
            for idx, event_type in enumerate(event_types):
                bus.emit_threadsafe(event_type, {"index": idx})

        thread = threading.Thread(target=emit_from_thread)
        thread.start()
        thread.join(timeout=2.0)
        assert not thread.is_alive()

        response = await asyncio.wait_for(stream_task, timeout=3.0)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    parsed = _parse_sse_blocks(response.text)
    assert len(parsed) == len(event_types)

    for idx, (event_name, payload) in enumerate(parsed):
        expected_type = event_types[idx]
        assert event_name == expected_type
        assert payload["event"] == expected_type
        assert payload["data"] == {"index": idx}
        assert isinstance(payload["timestamp"], float)
        VoiceEvent.model_validate(payload)


def test_event_bus_emit_threadsafe_noop_without_loop() -> None:
    bus = EventBus()
    bus.emit_threadsafe("model_unloaded", {"reason": "idle"})
    bus.emit_threadsafe("wake")


async def test_event_bus_emit_threadsafe_closed_loop_is_noop() -> None:
    bus = EventBus()
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    bus.attach_loop(closed_loop)
    bus.emit_threadsafe("barge_in", {"source": "tts"})


def test_run_http_server_uses_loopback_settings() -> None:
    settings = Settings(host="127.0.0.1", port=9099, backend="mock")
    with patch("noca_voice.server.http.uvicorn.run") as mock_run:
        run_http_server(settings=settings)

    mock_run.assert_called_once()
    _, kwargs = mock_run.call_args
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == 9099


def test_run_http_server_rejects_mutated_non_loopback_host() -> None:
    settings = Settings(host="127.0.0.1", port=8091, backend="mock")
    settings.host = "0.0.0.0"
    with (
        patch("noca_voice.server.http.uvicorn.run") as mock_run,
        pytest.raises(ValidationError),
    ):
        run_http_server(settings=settings)
    mock_run.assert_not_called()
