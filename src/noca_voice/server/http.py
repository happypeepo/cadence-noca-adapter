"""Loopback-only OpenAI-compatible HTTP and SSE server for noca-voice."""

from __future__ import annotations

import asyncio
import importlib
import math
import tempfile
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from noca_voice.config import Settings, load_settings
from noca_voice.core.audio import AudioDecodeError
from noca_voice.types import EngineManagerLike, TranscriptResult, VoiceEvent, VoiceEventType


class EventBus:
    """In-process pub/sub event bus fanning out :class:`VoiceEvent` items to SSE clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[asyncio.Queue[VoiceEvent]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def subscriber_count(self) -> int:
        """Number of currently attached event subscribers."""
        with self._lock:
            return len(self._subscribers)

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Attach the event loop used by :meth:`emit_threadsafe`."""
        with self._lock:
            self._loop = loop

    def subscribe(self, *, maxsize: int = 1024) -> asyncio.Queue[VoiceEvent]:
        """Register and return a queue receiving published events."""
        queue: asyncio.Queue[VoiceEvent] = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[VoiceEvent]) -> None:
        """Remove a previously registered subscriber queue."""
        with self._lock:
            self._subscribers.discard(queue)

    @asynccontextmanager
    async def subscription(
        self,
        *,
        maxsize: int = 1024,
    ) -> AsyncIterator[asyncio.Queue[VoiceEvent]]:
        """Context manager registering a subscriber queue for the duration of a stream."""
        queue = self.subscribe(maxsize=maxsize)
        try:
            yield queue
        finally:
            self.unsubscribe(queue)

    def _publish_nowait(self, voice_event: VoiceEvent) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        for queue in subscribers:
            try:
                queue.put_nowait(voice_event)
            except asyncio.QueueFull:
                with suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                with suppress(asyncio.QueueFull):
                    queue.put_nowait(voice_event)

    async def emit(
        self,
        event: VoiceEventType,
        data: dict[str, Any] | None = None,
    ) -> VoiceEvent:
        """Publish a structured voice event to all current async subscribers."""
        voice_event = VoiceEvent(event=event, data=dict(data) if data is not None else {})
        self._publish_nowait(voice_event)
        return voice_event

    def emit_threadsafe(
        self,
        event: VoiceEventType,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Schedule an event onto the attached loop; safely no-op when no loop is available."""
        voice_event = VoiceEvent(event=event, data=dict(data) if data is not None else {})
        with self._lock:
            loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._publish_nowait, voice_event)
        except RuntimeError:
            return


class ListenRequest(BaseModel):
    """Parameters for a single-shot microphone listen call via ``POST /v1/listen``."""

    timeout_ms: int = Field(default=15000, ge=100, le=300000)
    silence_ms: int = Field(default=800, ge=100, le=10000)
    normalize: bool = True


def _write_temp_audio(data: bytes, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        return Path(tmp.name)


def create_app(
    settings: Settings | None = None,
    engine_manager: EngineManagerLike | None = None,
    listen_fn: Callable[[ListenRequest], Awaitable[TranscriptResult]] | None = None,
    event_bus: EventBus | None = None,
) -> FastAPI:
    """Create the FastAPI application for the local noca-voice HTTP and SSE daemon."""
    resolved_settings = settings if settings is not None else load_settings()
    resolved_event_bus = event_bus if event_bus is not None else EventBus()
    active_manager: EngineManagerLike | None = engine_manager

    def _resolve_manager() -> EngineManagerLike:
        nonlocal active_manager
        if active_manager is None:
            engine_mod = importlib.import_module("noca_voice.core.engine")
            build_engine_manager = engine_mod.build_engine_manager
            active_manager = cast(
                EngineManagerLike,
                build_engine_manager(
                    resolved_settings,
                    on_unload=lambda: resolved_event_bus.emit_threadsafe(
                        "model_unloaded",
                        {"reason": "idle"},
                    ),
                ),
            )
            app.state.engine_manager = active_manager
        return active_manager

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        resolved_event_bus.attach_loop(asyncio.get_running_loop())
        yield

    app = FastAPI(title="noca-voice", lifespan=lifespan)
    app.state.event_bus = resolved_event_bus
    app.state.settings = resolved_settings
    app.state.engine_manager = active_manager

    @app.get("/health")
    async def health() -> dict[str, Any]:
        manager = active_manager
        return {
            "status": "ok",
            "model_loaded": manager.is_loaded if manager is not None else False,
            "idle_seconds": float(manager.idle_seconds) if manager is not None else 0.0,
            "backend": resolved_settings.backend,
        }

    @app.post("/v1/audio/transcriptions", response_model=None)
    async def transcribe_audio(
        file: Annotated[UploadFile, File(...)],
        model: Annotated[str, Form()] = "cadence-nano",
        language: Annotated[str | None, Form()] = None,
        response_format: Annotated[Literal["json", "text", "verbose_json"], Form()] = "json",
    ) -> dict[str, Any] | PlainTextResponse:
        suffix = Path(file.filename).suffix if file.filename else ""
        tmp_path: Path | None = None
        try:
            payload = await file.read()
            tmp_path = await asyncio.to_thread(_write_temp_audio, payload, suffix)
            manager = _resolve_manager()
            result = await asyncio.to_thread(
                manager.transcribe_file,
                tmp_path,
                normalize=resolved_settings.normalize_dev_terms,
            )
        except AudioDecodeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await file.close()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        await resolved_event_bus.emit(
            "transcript",
            {
                "source": "http_transcription",
                "model": model,
                "text": result.text,
                "duration_ms": result.duration_ms,
                "inference_ms": result.inference_ms,
                "timed_out": result.timed_out,
            },
        )

        if response_format == "text":
            return PlainTextResponse(result.text)
        if response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": language or "en",
                "duration": result.duration_ms / 1000.0,
                "text": result.text,
                "inference_ms": result.inference_ms,
                "timed_out": result.timed_out,
            }
        return {"text": result.text}

    @app.post("/v1/listen", response_model=TranscriptResult)
    async def listen_once(request: ListenRequest) -> TranscriptResult:
        await resolved_event_bus.emit(
            "recording_started",
            {
                "source": "http_listen",
                "timeout_ms": request.timeout_ms,
                "silence_ms": request.silence_ms,
                "normalize": request.normalize,
            },
        )
        if listen_fn is not None:
            result = await listen_fn(request)
        else:
            sdk_mod = importlib.import_module("noca_voice.sdk")
            listen_result = sdk_mod.listen_result

            manager = _resolve_manager()
            timeout_seconds = max(1, math.ceil(request.timeout_ms / 1000.0))
            result = cast(
                TranscriptResult,
                await asyncio.to_thread(
                    listen_result,
                    timeout_seconds,
                    request.normalize,
                    silence_ms=request.silence_ms,
                    settings=resolved_settings,
                    engine_manager=manager,
                ),
            )

        await resolved_event_bus.emit(
            "transcript",
            {
                "source": "http_listen",
                "text": result.text,
                "duration_ms": result.duration_ms,
                "inference_ms": result.inference_ms,
                "timed_out": result.timed_out,
            },
        )
        return result

    @app.get("/v1/events")
    async def stream_events(
        request: Request,
        max_events: Annotated[int | None, Query(ge=1)] = None,
    ) -> StreamingResponse:
        resolved_event_bus.attach_loop(asyncio.get_running_loop())

        async def event_generator() -> AsyncIterator[str]:
            sent = 0
            async with resolved_event_bus.subscription() as queue:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        voice_event = await asyncio.wait_for(queue.get(), timeout=1.0)
                    except TimeoutError:
                        continue
                    yield f"event: {voice_event.event}\ndata: {voice_event.model_dump_json()}\n\n"
                    sent += 1
                    if max_events is not None and sent >= max_events:
                        break

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def run_http_server(settings: Settings | None = None) -> None:
    """Resolve loopback-validated settings and run the HTTP/SSE server with Uvicorn."""
    resolved = settings if settings is not None else load_settings()
    validated = Settings.model_validate(resolved.model_dump())
    uvicorn.run(create_app(settings=validated), host=validated.host, port=validated.port)


__all__ = [
    "EventBus",
    "ListenRequest",
    "create_app",
    "run_http_server",
]
