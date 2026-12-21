"""Typer CLI entrypoint for ``noca-voice``."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

import typer
import uvicorn
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from noca_voice.bridge.approvals import ApprovalLoop
from noca_voice.bridge.barge_in import BargeInHandler, BargeInLoop
from noca_voice.bridge.noca_cli import NocaCLI
from noca_voice.bridge.tts import TTSBackend
from noca_voice.config import Settings, load_settings
from noca_voice.core.engine import build_engine_manager
from noca_voice.devex.doctor import run_doctor
from noca_voice.devex.init import run_init
from noca_voice.devex.service import install_service, uninstall_service
from noca_voice.devex.test_mic import run_test_mic
from noca_voice.sdk import listen_result
from noca_voice.server.http import EventBus, create_app, run_http_server
from noca_voice.server.mcp_server import run_mcp_stdio_server
from noca_voice.types import TranscriptResult, VoiceEventType

app = typer.Typer(
    name="noca-voice",
    no_args_is_help=True,
    help="Operator-host local ASR adapter, daemon, and MCP server for NVIDIA NOCA.",
)
service_app = typer.Typer(
    name="service",
    no_args_is_help=True,
    help="Install or uninstall the background OS daemon (launchd / systemd --user).",
)
app.add_typer(service_app, name="service")

_console = Console()
_VARIANT_HELP = "Model variant: auto, nano-q3-mlx, or nano-q3-gguf."


def _load_cli_settings(
    *,
    host: str | None = None,
    port: int | None = None,
    backend: str | None = None,
    variant: str | None = None,
    barge_in: bool | None = None,
) -> Settings:
    overrides: dict[str, Any] = {}
    if host is not None:
        overrides["host"] = host
    if port is not None:
        overrides["port"] = port
    if backend is not None:
        overrides["backend"] = backend
    if variant is not None:
        overrides["model_variant"] = variant
    if barge_in is not None:
        overrides["barge_in_enabled"] = barge_in
    try:
        return load_settings(**overrides)
    except ValidationError as exc:
        _console.print(f"[red]Invalid configuration:[/red] {exc}")
        raise typer.Exit(code=2) from exc


async def _run_daemon(
    settings: Settings,
    *,
    sandbox: str | None = None,
    task_id: str | None = None,
    cli: NocaCLI | None = None,
    listen_fn: Callable[[str], Awaitable[TranscriptResult]] | None = None,
    barge_in_listen_fn: Callable[[], Awaitable[TranscriptResult]] | None = None,
    server_factory: Callable[[Any, str, int], Any] | None = None,
) -> None:
    event_bus = EventBus()
    event_bus.attach_loop(asyncio.get_running_loop())

    engine_manager = build_engine_manager(
        settings,
        on_unload=lambda: event_bus.emit_threadsafe("model_unloaded", {"reason": "idle"}),
    )
    fastapi_app = create_app(
        settings=settings,
        engine_manager=engine_manager,
        event_bus=event_bus,
    )
    resolved_server_factory = server_factory or (
        lambda app_instance, host, port: uvicorn.Server(
            uvicorn.Config(app_instance, host=host, port=port)
        )
    )
    server = resolved_server_factory(fastapi_app, settings.host, settings.port)

    stop_event = asyncio.Event()
    mic_lock = asyncio.Lock()
    approval_task: asyncio.Task[Any] | None = None
    barge_in_task: asyncio.Task[Any] | None = None

    if sandbox and task_id:
        resolved_cli = cli if cli is not None else NocaCLI()
        tts = TTSBackend(
            enabled=settings.tts_enabled,
            post_tts_cooldown_ms=settings.post_tts_cooldown_ms,
        )

        def _on_event(event: VoiceEventType, data: dict[str, Any]) -> None:
            event_bus.emit_threadsafe(event, data)

        async def _default_approval_listen(_prompt: str) -> TranscriptResult:
            return await asyncio.to_thread(
                listen_result,
                15,
                False,
                settings=settings,
                engine_manager=engine_manager,
            )

        base_approval_listen = listen_fn if listen_fn is not None else _default_approval_listen

        async def _locked_approval_listen(prompt: str) -> TranscriptResult:
            async with mic_lock:
                return await base_approval_listen(prompt)

        loop = ApprovalLoop(
            cli=resolved_cli,
            listen_fn=_locked_approval_listen,
            tts=tts,
            on_event=_on_event,
        )
        approval_task = asyncio.create_task(loop.run(sandbox, task_id, stop_event=stop_event))

        if settings.barge_in_enabled:

            async def _default_barge_in_listen() -> TranscriptResult:
                return await asyncio.to_thread(
                    listen_result,
                    5,
                    False,
                    settings=settings,
                    engine_manager=engine_manager,
                )

            resolved_barge_in_listen = (
                barge_in_listen_fn if barge_in_listen_fn is not None else _default_barge_in_listen
            )
            barge_in_handler = BargeInHandler(resolved_cli, on_event=_on_event)
            barge_in_loop = BargeInLoop(
                barge_in_handler,
                resolved_barge_in_listen,
                mic_lock=mic_lock,
            )
            barge_in_task = asyncio.create_task(
                barge_in_loop.run(sandbox, task_id, stop_event=stop_event)
            )

    try:
        await server.serve()
    finally:
        stop_event.set()
        tasks = [task for task in (approval_task, barge_in_task) if task is not None]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        engine_manager.unload()


@app.command("init")
def init_cmd(
    sandbox: Annotated[
        str | None,
        typer.Option("--sandbox", help="Target NOCA sandbox name (auto-detected if omitted)."),
    ] = None,
    skip_download: Annotated[
        bool,
        typer.Option("--skip-download", help="Skip downloading ASR weights (ensure dir only)."),
    ] = False,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="ASR backend: cadence_local or mock."),
    ] = None,
    variant: Annotated[
        str | None,
        typer.Option("--variant", help=_VARIANT_HELP),
    ] = None,
) -> None:
    """Bootstrap weights, mic check, host MCP registration, sync, skill upload, and check."""
    settings = _load_cli_settings(backend=backend, variant=variant)
    report = asyncio.run(run_init(settings, sandbox=sandbox, skip_download=skip_download))
    for step in report.steps:
        _console.print(f"• {step}")
    if report.mic_ok:
        _console.print(f"[green]Microphone OK:[/green] {report.mic_detail}")
    else:
        _console.print(f"[yellow]Microphone warning:[/yellow] {report.mic_detail}")
    _console.print(
        f"Model path: [cyan]{report.model_path}[/cyan] | "
        f"MCP added={report.mcp_added} synced={report.mcp_synced} "
        f"checked={report.mcp_checked} skill_uploaded={report.skill_uploaded}"
    )


@app.command("serve")
def serve_cmd(
    host: Annotated[
        str | None,
        typer.Option("--host", help="Loopback bind host (127.0.0.1, ::1, or localhost)."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", help="Loopback bind port."),
    ] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="ASR backend: cadence_local or mock."),
    ] = None,
    variant: Annotated[
        str | None,
        typer.Option("--variant", help=_VARIANT_HELP),
    ] = None,
) -> None:
    """Run the OpenAI-compatible loopback HTTP & SSE server."""
    settings = _load_cli_settings(host=host, port=port, backend=backend, variant=variant)
    run_http_server(settings)


@app.command("mcp-serve")
def mcp_serve_cmd(
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="ASR backend: cadence_local or mock."),
    ] = None,
    variant: Annotated[
        str | None,
        typer.Option("--variant", help=_VARIANT_HELP),
    ] = None,
) -> None:
    """Run the host-placed stdio MCP server (exposes voice_listen and voice_confirm)."""
    settings = _load_cli_settings(backend=backend, variant=variant)
    run_mcp_stdio_server(settings)


@app.command("daemon")
def daemon_cmd(
    sandbox: Annotated[
        str | None,
        typer.Option("--sandbox", help="Optional sandbox name for approval polling."),
    ] = None,
    task_id: Annotated[
        str | None,
        typer.Option("--task-id", help="Optional task ID for approval polling."),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option("--host", help="Loopback bind host (127.0.0.1, ::1, or localhost)."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", help="Loopback bind port."),
    ] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="ASR backend: cadence_local or mock."),
    ] = None,
    variant: Annotated[
        str | None,
        typer.Option("--variant", help=_VARIANT_HELP),
    ] = None,
    barge_in: Annotated[
        bool | None,
        typer.Option(
            "--barge-in/--no-barge-in",
            help="Enable or disable live voice barge-in during daemon mode.",
        ),
    ] = None,
) -> None:
    """Run the loopback HTTP/SSE daemon with optional NOCA approval polling and live barge-in."""
    if bool(sandbox) != bool(task_id):
        _console.print("[red]Provide both --sandbox and --task-id together, or neither.[/red]")
        raise typer.Exit(code=2)
    settings = _load_cli_settings(
        host=host,
        port=port,
        backend=backend,
        variant=variant,
        barge_in=barge_in,
    )
    asyncio.run(_run_daemon(settings, sandbox=sandbox, task_id=task_id))


@app.command("test-mic")
def test_mic_cmd(
    duration: Annotated[
        float,
        typer.Option("--duration", help="Recording duration in seconds."),
    ] = 3.0,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="ASR backend: cadence_local or mock."),
    ] = None,
    variant: Annotated[
        str | None,
        typer.Option("--variant", help=_VARIANT_HELP),
    ] = None,
) -> None:
    """Record audio with a live VU bar and print transcript, latency, and RSS."""
    settings = _load_cli_settings(backend=backend, variant=variant)
    run_test_mic(settings, duration_seconds=duration, console=_console)


@app.command("doctor")
def doctor_cmd(
    fix: Annotated[
        bool,
        typer.Option("--fix", help="Auto-repair broken MCP registration and sandbox skill upload."),
    ] = False,
    sandbox: Annotated[
        str | None,
        typer.Option("--sandbox", help="Optional sandbox name for repair checks."),
    ] = None,
    variant: Annotated[
        str | None,
        typer.Option("--variant", help=_VARIANT_HELP),
    ] = None,
) -> None:
    """Check microphone, model cache, noca binary, port 8091, and MCP registration."""
    settings = _load_cli_settings(variant=variant)
    report = asyncio.run(run_doctor(settings, fix=fix, sandbox=sandbox))
    table = Table(title="noca-voice doctor")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    for check in report.checks:
        if check.fixed:
            status = "[cyan]FIXED[/cyan]"
        elif check.ok:
            status = "[green]OK[/green]"
        else:
            status = "[red]FAIL[/red]"
        table.add_row(check.name, status, check.detail)
    _console.print(table)
    if not report.all_ok:
        raise typer.Exit(code=1)


@service_app.command("install")
def service_install_cmd() -> None:
    """Install the user-level launchd plist (macOS) or systemd --user unit (Linux)."""
    try:
        path = install_service()
    except ValueError as exc:
        _console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    _console.print(f"[green]Installed service file:[/green] {path}")


@service_app.command("uninstall")
def service_uninstall_cmd() -> None:
    """Remove the user-level launchd plist (macOS) or systemd --user unit (Linux)."""
    try:
        path, removed = uninstall_service()
    except ValueError as exc:
        _console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if removed:
        _console.print(f"[green]Removed service file:[/green] {path}")
    else:
        _console.print(f"[yellow]No service file found at:[/yellow] {path}")


__all__ = ["app", "service_app"]
