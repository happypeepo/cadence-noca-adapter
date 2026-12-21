"""Stage 2 integration tests for CLI wiring, top-level exports, and mock end-to-end HTTP."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from typer.testing import CliRunner

import noca_voice
from noca_voice import ConfirmResult, Settings, TranscriptResult, confirm, listen
from noca_voice.cli import app
from noca_voice.devex.doctor import CheckResult, DoctorReport
from noca_voice.server import EventBus, create_app, create_mcp_server

runner = CliRunner()


def _make_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def test_top_level_exports() -> None:
    assert callable(listen)
    assert callable(confirm)
    assert noca_voice.listen is listen
    assert noca_voice.confirm is confirm
    assert noca_voice.Settings is Settings
    assert noca_voice.TranscriptResult is TranscriptResult
    assert noca_voice.ConfirmResult is ConfirmResult
    assert callable(create_app)
    assert callable(create_mcp_server)
    assert EventBus is not None


def test_cli_help_lists_all_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("init", "serve", "mcp-serve", "daemon", "test-mic", "doctor", "service"):
        assert cmd in result.stdout


def test_cli_service_install_and_uninstall(tmp_path: Path) -> None:
    target = tmp_path / "com.noca-voice.daemon.plist"
    with patch("noca_voice.cli.install_service", return_value=target) as mock_install:
        res_install = runner.invoke(app, ["service", "install"])
    assert res_install.exit_code == 0
    mock_install.assert_called_once()
    assert str(target) in res_install.stdout.replace("\n", "")

    with patch("noca_voice.cli.uninstall_service", return_value=(target, True)) as mock_uninstall:
        res_uninstall = runner.invoke(app, ["service", "uninstall"])
    assert res_uninstall.exit_code == 0
    mock_uninstall.assert_called_once()
    assert str(target) in res_uninstall.stdout.replace("\n", "")


def test_cli_doctor_exit_codes() -> None:
    ok_report = DoctorReport(checks=[CheckResult(name="mic", ok=True, detail="ready")])
    with patch("noca_voice.cli.run_doctor", new=AsyncMock(return_value=ok_report)):
        res_ok = runner.invoke(app, ["doctor"])
    assert res_ok.exit_code == 0
    assert "OK" in res_ok.stdout

    fail_report = DoctorReport(checks=[CheckResult(name="mcp", ok=False, detail="missing")])
    with patch("noca_voice.cli.run_doctor", new=AsyncMock(return_value=fail_report)):
        res_fail = runner.invoke(app, ["doctor"])
    assert res_fail.exit_code == 1
    assert "FAIL" in res_fail.stdout


def test_cli_rejects_non_loopback_host() -> None:
    res = runner.invoke(app, ["serve", "--host", "0.0.0.0"])
    assert res.exit_code == 2


def test_cli_daemon_requires_sandbox_and_task_id_together() -> None:
    res = runner.invoke(app, ["daemon", "--sandbox", "cua-1"])
    assert res.exit_code == 2


@pytest.mark.asyncio
async def test_create_app_default_mock_backend_end_to_end() -> None:
    settings = Settings(backend="mock", idle_unload_seconds=0, normalize_dev_terms=True)
    fastapi_app = create_app(settings=settings)
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8091") as client:
        health_before = await client.get("/health")
        assert health_before.status_code == 200
        assert health_before.json()["backend"] == "mock"
        assert health_before.json()["model_loaded"] is False

        resp = await client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", _make_wav_bytes(), "audio/wav")},
            data={"model": "cadence-nano", "response_format": "json"},
        )
        assert resp.status_code == 200
        assert isinstance(resp.json()["text"], str)

        health_after = await client.get("/health")
        assert health_after.status_code == 200
        assert health_after.json()["model_loaded"] is False


@pytest.mark.parametrize("variant", ["nano-q3-mlx", "nano-q3-gguf"])
def test_cli_variant_accepted_across_commands(variant: str) -> None:
    with patch("noca_voice.cli.run_http_server") as mock_serve:
        res_serve = runner.invoke(app, ["serve", "--variant", variant])
    assert res_serve.exit_code == 0
    assert mock_serve.call_args.args[0].model_variant == variant

    with patch("noca_voice.cli.run_mcp_stdio_server") as mock_mcp:
        res_mcp = runner.invoke(app, ["mcp-serve", "--variant", variant])
    assert res_mcp.exit_code == 0
    assert mock_mcp.call_args.args[0].model_variant == variant

    with patch("noca_voice.cli.run_test_mic") as mock_mic:
        res_mic = runner.invoke(app, ["test-mic", "--variant", variant])
    assert res_mic.exit_code == 0
    assert mock_mic.call_args.args[0].model_variant == variant

    ok_report = DoctorReport(checks=[CheckResult(name="mic", ok=True, detail="ready")])
    with patch("noca_voice.cli.run_doctor", new=AsyncMock(return_value=ok_report)) as mock_doc:
        res_doc = runner.invoke(app, ["doctor", "--variant", variant])
    assert res_doc.exit_code == 0
    assert mock_doc.call_args.args[0].model_variant == variant

    with patch("noca_voice.cli.run_init", new=AsyncMock()) as mock_init:
        mock_init.return_value.steps = []
        mock_init.return_value.mic_ok = True
        mock_init.return_value.mic_detail = "ok"
        mock_init.return_value.model_path = Path("/tmp/model")
        mock_init.return_value.mcp_added = True
        mock_init.return_value.mcp_synced = True
        mock_init.return_value.mcp_checked = True
        mock_init.return_value.skill_uploaded = True
        res_init = runner.invoke(app, ["init", "--variant", variant])
    assert res_init.exit_code == 0
    assert mock_init.call_args.args[0].model_variant == variant

    with patch("noca_voice.cli._run_daemon", new=AsyncMock()) as mock_daemon:
        res_daemon = runner.invoke(app, ["daemon", "--variant", variant])
    assert res_daemon.exit_code == 0
    assert mock_daemon.call_args.args[0].model_variant == variant


@pytest.mark.parametrize("subcmd", ["init", "serve", "mcp-serve", "daemon", "test-mic", "doctor"])
def test_cli_rejects_invalid_variant(subcmd: str) -> None:
    res = runner.invoke(app, [subcmd, "--variant", "nano-q2-mlx"])
    assert res.exit_code == 2


def test_cli_daemon_barge_in_flag() -> None:
    with patch("noca_voice.cli._run_daemon", new=AsyncMock()) as mock_daemon:
        res_off = runner.invoke(app, ["daemon", "--no-barge-in"])
    assert res_off.exit_code == 0
    assert mock_daemon.call_args.args[0].barge_in_enabled is False

    with patch("noca_voice.cli._run_daemon", new=AsyncMock()) as mock_daemon_on:
        res_on = runner.invoke(app, ["daemon", "--barge-in"])
    assert res_on.exit_code == 0
    assert mock_daemon_on.call_args.args[0].barge_in_enabled is True


@pytest.mark.asyncio
async def test_run_daemon_runs_approval_and_barge_in_on_shared_event_bus() -> None:
    import asyncio
    import json
    from collections.abc import Sequence
    from typing import Any

    from noca_voice.bridge.noca_cli import CommandResult, NocaCLI
    from noca_voice.cli import _run_daemon

    class _DaemonRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[str, ...]] = []
            self._pending_served = False

        async def run(
            self,
            argv: Sequence[str],
            *,
            timeout: float | None = None,
        ) -> CommandResult:
            cmd = tuple(str(part) for part in argv)
            self.calls.append(cmd)
            if cmd[:3] == ("noca", "task", "status"):
                if not self._pending_served:
                    self._pending_served = True
                    payload: dict[str, Any] = {
                        "state": "awaiting_feedback",
                        "pending_feedback": [
                            {
                                "request_id": "req-1",
                                "tool_name": "run_shell",
                                "arguments": {"cmd": "echo ok"},
                            }
                        ],
                    }
                else:
                    payload = {"state": "running"}
                return CommandResult(
                    command=cmd,
                    returncode=0,
                    stdout=json.dumps(payload),
                    stderr="",
                )
            return CommandResult(
                command=cmd,
                returncode=0,
                stdout=json.dumps({"ok": True}),
                stderr="",
            )

    fake_runner = _DaemonRunner()
    fake_cli = NocaCLI(runner=fake_runner)

    active_mic = 0
    max_active_mic = 0
    approval_done = asyncio.Event()
    barge_in_waiting = asyncio.Event()
    never_set = asyncio.Event()
    barge_in_cancelled = False
    barge_in_calls = 0

    async def _approval_listen(_prompt: str) -> TranscriptResult:
        nonlocal active_mic, max_active_mic
        active_mic += 1
        max_active_mic = max(max_active_mic, active_mic)
        try:
            await asyncio.sleep(0.01)
            return TranscriptResult(text="approve", duration_ms=300, inference_ms=10)
        finally:
            active_mic -= 1
            approval_done.set()

    async def _barge_in_listen() -> TranscriptResult:
        nonlocal active_mic, max_active_mic, barge_in_calls, barge_in_cancelled
        active_mic += 1
        max_active_mic = max(max_active_mic, active_mic)
        barge_in_calls += 1
        try:
            if barge_in_calls == 1:
                await asyncio.sleep(0.01)
                return TranscriptResult(text="pause", duration_ms=200, inference_ms=10)
            if not approval_done.is_set():
                return TranscriptResult(text="", duration_ms=100, inference_ms=5)
            barge_in_waiting.set()
            await never_set.wait()
            return TranscriptResult(text="", duration_ms=100, inference_ms=5)
        except asyncio.CancelledError:
            barge_in_cancelled = True
            raise
        finally:
            active_mic -= 1

    captured_events: list[str] = []

    class _FakeServer:
        def __init__(self, fastapi_app: Any) -> None:
            self._app = fastapi_app

        async def serve(self) -> None:
            bus: EventBus = self._app.state.event_bus
            async with bus.subscription() as queue:
                required = {"approval_requested", "approval_resolved", "barge_in"}
                while not (required.issubset(captured_events) and barge_in_waiting.is_set()):
                    if required.issubset(captured_events):
                        await asyncio.wait_for(barge_in_waiting.wait(), timeout=2.0)
                    else:
                        event = await asyncio.wait_for(queue.get(), timeout=2.0)
                        captured_events.append(event.event)

    settings = Settings(
        backend="mock",
        tts_enabled=False,
        post_tts_cooldown_ms=0,
        barge_in_enabled=True,
        idle_unload_seconds=0,
    )
    await _run_daemon(
        settings,
        sandbox="box-1",
        task_id="task-9",
        cli=fake_cli,
        listen_fn=_approval_listen,
        barge_in_listen_fn=_barge_in_listen,
        server_factory=lambda fastapi_app, _host, _port: _FakeServer(fastapi_app),
    )

    assert {"approval_requested", "approval_resolved", "barge_in"}.issubset(captured_events)
    assert max_active_mic == 1
    assert barge_in_cancelled is True
    assert any(cmd[:3] == ("noca", "task", "respond") for cmd in fake_runner.calls)
    assert any(cmd[:3] == ("noca", "task", "pause") for cmd in fake_runner.calls)


@pytest.mark.asyncio
async def test_run_daemon_skips_barge_in_when_disabled() -> None:
    import asyncio
    import json
    from collections.abc import Sequence

    from noca_voice.bridge.noca_cli import CommandResult, NocaCLI
    from noca_voice.cli import _run_daemon

    class _DoneRunner:
        async def run(
            self,
            argv: Sequence[str],
            *,
            timeout: float | None = None,
        ) -> CommandResult:
            return CommandResult(
                command=tuple(str(part) for part in argv),
                returncode=0,
                stdout=json.dumps({"state": "completed"}),
                stderr="",
            )

    barge_in_called = False

    async def _barge_in_listen() -> TranscriptResult:
        nonlocal barge_in_called
        barge_in_called = True
        return TranscriptResult(text="stop", duration_ms=100, inference_ms=5)

    class _InstantServer:
        async def serve(self) -> None:
            await asyncio.sleep(0.02)

    settings = Settings(backend="mock", tts_enabled=False, barge_in_enabled=False)
    await _run_daemon(
        settings,
        sandbox="box-1",
        task_id="task-10",
        cli=NocaCLI(runner=_DoneRunner()),
        barge_in_listen_fn=_barge_in_listen,
        server_factory=lambda _app, _host, _port: _InstantServer(),
    )

    assert barge_in_called is False
