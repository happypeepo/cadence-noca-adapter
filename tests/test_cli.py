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
