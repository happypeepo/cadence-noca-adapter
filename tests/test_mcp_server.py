"""Tests for the host-placed mcp>=2 MCPServer and bundled NOCA Agent Skill."""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml
from mcp.types import CallToolResult

from noca_voice.config import Settings
from noca_voice.server.mcp_server import create_mcp_server, run_mcp_stdio_server
from noca_voice.types import TranscriptResult

SKILL_PATH = Path(__file__).resolve().parents[1] / "skills" / "noca-voice-ingress" / "SKILL.md"
_REQUIRED_BM25_KEYWORDS = (
    "voice",
    "microphone",
    "spoken confirmation",
    "speech-to-text",
    "human approval",
    "operator host",
    "voice_listen",
    "voice_confirm",
)
_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _extract_result(raw: Any) -> CallToolResult:
    assert isinstance(raw, CallToolResult)
    assert raw.is_error is False
    return raw


async def test_server_exposes_only_two_tools() -> None:
    server = create_mcp_server(settings=Settings(backend="mock"))
    tools = await server.list_tools()
    names = {tool.name for tool in tools}
    assert len(tools) == 2
    assert names == {"voice_listen", "voice_confirm"}
    for tool in tools:
        assert tool.description
        assert isinstance(tool.input_schema, dict)


async def test_voice_listen_returns_transcript_and_uses_stderr_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, int]] = []

    async def fake_listen(prompt: str, timeout_seconds: int) -> TranscriptResult:
        calls.append((prompt, timeout_seconds))
        return TranscriptResult(
            text="check sandbox status",
            duration_ms=1400,
            inference_ms=65,
            timed_out=False,
        )

    server = create_mcp_server(settings=Settings(backend="mock"), listen_fn=fake_listen)
    result = _extract_result(
        await server.call_tool(
            "voice_listen",
            {"prompt": "What should I run next?", "timeout_seconds": 12},
        )
    )

    assert calls == [("What should I run next?", 12)]
    assert result.structured_content == {
        "text": "check sandbox status",
        "duration_ms": 1400,
        "inference_ms": 65,
        "timed_out": False,
    }
    assert result.content
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "What should I run next?" in captured.err


@pytest.mark.parametrize(
    ("transcript", "timed_out", "expected_decision"),
    [
        ("approve", False, "approve"),
        ("confirm", False, "approve"),
        ("yes", False, "approve"),
        ("  Approve! ", False, "approve"),
        ("deny", False, "deny"),
        ("reject", False, "deny"),
        ("no", False, "deny"),
        ("cancel", False, "deny"),
        ("maybe", False, "ambiguous"),
        ("sure", False, "ambiguous"),
        ("do not approve", False, "ambiguous"),
        ("", False, "ambiguous"),
        ("approve", True, "timeout"),
        ("", True, "timeout"),
    ],
)
async def test_voice_confirm_strict_fail_closed_and_stderr_only(
    capsys: pytest.CaptureFixture[str],
    transcript: str,
    timed_out: bool,
    expected_decision: str,
) -> None:
    calls: list[tuple[str, int]] = []

    async def fake_listen(prompt: str, timeout_seconds: int) -> TranscriptResult:
        calls.append((prompt, timeout_seconds))
        return TranscriptResult(
            text=transcript,
            duration_ms=800,
            inference_ms=42,
            timed_out=timed_out,
        )

    server = create_mcp_server(settings=Settings(backend="mock"), listen_fn=fake_listen)
    result = _extract_result(
        await server.call_tool(
            "voice_confirm",
            {"action_summary": "delete temp build cache", "timeout_seconds": 10},
        )
    )

    assert calls == [("delete temp build cache", 10)]
    assert result.structured_content == {
        "decision": expected_decision,
        "raw_transcript": transcript,
    }
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "delete temp build cache" in captured.err
    for keyword in ("approve", "confirm", "yes", "deny", "reject", "no", "cancel"):
        assert keyword in captured.err


async def test_lazy_sdk_fallback_normalization_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recorded_calls: list[dict[str, Any]] = []

    def fake_listen_result(
        *,
        timeout_seconds: int,
        normalize: bool,
        settings: Settings,
    ) -> TranscriptResult:
        recorded_calls.append(
            {
                "timeout_seconds": timeout_seconds,
                "normalize": normalize,
                "settings": settings,
            }
        )
        return TranscriptResult(
            text="approve",
            duration_ms=500,
            inference_ms=25,
            timed_out=False,
        )

    fake_sdk = types.ModuleType("noca_voice.sdk")
    fake_sdk.listen_result = fake_listen_result  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "noca_voice.sdk", fake_sdk)

    settings = Settings(backend="mock", normalize_dev_terms=True)
    server = create_mcp_server(settings=settings, listen_fn=None)

    listen_res = _extract_result(
        await server.call_tool("voice_listen", {"prompt": "say command", "timeout_seconds": 7})
    )
    confirm_res = _extract_result(
        await server.call_tool(
            "voice_confirm",
            {"action_summary": "deploy release", "timeout_seconds": 9},
        )
    )

    assert listen_res.structured_content is not None
    assert listen_res.structured_content["text"] == "approve"
    assert confirm_res.structured_content == {
        "decision": "approve",
        "raw_transcript": "approve",
    }
    assert recorded_calls == [
        {"timeout_seconds": 7, "normalize": True, "settings": settings},
        {"timeout_seconds": 9, "normalize": False, "settings": settings},
    ]
    assert capsys.readouterr().out == ""


def test_run_mcp_stdio_server_uses_stdio_transport(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen_transports: list[str] = []

    def fake_run(self: Any, transport: str = "stdio", **kwargs: Any) -> None:
        seen_transports.append(transport)

    from mcp.server.mcpserver import MCPServer

    monkeypatch.setattr(MCPServer, "run", fake_run)
    run_mcp_stdio_server(settings=Settings(backend="mock"))

    assert seen_transports == ["stdio"]
    assert capsys.readouterr().out == ""


def test_skill_frontmatter_and_verification_section() -> None:
    raw = SKILL_PATH.read_text(encoding="utf-8")
    assert raw.startswith("---\n")
    parts = raw.split("---", 2)
    assert len(parts) == 3

    frontmatter = yaml.safe_load(parts[1])
    assert isinstance(frontmatter, dict)
    name = frontmatter["name"]
    description = frontmatter["description"]

    assert name == "noca-voice-ingress"
    assert name == SKILL_PATH.parent.name
    assert len(name) <= 64
    assert _SKILL_NAME_RE.match(name)

    assert isinstance(description, str)
    assert 0 < len(description) <= 1024
    lowered_description = description.lower()
    for keyword in _REQUIRED_BM25_KEYWORDS:
        assert keyword in lowered_description, f"Missing BM25 keyword: {keyword}"

    body = parts[2]
    assert "## Verification" in body
    verification_section = body.split("## Verification", 1)[1]
    assert "voice_confirm" in verification_section
    assert 'decision == "approve"' in verification_section
