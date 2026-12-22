"""Mocked unit tests for NocaCLI, AsyncioSubprocessRunner, and BargeInHandler."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from noca_voice.bridge import (
    AsyncioSubprocessRunner,
    BargeInHandler,
    CommandResult,
    NocaCLI,
    NocaCLIError,
    NocaNotFoundError,
    classify_barge_in,
)
from noca_voice.types import VoiceEventType


class FakeRunner:
    """In-memory SubprocessRunner that records argv tuples and serves scripted results."""

    def __init__(self, responses: list[CommandResult]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[tuple[str, ...], float | None]] = []

    async def run(self, argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        cmd = tuple(str(part) for part in argv)
        self.calls.append((cmd, timeout))
        assert self.responses, f"Unexpected command: {cmd}"
        return self.responses.pop(0)


def _ok(stdout: Any, *, command: tuple[str, ...] = ("noca",)) -> CommandResult:
    text = stdout if isinstance(stdout, str) else json.dumps(stdout)
    return CommandResult(command=command, returncode=0, stdout=text, stderr="")


async def test_noca_cli_version() -> None:
    runner = FakeRunner(
        [
            _ok(
                "noca 0.0.1 (commit: 9f8e5467dd15b950cb00017c225e88d0e4275787, "
                "built: 2026-12-16T19:55:22Z)\n"
            )
        ]
    )
    cli = NocaCLI(runner=runner)
    assert await cli.version() == (
        "noca 0.0.1 (commit: 9f8e5467dd15b950cb00017c225e88d0e4275787, built: 2026-12-16T19:55:22Z)"
    )
    assert runner.calls == [(("noca", "version"), None)]


@pytest.mark.parametrize(
    "payload",
    [
        [
            {
                "name": "dev-box",
                "state": "running",
                "interface": "cli",
                "linked_vm": "vm-1",
                "active_task_id": "task-7",
            }
        ],
        {
            "sandboxes": [
                {
                    "id": "dev-box",
                    "status": "running",
                    "interface": "cli",
                    "vm": "vm-1",
                    "task_id": "task-7",
                }
            ]
        },
    ],
)
async def test_sandbox_list_variants(payload: Any) -> None:
    runner = FakeRunner([_ok(payload)])
    cli = NocaCLI(runner=runner)
    sandboxes = await cli.sandbox_list()
    assert runner.calls == [(("noca", "sandbox", "list", "--output", "json"), None)]
    assert len(sandboxes) == 1
    assert sandboxes[0].name == "dev-box"
    assert sandboxes[0].state == "running"
    assert sandboxes[0].interface == "cli"
    assert sandboxes[0].linked_vm == "vm-1"
    assert sandboxes[0].active_task_id == "task-7"


async def test_sandbox_list_real_fixture() -> None:
    raw = (Path(__file__).parent / "fixtures" / "noca_sandbox_list.json").read_text(
        encoding="utf-8"
    )
    runner = FakeRunner([_ok(raw)])
    cli = NocaCLI(runner=runner)
    sandboxes = await cli.sandbox_list()
    assert runner.calls == [(("noca", "sandbox", "list", "--output", "json"), None)]
    assert len(sandboxes) == 1
    assert sandboxes[0].name == "cadence-voice"
    assert sandboxes[0].state == "ready"
    assert sandboxes[0].interface == "regular"
    assert sandboxes[0].linked_vm is None
    assert sandboxes[0].active_task_id is None


async def test_task_status_real_awaiting_feedback_fixture() -> None:
    raw = (Path(__file__).parent / "fixtures" / "noca_task_status_awaiting.json").read_text(
        encoding="utf-8"
    )
    data = json.loads(raw)
    answered = json.loads(raw)["requests"][0] | {"id": "request-old", "status": "answered"}
    question = {"id": "request-q", "status": "pending", "payload": {"question": "Which dir?"}}
    data["requests"] += [answered, question]
    cli = NocaCLI(runner=FakeRunner([_ok(json.dumps(data))]))

    status = await cli.task_status("cadence-voice", "p6-approve-1")

    assert status.state == "awaiting_feedback"
    assert len(status.pending_feedback) == 1  # answered + free-text-only requests skipped
    fb = status.pending_feedback[0]
    assert fb.request_id == "request-c332a625185148aaaf5623ffcf3b2317"
    assert fb.tool_name == "terminal"
    assert fb.arguments == {"command": "run", "content": "uname -a"}
    assert fb.prompt == "Approve or deny these tool calls before continuing."


async def test_task_status_multiple_approvals_in_one_request() -> None:
    payload = {
        "state": "awaiting_feedback",
        "requests": [
            {
                "id": "r1",
                "status": "pending",
                "payload": {
                    "approvals": [
                        {"tool": "terminal", "args": {"content": "ls"}},
                        {"tool": "files", "args": {"path": "/tmp"}},
                    ]
                },
            }
        ],
    }
    cli = NocaCLI(runner=FakeRunner([_ok(payload)]))
    [fb] = (await cli.task_status("box", "t1")).pending_feedback
    assert fb.tool_name == "terminal, files"
    assert fb.arguments == {
        "calls": [
            {"tool": "terminal", "args": {"content": "ls"}},
            {"tool": "files", "args": {"path": "/tmp"}},
        ]
    }


async def test_task_commands_accept_real_plain_text_output() -> None:
    cli = NocaCLI(
        runner=FakeRunner(
            [
                _ok("Started harness task t1 in sandbox box"),
                _ok("Responded"),
                _ok("Starting"),
                _ok("Stopped"),
            ]
        )
    )
    assert (await cli.task_start("box", "t1", "q"))["ok"] is True
    assert (await cli.task_respond("box", "t1", "r1", decision="approve")) == {
        "ok": True,
        "output": "Responded",
    }
    assert (await cli.task_pause("box", "t1"))["ok"] is True
    assert (await cli.task_stop("box", "t1"))["ok"] is True


async def test_sandbox_list_prefers_state_over_status() -> None:
    payload = {
        "sandboxes": [{"id": "s1", "name": "s1", "state": "ready", "status": "pending"}],
        "bindings": [],
    }
    runner = FakeRunner([_ok(payload)])
    cli = NocaCLI(runner=runner)
    sandboxes = await cli.sandbox_list()
    assert sandboxes[0].state == "ready"


async def test_sandbox_list_malformed_raises() -> None:
    runner = FakeRunner([_ok({"unexpected": []}), _ok(["not-a-dict"]), _ok([{"state": "running"}])])
    cli = NocaCLI(runner=runner)
    for _ in range(3):
        with pytest.raises(NocaCLIError):
            await cli.sandbox_list()


async def test_task_lifecycle_argv_construction() -> None:
    runner = FakeRunner(
        [
            _ok({"started": True}),
            _ok({"stopped": True}),
            _ok({"paused": True}),
            _ok({"ok": True}),
            _ok({"ok": True}),
        ]
    )
    cli = NocaCLI(binary="/opt/bin/noca", runner=runner)

    assert await cli.task_start("box", "t1", "run tests", approve_tools=True) == {"started": True}
    assert await cli.task_stop("box", "t1") == {"stopped": True}
    assert await cli.task_pause("box", "t1") == {"paused": True}
    assert await cli.task_respond("box", "t1", "req-1", decision="approve") == {"ok": True}
    assert await cli.task_respond("box", "t1", "req-2", message="use pytest -q") == {"ok": True}

    assert [cmd for cmd, _ in runner.calls] == [
        (
            "/opt/bin/noca",
            "task",
            "start",
            "box",
            "--task-id",
            "t1",
            "--query",
            "run tests",
            "--approve-tools",
            "--output",
            "json",
        ),
        (
            "/opt/bin/noca",
            "task",
            "stop",
            "box",
            "--task-id",
            "t1",
            "--output",
            "json",
        ),
        (
            "/opt/bin/noca",
            "task",
            "pause",
            "box",
            "--task-id",
            "t1",
            "--output",
            "json",
        ),
        (
            "/opt/bin/noca",
            "task",
            "respond",
            "box",
            "--task-id",
            "t1",
            "--request-id",
            "req-1",
            "--decision",
            "approve",
            "--output",
            "json",
        ),
        (
            "/opt/bin/noca",
            "task",
            "respond",
            "box",
            "--task-id",
            "t1",
            "--request-id",
            "req-2",
            "--message",
            "use pytest -q",
            "--output",
            "json",
        ),
    ]


async def test_task_start_defaults_and_respond_validation() -> None:
    runner = FakeRunner([_ok({"started": True})])
    cli = NocaCLI(runner=runner)

    await cli.task_start("box", "t1")
    assert runner.calls[0][0] == (
        "noca",
        "task",
        "start",
        "box",
        "--task-id",
        "t1",
        "--output",
        "json",
    )

    with pytest.raises(ValueError, match="Exactly one"):
        await cli.task_respond("box", "t1", "req-1")
    with pytest.raises(ValueError, match="Exactly one"):
        await cli.task_respond("box", "t1", "req-1", decision="deny", message="nope")


@pytest.mark.parametrize(
    ("payload", "expected_state", "expected_tool", "expected_args", "expected_prompt"),
    [
        (
            {
                "state": "awaiting_feedback",
                "pending_feedback": [
                    {
                        "request_id": "r1",
                        "tool_name": "shell_exec",
                        "arguments": {"cmd": "rm -rf /tmp/x"},
                        "state_id": "s1",
                        "prompt": "Allow delete?",
                    }
                ],
            },
            "awaiting_feedback",
            "shell_exec",
            {"cmd": "rm -rf /tmp/x"},
            "Allow delete?",
        ),
        (
            {
                "status": "AWAITING_FEEDBACK",
                "pending_approvals": [
                    {
                        "id": "r1",
                        "tool": "write_file",
                        "args": '{"path": "/tmp/a"}',
                        "state_id": "s1",
                        "message": "Write file?",
                    }
                ],
            },
            "awaiting_feedback",
            "write_file",
            {"path": "/tmp/a"},
            "Write file?",
        ),
        (
            {
                "state": "awaiting_feedback",
                "feedback_requests": [
                    {"request_id": "r1", "tool": "git_push", "args": {"remote": "origin"}}
                ],
            },
            "awaiting_feedback",
            "git_push",
            {"remote": "origin"},
            None,
        ),
        (
            {
                "state": "awaiting_feedback",
                "pending_request": {"request_id": "r1", "tool_name": "curl", "arguments": {}},
            },
            "awaiting_feedback",
            "curl",
            {},
            None,
        ),
        (
            {
                "state": "awaiting_feedback",
                "approval_request": {"request_id": "r1", "tool_name": "pip_install"},
                "pending_feedback": [{"request_id": "r1", "tool_name": "pip_install"}],
            },
            "awaiting_feedback",
            "pip_install",
            {},
            None,
        ),
    ],
)
async def test_task_status_pending_feedback_shapes(
    payload: dict[str, Any],
    expected_state: str,
    expected_tool: str,
    expected_args: dict[str, Any],
    expected_prompt: str | None,
) -> None:
    runner = FakeRunner([_ok(payload)])
    cli = NocaCLI(runner=runner)

    status = await cli.task_status("box", "task-42")
    assert runner.calls == [
        (
            (
                "noca",
                "task",
                "status",
                "box",
                "--task-id",
                "task-42",
                "--output",
                "json",
            ),
            None,
        )
    ]
    assert status.task_id == "task-42"
    assert status.state == expected_state
    assert len(status.pending_feedback) == 1
    fb = status.pending_feedback[0]
    assert fb.request_id == "r1"
    assert fb.tool_name == expected_tool
    assert fb.arguments == expected_args
    assert fb.prompt == expected_prompt


async def test_mcp_and_sandbox_argv_separator_ordering() -> None:
    runner = FakeRunner(
        [
            _ok({"registered": True}),
            _ok({"healthy": True}),
            _ok({"synced": True}),
            _ok({"uploaded": True}),
        ]
    )
    cli = NocaCLI(runner=runner)

    await cli.mcp_add(
        "voice-ingress",
        command="noca-voice",
        args=("mcp-serve",),
        summary="Voice ingress MCP server",
        execution_host="host",
        replace=True,
    )
    await cli.mcp_check("voice-ingress", sandbox="dev-box", timeout=45)
    await cli.sandbox_mcp_sync("dev-box")
    await cli.sandbox_skill_upload("dev-box", Path("/skills/noca-voice-ingress"))

    mcp_add_argv = runner.calls[0][0]
    sep_idx = mcp_add_argv.index("--")
    assert "--command" in mcp_add_argv[:sep_idx]
    assert mcp_add_argv[mcp_add_argv.index("--command") + 1] == "noca-voice"
    assert "--summary" in mcp_add_argv[:sep_idx]
    assert "--execution-host" in mcp_add_argv[:sep_idx]
    assert "--replace" in mcp_add_argv[:sep_idx]
    assert "--output" in mcp_add_argv[:sep_idx]
    assert "json" in mcp_add_argv[:sep_idx]
    assert mcp_add_argv[sep_idx + 1 :] == ("mcp-serve",)

    assert runner.calls[1] == (
        (
            "noca",
            "mcp",
            "check",
            "voice-ingress",
            "--timeout",
            "45",
            "--sandbox",
            "dev-box",
            "--output",
            "json",
        ),
        50.0,
    )
    assert runner.calls[2][0] == ("noca", "sandbox", "mcp", "sync", "dev-box", "--output", "json")
    assert runner.calls[3][0] == (
        "noca",
        "sandbox",
        "skill",
        "upload",
        "dev-box",
        "/skills/noca-voice-ingress",
        "--output",
        "json",
    )


async def test_mcp_add_and_sync_accept_plain_text_stdout() -> None:
    add_text = (
        'MCP server "voice-ingress" registered. '
        "Run noca sandbox mcp sync <target> for an existing sandbox.\n"
    )
    sync_text = "local MCP policy and discovery synchronized for cadence-voice\n"
    runner = FakeRunner([_ok(add_text), _ok(sync_text)])
    cli = NocaCLI(runner=runner)

    add_res = await cli.mcp_add(
        "voice-ingress",
        command="/Users/alice/.local/bin/noca-voice",
        args=("mcp-serve",),
        summary="Voice ingress",
        execution_host="host",
        replace=True,
    )
    sync_res = await cli.sandbox_mcp_sync("cadence-voice")
    assert add_res["ok"] is True
    assert "registered" in add_res["output"]
    assert sync_res["ok"] is True
    assert "synchronized" in sync_res["output"]


async def test_skill_upload_duplicate_is_idempotent() -> None:
    dup_stderr = (
        "Error: Upload destination already exists: /app/skills/noca-voice-ingress; "
        "choose a different destination or skill name (no files transferred)\n"
    )
    runner = FakeRunner(
        [
            CommandResult(
                command=(
                    "noca",
                    "sandbox",
                    "skill",
                    "upload",
                    "cadence-voice",
                    "/skills/noca-voice-ingress",
                    "--output",
                    "json",
                ),
                returncode=1,
                stdout="",
                stderr=dup_stderr,
            ),
            CommandResult(
                command=(
                    "noca",
                    "sandbox",
                    "skill",
                    "upload",
                    "cadence-voice",
                    "/skills/other",
                    "--output",
                    "json",
                ),
                returncode=1,
                stdout="",
                stderr="Error: permission denied\n",
            ),
        ]
    )
    cli = NocaCLI(runner=runner)

    res = await cli.sandbox_skill_upload("cadence-voice", Path("/skills/noca-voice-ingress"))
    assert res["ok"] is True
    assert res["already_exists"] is True
    assert "Upload destination already exists" in res["detail"]

    with pytest.raises(NocaCLIError, match="permission denied"):
        await cli.sandbox_skill_upload("cadence-voice", Path("/skills/other"))


async def test_cli_error_handling() -> None:
    runner = FakeRunner(
        [
            CommandResult(command=("noca", "task", "stop"), returncode=2, stdout="", stderr="boom"),
            CommandResult(
                command=("noca", "task", "status", "cadence-voice", "--task-id", "nope"),
                returncode=1,
                stdout="",
                stderr="Error: noca-agent: task_not_found: task_not_found\n",
            ),
            CommandResult(
                command=("noca", "task", "start", "cadence-voice", "--task-id", "t1"),
                returncode=0,
                stdout="",
                stderr="Error: sandbox cadence-voice is not linked to a VM\n",
            ),
            _ok("{not json"),
            _ok(""),
            _ok(["not-a-dict"]),
        ]
    )
    cli = NocaCLI(runner=runner)

    with pytest.raises(NocaCLIError) as exc_info:
        await cli.task_stop("box", "t1")
    assert exc_info.value.returncode == 2
    assert exc_info.value.stderr == "boom"

    with pytest.raises(NocaCLIError, match="task_not_found") as exc_info2:
        await cli.task_status("cadence-voice", "nope")
    assert exc_info2.value.returncode == 1
    assert "invalid JSON" not in str(exc_info2.value)

    with pytest.raises(NocaCLIError, match="not linked to a VM"):
        await cli.task_start("cadence-voice", "t1")

    with pytest.raises(NocaCLIError, match="invalid JSON"):
        await cli.task_status("box", "t1")

    with pytest.raises(NocaCLIError, match="empty stdout"):
        await cli.task_status("box", "t1")

    with pytest.raises(NocaCLIError, match="Expected JSON object"):
        await cli.task_status("box", "t1")


async def test_asyncio_subprocess_runner_exec_only_and_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = AsyncioSubprocessRunner()

    with pytest.raises(NocaNotFoundError):
        await runner.run(["noca-definitely-nonexistent-binary-xyz", "--version"])

    # Verify shell metacharacters are passed literally via argv, never interpreted by a shell.
    payload = "$HOME; echo injected"
    res = await runner.run([sys.executable, "-c", "import sys; print(sys.argv[1])", payload])
    assert res.returncode == 0
    assert res.stdout.strip() == payload

    called_exec: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class _FakeProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b'{"ok": true}', b""

    async def _fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        called_exec.append((args, kwargs))
        return _FakeProc()

    async def _forbidden_shell(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("create_subprocess_shell must never be called")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(asyncio, "create_subprocess_shell", _forbidden_shell)

    cli = NocaCLI(binary="noca", runner=runner)
    assert await cli.task_pause("box", "t1") == {"ok": True}
    assert len(called_exec) == 1
    assert "shell" not in called_exec[0][1]
    assert called_exec[0][0] == (
        "noca",
        "task",
        "pause",
        "box",
        "--task-id",
        "t1",
        "--output",
        "json",
    )


async def test_asyncio_subprocess_runner_timeout() -> None:
    runner = AsyncioSubprocessRunner()
    with pytest.raises(NocaCLIError, match="timed out"):
        await runner.run([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.05)


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        ("stop", "stop"),
        ("  Stop! ", "stop"),
        ("ABORT.", "stop"),
        ("halt", "stop"),
        ("pause", "pause"),
        ("Hold!", "pause"),
        ("please stop the server", "none"),
        ("don't pause now", "none"),
        ("stop maybe", "none"),
        ("", "none"),
    ],
)
def test_classify_barge_in_strict(transcript: str, expected: str) -> None:
    assert classify_barge_in(transcript) == expected


async def test_barge_in_handler_actions_and_events() -> None:
    runner = FakeRunner([_ok({"stopped": True}), _ok({"paused": True})])
    cli = NocaCLI(runner=runner)
    events: list[tuple[VoiceEventType, dict[str, Any]]] = []
    handler = BargeInHandler(cli, on_event=lambda ev, data: events.append((ev, data)))

    assert await handler.handle_transcript("box", "t1", "please stop now") == "none"
    assert runner.calls == []
    assert events == []

    assert await handler.handle_transcript("box", "t1", "Stop!") == "stop"
    assert await handler.handle_transcript("box", "t1", "pause") == "pause"

    assert [cmd for cmd, _ in runner.calls] == [
        ("noca", "task", "stop", "box", "--task-id", "t1", "--output", "json"),
        ("noca", "task", "pause", "box", "--task-id", "t1", "--output", "json"),
    ]
    assert [ev for ev, _ in events] == ["barge_in", "barge_in"]
    assert events[0][1]["action"] == "stop"
    assert events[1][1]["action"] == "pause"
