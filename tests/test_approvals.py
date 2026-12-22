"""Tests for TTSBackend cooldown ordering and fail-closed ApprovalLoop."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from collections.abc import Sequence
from typing import Any

import pytest

from noca_voice.bridge import (
    ApprovalLoop,
    BargeInHandler,
    BargeInLoop,
    CommandResult,
    NocaCLI,
    PendingFeedback,
    TTSBackend,
    format_approval_prompt,
)
from noca_voice.types import TranscriptResult, VoiceEventType


class FakeRunner:
    """In-memory SubprocessRunner for driving ApprovalLoop polls and responses."""

    def __init__(self, responses: list[CommandResult]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, ...]] = []

    async def run(self, argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        cmd = tuple(str(part) for part in argv)
        self.calls.append(cmd)
        assert self.responses, f"Unexpected command: {cmd}"
        return self.responses.pop(0)


def _json_result(payload: dict[str, Any]) -> CommandResult:
    return CommandResult(command=("noca",), returncode=0, stdout=json.dumps(payload), stderr="")


def _text_result(stdout: str) -> CommandResult:
    """Real NOCA 0.0.1 prints plain text for start/respond/pause/stop even with --output json."""
    return CommandResult(command=("noca",), returncode=0, stdout=stdout, stderr="")


RESPONDED = _text_result("Responded")
RESUMED = _text_result("Started harness task t1 in sandbox box")


def _tr(text: str, *, timed_out: bool = False) -> TranscriptResult:
    return TranscriptResult(text=text, duration_ms=600, inference_ms=25, timed_out=timed_out)


def test_format_approval_prompt_includes_tool_args_and_state_id() -> None:
    fb = PendingFeedback(
        request_id="req-9",
        tool_name="run_shell",
        arguments={"b": 2, "a": "echo hi"},
        state_id="st-42",
    )
    prompt = format_approval_prompt(fb)
    assert "run_shell" in prompt
    assert '{"a":"echo hi","b":2}' in prompt
    assert "state_id=st-42" in prompt

    fb_no_state = PendingFeedback(request_id="req-10", tool_name="read_file", arguments={"p": "x"})
    assert "state_id=" not in format_approval_prompt(fb_no_state)


async def test_tts_noop_fallback_enforces_cooldown_and_writes_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    stderr = io.StringIO()
    sleeps: list[float] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    tts = TTSBackend(enabled=True, post_tts_cooldown_ms=3000, sleep_fn=_sleep, stderr_stream=stderr)
    await tts.speak("Approve tool call?")

    assert "Approve tool call?" in stderr.getvalue()
    assert sleeps == [3.0]


async def test_tts_disabled_skips_speaker_and_cooldown() -> None:
    stderr = io.StringIO()
    sleeps: list[float] = []
    spoken: list[str] = []

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def _speak(text: str) -> None:
        spoken.append(text)

    tts = TTSBackend(
        enabled=False,
        post_tts_cooldown_ms=3000,
        sleep_fn=_sleep,
        speaker_fn=_speak,
        stderr_stream=stderr,
    )
    await tts.speak("Muted prompt")

    assert "Muted prompt" in stderr.getvalue()
    assert spoken == []
    assert sleeps == []


async def test_tts_macos_say_uses_create_subprocess_exec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/say" if name == "say" else None)

    exec_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    sleeps: list[float] = []

    class _FakeProc:
        async def wait(self) -> int:
            return 0

    async def _fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        exec_calls.append((args, kwargs))
        return _FakeProc()

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    stderr = io.StringIO()
    tts = TTSBackend(enabled=True, post_tts_cooldown_ms=1500, sleep_fn=_sleep, stderr_stream=stderr)
    await tts.speak("Say approve or deny.")

    assert exec_calls[0][0] == ("say", "Say approve or deny.")
    assert "shell" not in exec_calls[0][1]
    assert sleeps == [1.5]


def test_tts_rejects_negative_cooldown() -> None:
    with pytest.raises(ValueError, match="post_tts_cooldown_ms"):
        TTSBackend(post_tts_cooldown_ms=-1)


async def test_approval_tts_cooldown_runs_before_listen_even_on_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    timeline: list[str] = []
    stderr = io.StringIO()

    async def _tts_sleep(seconds: float) -> None:
        timeline.append(f"cooldown:{seconds}")

    async def _listen(prompt: str) -> TranscriptResult:
        timeline.append("listen")
        return _tr("approve")

    runner = FakeRunner([RESPONDED, RESUMED])
    cli = NocaCLI(runner=runner)
    tts = TTSBackend(
        enabled=True,
        post_tts_cooldown_ms=3000,
        sleep_fn=_tts_sleep,
        stderr_stream=stderr,
    )
    loop = ApprovalLoop(cli, _listen, tts)
    fb = PendingFeedback(request_id="req-1", tool_name="exec", arguments={"cmd": "ls"})

    outcome = await loop.handle_feedback("box", "t1", fb)
    assert outcome.decision == "approve"
    assert outcome.responded is True
    assert timeline == ["cooldown:3.0", "listen"]


async def test_approval_approve_and_deny_and_events() -> None:
    runner = FakeRunner([RESPONDED, RESUMED, RESPONDED, RESUMED])
    cli = NocaCLI(runner=runner)
    events: list[tuple[VoiceEventType, dict[str, Any]]] = []
    responses = [_tr("Approve!"), _tr("deny")]

    async def _noop_sleep(seconds: float) -> None:
        return None

    async def _listen(prompt: str) -> TranscriptResult:
        return responses.pop(0)

    tts = TTSBackend(
        enabled=True,
        post_tts_cooldown_ms=100,
        sleep_fn=_noop_sleep,
        stderr_stream=io.StringIO(),
    )
    loop = ApprovalLoop(cli, _listen, tts, on_event=lambda ev, data: events.append((ev, data)))

    approve_out = await loop.handle_feedback(
        "box", "t1", PendingFeedback(request_id="r1", tool_name="t_a", arguments={"k": 1})
    )
    deny_out = await loop.handle_feedback(
        "box", "t1", PendingFeedback(request_id="r2", tool_name="t_b", arguments={"k": 2})
    )

    assert approve_out.decision == "approve"
    assert approve_out.responded is True
    assert approve_out.attempts == 1
    assert deny_out.decision == "deny"
    assert deny_out.responded is True
    assert deny_out.attempts == 1

    assert runner.calls == [
        (
            "noca",
            "task",
            "respond",
            "box",
            "--task-id",
            "t1",
            "--request-id",
            "r1",
            "--decision",
            "approve",
            "--output",
            "json",
        ),
        ("noca", "task", "start", "box", "--task-id", "t1", "--output", "json"),
        (
            "noca",
            "task",
            "respond",
            "box",
            "--task-id",
            "t1",
            "--request-id",
            "r2",
            "--decision",
            "deny",
            "--output",
            "json",
        ),
        ("noca", "task", "start", "box", "--task-id", "t1", "--output", "json"),
    ]
    assert [ev for ev, _ in events] == [
        "approval_requested",
        "approval_resolved",
        "approval_requested",
        "approval_resolved",
    ]


async def test_approval_reprompts_once_on_ambiguity() -> None:
    # Case 1: ambiguous -> approve (responds on 2nd attempt)
    runner_ok = FakeRunner([RESPONDED, RESUMED])
    cli_ok = NocaCLI(runner=runner_ok)
    spoken: list[str] = []
    answers_ok = [_tr("maybe"), _tr("yes")]

    async def _sleep(seconds: float) -> None:
        return None

    async def _speaker(text: str) -> None:
        spoken.append(text)

    async def _listen_ok(prompt: str) -> TranscriptResult:
        return answers_ok.pop(0)

    tts = TTSBackend(
        enabled=True,
        post_tts_cooldown_ms=10,
        sleep_fn=_sleep,
        speaker_fn=_speaker,
        stderr_stream=io.StringIO(),
    )
    out_ok = await ApprovalLoop(cli_ok, _listen_ok, tts).handle_feedback(
        "box", "t1", PendingFeedback(request_id="r1", tool_name="sh")
    )
    assert out_ok.decision == "approve"
    assert out_ok.responded is True
    assert out_ok.attempts == 2
    assert len(spoken) == 2
    assert [c[2] for c in runner_ok.calls] == ["respond", "start"]

    # Case 2: ambiguous -> ambiguous (fails closed, never calls task_respond)
    runner_fail = FakeRunner([])
    cli_fail = NocaCLI(runner=runner_fail)
    spoken_fail: list[str] = []
    answers_fail = [_tr("sure"), _tr("do not approve")]

    async def _speaker_fail(text: str) -> None:
        spoken_fail.append(text)

    async def _listen_fail(prompt: str) -> TranscriptResult:
        return answers_fail.pop(0)

    tts_fail = TTSBackend(
        enabled=True,
        post_tts_cooldown_ms=10,
        sleep_fn=_sleep,
        speaker_fn=_speaker_fail,
        stderr_stream=io.StringIO(),
    )
    events: list[VoiceEventType] = []
    out_fail = await ApprovalLoop(
        cli_fail, _listen_fail, tts_fail, on_event=lambda ev, _: events.append(ev)
    ).handle_feedback("box", "t1", PendingFeedback(request_id="r2", tool_name="sh"))

    assert out_fail.decision == "ambiguous"
    assert out_fail.responded is False
    assert out_fail.attempts == 2
    assert len(spoken_fail) == 2
    assert runner_fail.calls == []
    assert events == ["approval_requested", "approval_resolved"]


async def test_approval_timeout_fails_closed_immediately() -> None:
    runner = FakeRunner([])
    cli = NocaCLI(runner=runner)
    listen_calls = 0

    async def _sleep(seconds: float) -> None:
        return None

    async def _listen(prompt: str) -> TranscriptResult:
        nonlocal listen_calls
        listen_calls += 1
        return _tr("", timed_out=True)

    tts = TTSBackend(
        enabled=True,
        post_tts_cooldown_ms=10,
        sleep_fn=_sleep,
        stderr_stream=io.StringIO(),
    )
    events: list[tuple[VoiceEventType, dict[str, Any]]] = []
    outcome = await ApprovalLoop(
        cli, _listen, tts, on_event=lambda ev, data: events.append((ev, data))
    ).handle_feedback("box", "t1", PendingFeedback(request_id="r9", tool_name="deploy"))

    assert outcome.decision == "timeout"
    assert outcome.responded is False
    assert outcome.attempts == 1
    assert listen_calls == 1
    assert runner.calls == []
    assert [ev for ev, _ in events] == ["approval_requested", "approval_resolved"]
    assert events[1][1]["responded"] is False


async def test_approval_loop_polling_deduplicates_and_stops_on_terminal() -> None:
    pending_payload = {
        "state": "awaiting_feedback",
        "pending_feedback": [
            {"request_id": "req-1", "tool_name": "write", "arguments": {"path": "/tmp/a"}}
        ],
    }
    runner = FakeRunner(
        [
            _json_result({"state": "running"}),
            _json_result(pending_payload),
            RESPONDED,  # task_respond for req-1
            RESUMED,  # task start without --query resumes the parked task
            _json_result(pending_payload),  # repeated request_id must be ignored
            _json_result({"state": "completed"}),
        ]
    )
    cli = NocaCLI(runner=runner)
    poll_sleeps: list[float] = []
    listen_prompts: list[str] = []

    async def _poll_sleep(seconds: float) -> None:
        poll_sleeps.append(seconds)

    async def _tts_sleep(seconds: float) -> None:
        return None

    async def _listen(prompt: str) -> TranscriptResult:
        listen_prompts.append(prompt)
        return _tr("approve")

    tts = TTSBackend(
        enabled=True,
        post_tts_cooldown_ms=50,
        sleep_fn=_tts_sleep,
        stderr_stream=io.StringIO(),
    )
    loop = ApprovalLoop(cli, _listen, tts, poll_interval_ms=500, sleep_fn=_poll_sleep)

    outcomes = await loop.run("box", "task-1")
    assert len(outcomes) == 1
    assert outcomes[0].request_id == "req-1"
    assert outcomes[0].decision == "approve"
    assert len(listen_prompts) == 1
    assert poll_sleeps == [0.5, 0.5, 0.5]


CLI_FAILED = CommandResult(
    command=("noca",), returncode=1, stdout="", stderr="Error: gateway unavailable"
)
PENDING = _json_result(
    {
        "state": "awaiting_feedback",
        "pending_feedback": [{"request_id": "req-1", "tool_name": "write", "arguments": {}}],
    }
)
# Real NOCA 0.0.1 state once an answer is recorded but the task has not been resumed.
ANSWERED_BUT_PARKED = _json_result(
    {"state": "awaiting_feedback", "requests": [{"id": "req-1", "status": "answered"}]}
)
COMPLETED = _json_result({"state": "completed"})


@pytest.mark.parametrize(
    ("responses", "expected_commands", "expected_responded"),
    [
        pytest.param(
            [CLI_FAILED, PENDING, RESPONDED, RESUMED, COMPLETED],
            ["status", "status", "respond", "start", "status"],
            [True],
            id="status-fails-then-recovers",
        ),
        pytest.param(
            [PENDING, CLI_FAILED, PENDING, RESPONDED, RESUMED, COMPLETED],
            ["status", "respond", "status", "respond", "start", "status"],
            [False, True],
            id="respond-fails-then-asks-again",
        ),
        pytest.param(
            [
                PENDING,
                RESPONDED,
                CLI_FAILED,
                ANSWERED_BUT_PARKED,
                CLI_FAILED,
                ANSWERED_BUT_PARKED,
                RESUMED,
                ANSWERED_BUT_PARKED,
                COMPLETED,
            ],
            [
                "status",
                "respond",
                "start",
                "status",
                "start",
                "status",
                "start",
                "status",
                "status",
            ],
            [False],
            id="resume-fails-then-retried-without-asking",
        ),
    ],
)
async def test_approval_loop_survives_cli_errors(
    responses: list[CommandResult], expected_commands: list[str], expected_responded: list[bool]
) -> None:
    runner = FakeRunner(responses)
    events: list[tuple[VoiceEventType, dict[str, Any]]] = []
    listens = 0

    async def _sleep(seconds: float) -> None:
        return None

    async def _listen(prompt: str) -> TranscriptResult:
        nonlocal listens
        listens += 1
        return _tr("approve")

    loop = ApprovalLoop(
        NocaCLI(runner=runner),
        _listen,
        TTSBackend(enabled=False, stderr_stream=io.StringIO()),
        sleep_fn=_sleep,
        on_event=lambda ev, data: events.append((ev, data)),
    )
    outcomes = await loop.run("box", "t1")

    assert [c[2] for c in runner.calls] == expected_commands
    assert [o.responded for o in outcomes] == expected_responded
    assert listens == len(expected_responded)
    resolved = [data for ev, data in events if ev == "approval_resolved"]
    assert [d["error"] is None for d in resolved] == expected_responded


async def test_approval_loop_stop_event_and_max_polls() -> None:
    runner = FakeRunner(
        [
            _json_result({"state": "running"}),
            _json_result({"state": "running"}),
        ]
    )
    cli = NocaCLI(runner=runner)
    poll_sleeps: list[float] = []

    async def _poll_sleep(seconds: float) -> None:
        poll_sleeps.append(seconds)

    async def _listen(prompt: str) -> TranscriptResult:
        raise AssertionError("listen must not be called")

    tts = TTSBackend(enabled=False, sleep_fn=_poll_sleep, stderr_stream=io.StringIO())
    loop = ApprovalLoop(cli, _listen, tts, poll_interval_ms=500, sleep_fn=_poll_sleep)

    outcomes = await loop.run("box", "t1", max_polls=2)
    assert outcomes == []
    assert len(runner.calls) == 2
    assert poll_sleeps == [0.5]

    stop_event = asyncio.Event()
    stop_event.set()
    assert await loop.run("box", "t1", stop_event=stop_event) == []
    assert len(runner.calls) == 2


def test_barge_in_loop_rejects_negative_idle_backoff() -> None:
    runner = FakeRunner([])
    handler = BargeInHandler(NocaCLI(runner=runner))

    async def _listen() -> TranscriptResult:
        return _tr("")

    with pytest.raises(ValueError, match="idle_backoff_s"):
        BargeInLoop(handler, _listen, idle_backoff_s=-0.1)


async def test_barge_in_loop_stop_terminates_and_calls_task_stop() -> None:
    runner = FakeRunner([_text_result("Stopped")])
    events: list[tuple[VoiceEventType, dict[str, Any]]] = []
    handler = BargeInHandler(
        NocaCLI(runner=runner),
        on_event=lambda ev, data: events.append((ev, data)),
    )
    responses = [_tr("Stop!"), _tr("pause")]
    sleeps: list[float] = []

    async def _listen() -> TranscriptResult:
        return responses.pop(0)

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    loop = BargeInLoop(handler, _listen, idle_backoff_s=0.05, sleep_fn=_sleep)
    actions = await loop.run("box", "t-1")

    assert actions == ["stop"]
    assert responses == [_tr("pause")]
    assert sleeps == []
    assert runner.calls == [("noca", "task", "stop", "box", "--task-id", "t-1", "--output", "json")]
    assert events == [
        (
            "barge_in",
            {"sandbox": "box", "task_id": "t-1", "action": "stop", "transcript": "Stop!"},
        )
    ]


async def test_barge_in_loop_survives_cli_error_and_retries_stop() -> None:
    # Real NOCA 0.0.1: stop gets queued but the CLI exits 1 after its internal 30 s exec timeout.
    killed = CommandResult(
        command=("noca", "task", "stop"), returncode=1, stdout="", stderr="Error: signal: killed"
    )
    runner = FakeRunner([killed, _text_result("Stopped")])
    events: list[tuple[VoiceEventType, dict[str, Any]]] = []
    handler = BargeInHandler(
        NocaCLI(runner=runner), on_event=lambda ev, data: events.append((ev, data))
    )
    responses = [_tr("stop"), _tr("stop")]

    async def _listen() -> TranscriptResult:
        return responses.pop(0)

    async def _sleep(seconds: float) -> None:
        return None

    actions = await BargeInLoop(handler, _listen, sleep_fn=_sleep).run("box", "t-1")

    assert actions == ["stop"]
    assert len(runner.calls) == 2
    assert [d["action"] for _, d in events] == ["stop", "stop"]
    assert "signal: killed" in events[0][1]["error"]
    assert "error" not in events[1][1]


async def test_barge_in_loop_pause_records_and_continues() -> None:
    runner = FakeRunner([_text_result("Paused"), _text_result("Paused")])
    events: list[tuple[VoiceEventType, dict[str, Any]]] = []
    handler = BargeInHandler(
        NocaCLI(runner=runner),
        on_event=lambda ev, data: events.append((ev, data)),
    )
    responses = [_tr("pause"), _tr("halt")]
    sleeps: list[float] = []

    async def _listen() -> TranscriptResult:
        return responses.pop(0)

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    loop = BargeInLoop(handler, _listen, idle_backoff_s=0.05, sleep_fn=_sleep)
    actions = await loop.run("box", "t-2")

    assert actions == ["pause", "stop"]
    assert sleeps == []
    assert runner.calls == [
        ("noca", "task", "pause", "box", "--task-id", "t-2", "--output", "json"),
        ("noca", "task", "stop", "box", "--task-id", "t-2", "--output", "json"),
    ]
    assert [data["action"] for _, data in events] == ["pause", "stop"]


async def test_barge_in_loop_ignores_prose_blank_and_timeout_with_backoff() -> None:
    runner = FakeRunner([])
    events: list[tuple[VoiceEventType, dict[str, Any]]] = []
    handler = BargeInHandler(
        NocaCLI(runner=runner),
        on_event=lambda ev, data: events.append((ev, data)),
    )
    responses = [
        _tr("please stop the build"),
        _tr("   "),
        _tr("stop", timed_out=True),
    ]
    sleeps: list[float] = []

    async def _listen() -> TranscriptResult:
        return responses.pop(0)

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    loop = BargeInLoop(handler, _listen, idle_backoff_s=0.07, sleep_fn=_sleep)
    actions = await loop.run("box", "t-3", max_iterations=3)

    assert actions == []
    assert runner.calls == []
    assert events == []
    assert sleeps == [0.07, 0.07]


async def test_barge_in_loop_mic_lock_prevents_concurrent_capture() -> None:
    runner = FakeRunner([])
    handler = BargeInHandler(NocaCLI(runner=runner))
    mic_lock = asyncio.Lock()
    active = 0
    max_active = 0
    first_entered = asyncio.Event()

    async def _listen() -> TranscriptResult:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        first_entered.set()
        try:
            await asyncio.sleep(0.02)
            return _tr("")
        finally:
            active -= 1

    async def _competitor() -> None:
        nonlocal active, max_active
        await first_entered.wait()
        async with mic_lock:
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.02)
            finally:
                active -= 1

    async def _noop_sleep(_seconds: float) -> None:
        await asyncio.sleep(0)

    loop = BargeInLoop(handler, _listen, mic_lock=mic_lock, sleep_fn=_noop_sleep)
    actions, _ = await asyncio.gather(loop.run("box", "t-4", max_iterations=2), _competitor())

    assert actions == []
    assert max_active == 1


async def test_barge_in_loop_stop_event_and_cancellation() -> None:
    runner = FakeRunner([])
    handler = BargeInHandler(NocaCLI(runner=runner))
    calls = 0

    async def _fail_if_called() -> TranscriptResult:
        nonlocal calls
        calls += 1
        raise AssertionError("listen_fn must not run when stop_event is set")

    stop_event = asyncio.Event()
    stop_event.set()
    loop = BargeInLoop(handler, _fail_if_called)
    assert await loop.run("box", "t-5", stop_event=stop_event) == []
    assert calls == 0

    # Stop event toggled during capture halts loop before sleeping.
    running_stop = asyncio.Event()
    sleeps: list[float] = []

    async def _listen_then_stop() -> TranscriptResult:
        running_stop.set()
        return _tr("")

    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    loop2 = BargeInLoop(handler, _listen_then_stop, sleep_fn=_sleep)
    assert await loop2.run("box", "t-5", stop_event=running_stop) == []
    assert sleeps == []

    # CancelledError propagates cleanly without being swallowed.
    entered = asyncio.Event()
    never = asyncio.Event()

    async def _block() -> TranscriptResult:
        entered.set()
        await never.wait()
        return _tr("")

    task = asyncio.create_task(BargeInLoop(handler, _block).run("box", "t-5"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
