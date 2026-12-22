"""Fail-closed spoken approval polling loop for NOCA tasks."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel

from noca_voice.bridge.noca_cli import NocaCLI, NocaCLIError, PendingFeedback
from noca_voice.bridge.tts import TTSBackend
from noca_voice.types import (
    ConfirmDecision,
    TranscriptResult,
    VoiceEventType,
    classify_confirmation,
)

logger = logging.getLogger(__name__)

ACTIVE_TASK_STATES: frozenset[str] = frozenset(
    {"starting", "running", "awaiting_feedback", "paused"}
)
TERMINAL_TASK_STATES: frozenset[str] = frozenset({"completed", "failed", "stopped"})

_RETRY_PROMPT = "I did not catch an exact approve or deny. Please say approve or deny."


class ApprovalOutcome(BaseModel):
    """Structured result for a single handled pending approval request."""

    request_id: str
    decision: ConfirmDecision
    responded: bool
    attempts: int
    raw_transcript: str
    tool_name: str | None = None
    state_id: str | None = None
    error: str | None = None


def format_approval_prompt(feedback: PendingFeedback) -> str:
    """Format a concise spoken prompt including tool name, exact JSON args, and state_id."""
    tool_label = feedback.tool_name or "unknown tool"
    args_json = json.dumps(
        feedback.arguments,
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
    )
    state_clause = f", state_id={feedback.state_id}" if feedback.state_id else ""
    return (
        f"Approval requested for {tool_label} with arguments {args_json}{state_clause}. "
        "Say approve or deny."
    )


def _narrow_binary_decision(decision: ConfirmDecision) -> Literal["approve", "deny"] | None:
    if decision == "approve":
        return "approve"
    if decision == "deny":
        return "deny"
    return None


class ApprovalLoop:
    """Poll ``noca task status`` and resolve pending approvals via fail-closed speech."""

    def __init__(
        self,
        cli: NocaCLI,
        listen_fn: Callable[[str], Awaitable[TranscriptResult]],
        tts: TTSBackend,
        *,
        poll_interval_ms: int = 500,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        on_event: Callable[[VoiceEventType, dict[str, Any]], None] | None = None,
    ) -> None:
        if poll_interval_ms < 0:
            raise ValueError("poll_interval_ms must be >= 0")
        self.cli = cli
        self.listen_fn = listen_fn
        self.tts = tts
        self.poll_interval_ms = poll_interval_ms
        self._sleep_fn = sleep_fn
        self._on_event = on_event

    def _emit(self, event: VoiceEventType, data: dict[str, Any]) -> None:
        if self._on_event is not None:
            self._on_event(event, data)

    async def _respond_and_resume(
        self, sandbox: str, task_id: str, request_id: str, decision: Literal["approve", "deny"]
    ) -> str | None:
        """Deliver the decision and resume the task; return the error text if NOCA failed."""
        try:
            await self.cli.task_respond(sandbox, task_id, request_id, decision=decision)
            # NOCA 0.0.1 only records the answer; the task stays parked until resumed without
            # --query.
            await self.cli.task_start(sandbox, task_id)
        except NocaCLIError as exc:
            logger.warning("Could not deliver %s for %s: %s", decision, request_id, exc)
            return str(exc)
        return None

    async def handle_feedback(
        self,
        sandbox: str,
        task_id: str,
        feedback: PendingFeedback,
    ) -> ApprovalOutcome:
        """Speak prompt with cooldown, listen, and respond only on exact approve/deny."""
        prompt = format_approval_prompt(feedback)
        self._emit(
            "approval_requested",
            {
                "sandbox": sandbox,
                "task_id": task_id,
                "request_id": feedback.request_id,
                "tool_name": feedback.tool_name,
                "arguments": feedback.arguments,
                "state_id": feedback.state_id,
                "prompt": prompt,
            },
        )

        await self.tts.speak(prompt)
        transcript_res = await self.listen_fn(prompt)
        confirm = classify_confirmation(transcript_res.text, timed_out=transcript_res.timed_out)
        attempts = 1
        responded = False
        error: str | None = None

        binary_decision = _narrow_binary_decision(confirm.decision)
        if binary_decision is not None:
            error = await self._respond_and_resume(
                sandbox, task_id, feedback.request_id, binary_decision
            )
            responded = error is None
        elif confirm.decision == "ambiguous":
            await self.tts.speak(_RETRY_PROMPT)
            retry_res = await self.listen_fn(_RETRY_PROMPT)
            confirm = classify_confirmation(retry_res.text, timed_out=retry_res.timed_out)
            attempts = 2
            retry_binary = _narrow_binary_decision(confirm.decision)
            if retry_binary is not None:
                error = await self._respond_and_resume(
                    sandbox, task_id, feedback.request_id, retry_binary
                )
                responded = error is None

        outcome = ApprovalOutcome(
            request_id=feedback.request_id,
            decision=confirm.decision,
            responded=responded,
            attempts=attempts,
            raw_transcript=confirm.raw_transcript,
            tool_name=feedback.tool_name,
            state_id=feedback.state_id,
            error=error,
        )
        self._emit(
            "approval_resolved",
            {"sandbox": sandbox, "task_id": task_id, **outcome.model_dump()},
        )
        return outcome

    async def run(
        self,
        sandbox: str,
        task_id: str,
        *,
        stop_event: asyncio.Event | None = None,
        max_polls: int | None = None,
    ) -> list[ApprovalOutcome]:
        """Poll task status every ``poll_interval_ms`` until terminal state or stop condition."""
        outcomes: list[ApprovalOutcome] = []
        seen_request_ids: set[str] = set()
        polls = 0
        resume_owed = False
        last_status_error: str | None = None

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_polls is not None and polls >= max_polls:
                break

            polls += 1
            try:
                status = await self.cli.task_status(sandbox, task_id)
            except NocaCLIError as exc:
                if str(exc) != last_status_error:  # log an outage once, not on every poll
                    logger.warning("Could not read status of task %s, retrying: %s", task_id, exc)
                last_status_error = str(exc)
                await self._sleep_fn(self.poll_interval_ms / 1000.0)
                continue
            last_status_error = None

            if status.state != "awaiting_feedback":
                resume_owed = False
            elif resume_owed and not status.pending_feedback:
                # The answer was recorded but the resume failed: retry only the resume.
                try:
                    await self.cli.task_start(sandbox, task_id)
                    resume_owed = False
                except NocaCLIError as exc:
                    logger.warning("Could not resume task %s, retrying: %s", task_id, exc)

            if status.state == "awaiting_feedback":
                for feedback in status.pending_feedback:
                    if stop_event is not None and stop_event.is_set():
                        break
                    if feedback.request_id in seen_request_ids:
                        continue
                    seen_request_ids.add(feedback.request_id)
                    outcome = await self.handle_feedback(sandbox, task_id, feedback)
                    outcomes.append(outcome)
                    if outcome.error is not None:
                        resume_owed = True
                        # Ask again if NOCA still lists the request as pending.
                        seen_request_ids.discard(feedback.request_id)
                    elif outcome.responded:
                        resume_owed = False

            if status.state in TERMINAL_TASK_STATES or status.state not in ACTIVE_TASK_STATES:
                break
            if stop_event is not None and stop_event.is_set():
                break
            if max_polls is not None and polls >= max_polls:
                break

            await self._sleep_fn(self.poll_interval_ms / 1000.0)

        return outcomes


__all__ = [
    "ACTIVE_TASK_STATES",
    "ApprovalLoop",
    "ApprovalOutcome",
    "TERMINAL_TASK_STATES",
    "format_approval_prompt",
]
