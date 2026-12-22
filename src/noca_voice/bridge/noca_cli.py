"""Async subprocess bridge to the NVIDIA NOCA CLI (argv-only, never shell=True)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

_FEEDBACK_LIST_KEYS = ("pending_feedback", "pending_approvals", "feedback_requests")
_FEEDBACK_SINGLE_KEYS = ("pending_request", "approval_request")


class NocaCLIError(RuntimeError):
    """Raised when invoking the NOCA CLI fails or returns malformed output."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stderr: str = "",
        command: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr
        self.command = command


class NocaNotFoundError(NocaCLIError):
    """Raised when the configured ``noca`` executable cannot be found."""


class CommandResult(BaseModel):
    """Raw outcome of a single subprocess invocation."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


class SandboxInfo(BaseModel):
    """Summary metadata for a NOCA sandbox returned by ``noca sandbox list``."""

    name: str
    state: str = ""
    interface: str = ""
    linked_vm: str | None = None
    active_task_id: str | None = None


class PendingFeedback(BaseModel):
    """Normalized pending approval or feedback request from ``noca task status``."""

    request_id: str
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    state_id: str | None = None
    prompt: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class TaskStatus(BaseModel):
    """Normalized task status returned by ``noca task status``."""

    task_id: str
    state: str
    raw_status: str = ""
    pending_feedback: list[PendingFeedback] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class SubprocessRunner(Protocol):
    """Injectable async argv-only subprocess runner protocol."""

    async def run(self, argv: Sequence[str], *, timeout: float | None = None) -> CommandResult: ...


class AsyncioSubprocessRunner:
    """Default subprocess runner backed by ``asyncio.create_subprocess_exec``."""

    async def run(self, argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        """Execute ``argv`` directly without invoking a shell."""
        if not argv:
            raise ValueError("argv must not be empty")
        command = tuple(str(part) for part in argv)
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise NocaNotFoundError(
                f"NOCA CLI binary {command[0]!r} not found on PATH",
                command=command,
            ) from exc

        try:
            if timeout is not None:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=timeout,
                )
            else:
                stdout_bytes, stderr_bytes = await proc.communicate()
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise NocaCLIError(
                f"NOCA CLI command timed out after {timeout}s: {' '.join(command)}",
                command=command,
            ) from exc

        returncode = proc.returncode if proc.returncode is not None else -1
        return CommandResult(
            command=command,
            returncode=returncode,
            stdout=stdout_bytes.decode("utf-8", errors="replace"),
            stderr=stderr_bytes.decode("utf-8", errors="replace"),
        )


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_arguments(raw_args: Any) -> dict[str, Any]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return {"raw": raw_args}
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    return {"value": raw_args}


def _pending_tool_requests(requests: Any) -> list[dict[str, Any]]:
    """Flatten NOCA 0.0.1 ``requests[]`` (tool calls under ``payload.approvals``) to feedback dicts.

    Only pending requests carrying tool approvals are returned: free-text questions need
    ``--message``, which the approve/deny voice loop cannot answer.
    """
    if not isinstance(requests, list):
        return []
    out: list[dict[str, Any]] = []
    for req in requests:
        if not isinstance(req, dict) or req.get("status") != "pending":
            continue
        raw_body = req.get("payload")
        body: dict[str, Any] = raw_body if isinstance(raw_body, dict) else {}
        approvals = [a for a in body.get("approvals") or [] if isinstance(a, dict)]
        if not approvals:
            continue
        if len(approvals) == 1:
            tool_name, arguments = approvals[0].get("tool"), approvals[0].get("args")
        else:
            tool_name = ", ".join(str(a.get("tool")) for a in approvals)
            arguments = {
                "calls": [{"tool": a.get("tool"), "args": a.get("args")} for a in approvals]
            }
        out.append(
            {
                **req,
                "request_id": req.get("id") or body.get("request_id"),
                "tool_name": tool_name,
                "arguments": arguments,
                "prompt": body.get("question"),
            }
        )
    return out


def _extract_pending_feedback(payload: dict[str, Any]) -> list[PendingFeedback]:
    candidates: list[dict[str, Any]] = []
    for key in _FEEDBACK_LIST_KEYS:
        val = payload.get(key)
        if isinstance(val, list):
            candidates.extend(item for item in val if isinstance(item, dict))
        elif isinstance(val, dict):
            candidates.append(val)
    for key in _FEEDBACK_SINGLE_KEYS:
        val = payload.get(key)
        if isinstance(val, dict):
            candidates.append(val)
        elif isinstance(val, list):
            candidates.extend(item for item in val if isinstance(item, dict))
    candidates.extend(_pending_tool_requests(payload.get("requests")))

    seen_ids: set[str] = set()
    parsed: list[PendingFeedback] = []
    for entry in candidates:
        request_id = _opt_str(entry.get("request_id") or entry.get("id"))
        if request_id is None or request_id in seen_ids:
            continue
        seen_ids.add(request_id)
        raw_args = entry.get("arguments")
        if raw_args is None:
            raw_args = entry.get("args")
        parsed.append(
            PendingFeedback(
                request_id=request_id,
                tool_name=_opt_str(entry.get("tool_name") or entry.get("tool")),
                arguments=_parse_arguments(raw_args),
                state_id=_opt_str(entry.get("state_id")),
                prompt=_opt_str(entry.get("prompt") or entry.get("message")),
                raw=dict(entry),
            )
        )
    return parsed


def _ensure_dict(data: Any, *, context: str, command: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise NocaCLIError(
            f"Expected JSON object from noca {context}, got {type(data).__name__}",
            command=command,
        )
    return data


class NocaCLI:
    """Typed async wrapper around the ``noca`` CLI using explicit argv lists."""

    def __init__(self, binary: str = "noca", runner: SubprocessRunner | None = None) -> None:
        self.binary = binary
        self._runner: SubprocessRunner = runner if runner is not None else AsyncioSubprocessRunner()

    async def _run(self, args: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        argv = [self.binary, *args]
        result = await self._runner.run(argv, timeout=timeout)
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
            raise NocaCLIError(
                f"NOCA CLI failed (exit {result.returncode}): {detail}",
                returncode=result.returncode,
                stderr=result.stderr,
                command=result.command,
            )
        return result

    async def _run_json(self, args: Sequence[str], *, timeout: float | None = None) -> Any:
        args_list = list(args)
        # Keep --output json before any "--" separator so pass-through stdio args stay untouched.
        if "--" in args_list:
            sep = args_list.index("--")
            full_args = [*args_list[:sep], "--output", "json", *args_list[sep:]]
        else:
            full_args = [*args_list, "--output", "json"]

        result = await self._run(full_args, timeout=timeout)
        stdout = result.stdout.strip()
        if not stdout:
            stderr = result.stderr.strip()
            msg = (
                f"NOCA CLI returned no JSON for {' '.join(result.command)}: {stderr}"
                if stderr
                else f"NOCA CLI returned empty stdout for JSON command: {' '.join(result.command)}"
            )
            raise NocaCLIError(
                msg,
                returncode=result.returncode,
                stderr=result.stderr,
                command=result.command,
            )
        try:
            return json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise NocaCLIError(
                f"NOCA CLI returned invalid JSON for {' '.join(result.command)}: {exc}",
                returncode=result.returncode,
                stderr=result.stderr,
                command=result.command,
            ) from exc

    async def _run_json_or_ok(
        self, args: Sequence[str], *, timeout: float | None = None
    ) -> dict[str, Any]:
        """Run a command with ``--output json``, accepting plain-text stdout on exit 0."""
        args_list = list(args)
        if "--" in args_list:
            sep = args_list.index("--")
            full_args = [*args_list[:sep], "--output", "json", *args_list[sep:]]
        else:
            full_args = [*args_list, "--output", "json"]

        result = await self._run(full_args, timeout=timeout)
        stdout = result.stdout.strip()
        if not stdout:
            stderr = result.stderr.strip()
            if stderr:  # NOCA reports some failures (e.g. "not linked to a VM") with exit 0
                raise NocaCLIError(
                    f"NOCA CLI failed for {' '.join(result.command)}: {stderr}",
                    returncode=result.returncode,
                    stderr=result.stderr,
                    command=result.command,
                )
            return {"ok": True, "output": ""}
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError:
            return {"ok": True, "output": stdout}
        return _ensure_dict(data, context=" ".join(args_list[:2]), command=result.command)

    async def version(self) -> str:
        """Return the installed ``noca`` CLI version string."""
        result = await self._run(["version"])
        return result.stdout.strip() or result.stderr.strip()

    async def sandbox_list(self) -> list[SandboxInfo]:
        """List available sandboxes from ``noca sandbox list``."""
        cmd_args = ["sandbox", "list"]
        data = await self._run_json(cmd_args)
        command = (self.binary, *cmd_args, "--output", "json")

        raw_items: Any
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            if "sandboxes" not in data:
                raise NocaCLIError(
                    "Expected list or {'sandboxes': [...]} from noca sandbox list",
                    command=command,
                )
            raw_items = data["sandboxes"]
            if not isinstance(raw_items, list):
                raise NocaCLIError(
                    "Expected 'sandboxes' field to be a list in noca sandbox list output",
                    command=command,
                )
        else:
            raise NocaCLIError(
                f"Expected list or dict from noca sandbox list, got {type(data).__name__}",
                command=command,
            )

        sandboxes: list[SandboxInfo] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                raise NocaCLIError(
                    f"Expected sandbox entry dict, got {type(entry).__name__}",
                    command=command,
                )
            name = _opt_str(entry.get("name") or entry.get("id") or entry.get("sandbox"))
            if name is None:
                raise NocaCLIError("Sandbox entry missing required 'name' field", command=command)
            sandboxes.append(
                SandboxInfo(
                    name=name,
                    state=str(entry.get("state") or entry.get("status") or ""),
                    interface=str(entry.get("interface") or ""),
                    linked_vm=_opt_str(entry.get("linked_vm") or entry.get("vm")),
                    active_task_id=_opt_str(entry.get("active_task_id") or entry.get("task_id")),
                )
            )
        return sandboxes

    async def task_start(
        self,
        sandbox: str,
        task_id: str,
        query: str | None = None,
        *,
        approve_tools: bool = False,
    ) -> dict[str, Any]:
        """Start a task in ``sandbox``."""
        cmd_args = ["task", "start", sandbox, "--task-id", task_id]
        if query is not None:
            cmd_args.extend(["--query", query])
        if approve_tools:
            cmd_args.append("--approve-tools")
        # NOCA 0.0.1 prints plain text (e.g. "Responded") even with --output json.
        return await self._run_json_or_ok(cmd_args)

    async def task_status(self, sandbox: str, task_id: str) -> TaskStatus:
        """Fetch and normalize task status and pending approval requests."""
        cmd_args = ["task", "status", sandbox, "--task-id", task_id]
        data = await self._run_json(cmd_args)
        payload = _ensure_dict(data, context="task status", command=(self.binary, *cmd_args))
        raw_status = str(payload.get("state") or payload.get("status") or "").strip()
        state = raw_status.lower() or "unknown"
        resolved_task_id = _opt_str(payload.get("task_id") or payload.get("id")) or task_id
        return TaskStatus(
            task_id=resolved_task_id,
            state=state,
            raw_status=raw_status,
            pending_feedback=_extract_pending_feedback(payload),
            raw=dict(payload),
        )

    async def task_respond(
        self,
        sandbox: str,
        task_id: str,
        request_id: str,
        *,
        decision: Literal["approve", "deny"] | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        """Respond to a pending feedback request with either ``decision`` or ``message``."""
        has_decision = decision is not None
        has_message = message is not None
        if has_decision == has_message:
            raise ValueError("Exactly one of 'decision' or 'message' must be provided")
        if decision is not None and decision not in {"approve", "deny"}:
            raise ValueError(f"Unsupported decision {decision!r}; expected 'approve' or 'deny'")

        cmd_args = [
            "task",
            "respond",
            sandbox,
            "--task-id",
            task_id,
            "--request-id",
            request_id,
        ]
        if decision is not None:
            cmd_args.extend(["--decision", decision])
        elif message is not None:
            cmd_args.extend(["--message", message])

        return await self._run_json_or_ok(cmd_args)

    async def task_stop(self, sandbox: str, task_id: str) -> dict[str, Any]:
        """Stop an active task immediately."""
        cmd_args = ["task", "stop", sandbox, "--task-id", task_id]
        return await self._run_json_or_ok(cmd_args)

    async def task_pause(self, sandbox: str, task_id: str) -> dict[str, Any]:
        """Pause an active task."""
        cmd_args = ["task", "pause", sandbox, "--task-id", task_id]
        return await self._run_json_or_ok(cmd_args)

    async def mcp_add(
        self,
        name: str,
        *,
        command: str,
        args: Sequence[str] = (),
        summary: str,
        execution_host: str = "host",
        replace: bool = True,
    ) -> dict[str, Any]:
        """Register an MCP stdio server with NOCA flags before ``--`` and stdio args after."""
        cmd_args = [
            "mcp",
            "add",
            name,
            "--command",
            command,
            "--summary",
            summary,
            "--execution-host",
            execution_host,
        ]
        if replace:
            cmd_args.append("--replace")
        if args:
            cmd_args.extend(["--", *(str(arg) for arg in args)])
        return await self._run_json_or_ok(cmd_args)

    async def mcp_check(
        self,
        name: str,
        *,
        sandbox: str | None = None,
        timeout: int = 60,
    ) -> dict[str, Any]:
        """Run ``noca mcp check`` against a registered MCP server."""
        cmd_args = ["mcp", "check", name, "--timeout", str(timeout)]
        if sandbox is not None:
            cmd_args.extend(["--sandbox", sandbox])
        data = await self._run_json(cmd_args, timeout=float(timeout) + 5.0)
        return _ensure_dict(data, context="mcp check", command=(self.binary, *cmd_args))

    async def sandbox_mcp_sync(self, sandbox: str) -> dict[str, Any]:
        """Synchronize registered MCP servers into ``sandbox``."""
        cmd_args = ["sandbox", "mcp", "sync", sandbox]
        return await self._run_json_or_ok(cmd_args)

    async def sandbox_skill_upload(self, sandbox: str, skill_dir: Path) -> dict[str, Any]:
        """Upload a skill directory into ``sandbox``, treating existing destination as ok."""
        cmd_args = ["sandbox", "skill", "upload", sandbox, str(skill_dir)]
        try:
            return await self._run_json_or_ok(cmd_args)
        except NocaCLIError as exc:
            detail = exc.stderr.strip() or str(exc)
            if "already exists" in f"{exc.stderr}\n{exc}".lower():
                return {
                    "ok": True,
                    "already_exists": True,
                    "sandbox": sandbox,
                    "skill_dir": str(skill_dir),
                    "detail": detail,
                }
            raise


__all__ = [
    "AsyncioSubprocessRunner",
    "CommandResult",
    "NocaCLI",
    "NocaCLIError",
    "NocaNotFoundError",
    "PendingFeedback",
    "SandboxInfo",
    "SubprocessRunner",
    "TaskStatus",
]
