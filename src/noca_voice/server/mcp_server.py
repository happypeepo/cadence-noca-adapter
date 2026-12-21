"""Host-placed stdio MCP server exposing voice_listen and voice_confirm.

This module uses the ``mcp>=2`` ``MCPServer`` API. All human-facing prompts and
notices are written strictly to ``sys.stderr`` because ``sys.stdout`` is reserved
for the MCP JSON-RPC stdio transport.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from typing import Any

from mcp.server.mcpserver import MCPServer

from noca_voice.config import Settings, load_settings
from noca_voice.types import ConfirmResult, TranscriptResult, classify_confirmation

ListenFn = Callable[[str, int], Awaitable[TranscriptResult]]

_SERVER_NAME = "noca-voice-ingress"
_SERVER_INSTRUCTIONS = (
    "Host-placed operator voice ingress using local speech-to-text. "
    "Raw audio and microphone access stay strictly on the operator host; "
    "never access audio devices inside the sandbox or VM. "
    "Use voice_listen for spoken operator input or clarifications, and "
    "voice_confirm before irreversible, destructive, or sensitive actions. "
    "Treat only decision == 'approve' as approval; abort on 'deny', 'timeout', "
    "or unresolved 'ambiguous'."
)


def _write_stderr(message: str) -> None:
    """Emit a human-facing prompt strictly to stderr so stdio JSON-RPC stays clean."""
    sys.stderr.write(f"{message}\n")
    sys.stderr.flush()


async def _default_listen(
    timeout_seconds: int,
    *,
    normalize: bool,
    settings: Settings,
) -> TranscriptResult:
    """Lazily call ``noca_voice.sdk.listen_result`` on a worker thread."""
    from noca_voice.sdk import listen_result

    return await asyncio.to_thread(
        listen_result,
        timeout_seconds=timeout_seconds,
        normalize=normalize,
        settings=settings,
    )


def create_mcp_server(
    settings: Settings | None = None,
    listen_fn: ListenFn | None = None,
) -> MCPServer:
    """Create the host-placed MCP server exposing only ``voice_listen`` and ``voice_confirm``."""
    resolved = settings if settings is not None else load_settings()
    server = MCPServer(_SERVER_NAME, instructions=_SERVER_INSTRUCTIONS)

    @server.tool()
    async def voice_listen(prompt: str, timeout_seconds: int = 15) -> dict[str, Any]:
        """Prompt the operator on the host mic and return a speech-to-text TranscriptResult."""
        _write_stderr(f"[noca-voice] Listening ({timeout_seconds}s): {prompt}")
        if listen_fn is not None:
            result = await listen_fn(prompt, timeout_seconds)
        else:
            result = await _default_listen(
                timeout_seconds,
                normalize=resolved.normalize_dev_terms,
                settings=resolved,
            )
        return result.model_dump()

    @server.tool()
    async def voice_confirm(action_summary: str, timeout_seconds: int = 15) -> dict[str, Any]:
        """Request a fail-closed spoken confirmation from the operator on the host mic."""
        _write_stderr(
            f"[noca-voice] Confirm action: {action_summary}\n"
            "[noca-voice] Say one of: approve / confirm / yes  OR  "
            f"deny / reject / no / cancel (timeout: {timeout_seconds}s)"
        )
        if listen_fn is not None:
            result = await listen_fn(action_summary, timeout_seconds)
        else:
            # Disable dev-term normalization so exact confirmation grammar stays intact.
            result = await _default_listen(
                timeout_seconds,
                normalize=False,
                settings=resolved,
            )
        confirmation: ConfirmResult = classify_confirmation(
            result.text,
            timed_out=result.timed_out,
        )
        return confirmation.model_dump()

    return server


def run_mcp_stdio_server(settings: Settings | None = None) -> None:
    """Instantiate the MCP server and serve it over stdio transport."""
    server = create_mcp_server(settings=settings)
    server.run(transport="stdio")


__all__ = ["create_mcp_server", "run_mcp_stdio_server"]
