"""Opt-in post-ASR developer terminology normalizer."""

from __future__ import annotations

import re

_NOCA_RE = re.compile(r"\b(?:no[\s-]+ka|noka)\b", flags=re.IGNORECASE)
_DASH_DASH_ARG_RE = re.compile(r"\bdash\s+dash\s+(?=[A-Za-z0-9_])", flags=re.IGNORECASE)
_DASH_DASH_STANDALONE_RE = re.compile(r"\bdash\s+dash\b", flags=re.IGNORECASE)
_UNIX_SLASH_PREFIX_RE = re.compile(
    r"\bslash\s+(?P<prefix>tmp|var|etc|usr|app|home|sandbox|opt|v1)\b",
    flags=re.IGNORECASE,
)
_UVX_RE = re.compile(r"\buv\s+x\b", flags=re.IGNORECASE)
_MCP_RE = re.compile(r"\bm\s+c\s+p\b", flags=re.IGNORECASE)
_SSE_RE = re.compile(r"\bs\s+s\s+e\b", flags=re.IGNORECASE)


def _replace_unix_prefix(match: re.Match[str]) -> str:
    return f"/{match.group('prefix').lower()}"


def normalize_dev_transcript(text: str, enabled: bool = True) -> str:
    """Normalize common spoken developer terms when ``enabled`` is True.

    Returns ``text`` verbatim when ``enabled`` is False.
    """
    if not enabled:
        return text

    result = _NOCA_RE.sub("noca", text)
    result = _DASH_DASH_ARG_RE.sub("--", result)
    result = _DASH_DASH_STANDALONE_RE.sub("--", result)
    result = _UNIX_SLASH_PREFIX_RE.sub(_replace_unix_prefix, result)
    result = _UVX_RE.sub("uvx", result)
    result = _MCP_RE.sub("mcp", result)
    result = _SSE_RE.sub("sse", result)
    return result


__all__ = ["normalize_dev_transcript"]
