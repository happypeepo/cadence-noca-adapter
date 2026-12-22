"""OS background service unit generators and install/uninstall helpers."""

from __future__ import annotations

import plistlib
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from noca_voice.devex.init import UVX_ARGS, is_ephemeral_uvx_path, resolve_executable_path

LAUNCHD_LABEL = "com.noca-voice.daemon"
SYSTEMD_UNIT_NAME = "noca-voice.service"


def resolve_service_command(
    executable: str | None = None,
    args: Sequence[str] = ("daemon",),
) -> tuple[str, tuple[str, ...]]:
    """Resolve a persistent ``(executable, args)`` pair for background OS services."""
    if executable is not None:
        return executable, tuple(args)

    found = shutil.which("noca-voice")
    if found and not is_ephemeral_uvx_path(found):
        return found, tuple(args)

    uvx_bin = shutil.which("uvx")
    if uvx_bin:
        return uvx_bin, (*UVX_ARGS, *args)

    return resolve_executable_path(), tuple(args)


def _quote_systemd_token(token: str) -> str:
    needs_quoting = not token or any(ch.isspace() or ch in {'"', "\\", "'"} for ch in token)
    escaped = token.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    if needs_quoting:
        return f'"{escaped}"'
    return escaped


def render_launchd_plist(
    executable: str,
    *,
    args: Sequence[str] = ("daemon",),
    log_dir: Path | None = None,
) -> str:
    """Render a valid macOS ``launchd`` LaunchAgent plist for the daemon."""
    resolved_log_dir = (
        log_dir if log_dir is not None else Path("~/Library/Logs/noca-voice")
    ).expanduser()
    payload: dict[str, object] = {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": [executable, *args],
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": str(resolved_log_dir / "noca-voice.out.log"),
        "StandardErrorPath": str(resolved_log_dir / "noca-voice.err.log"),
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=False).decode("utf-8")


def render_systemd_unit(
    executable: str,
    *,
    args: Sequence[str] = ("daemon",),
) -> str:
    """Render a Linux ``systemd --user`` service unit for the daemon."""
    exec_parts = [_quote_systemd_token(executable), *(_quote_systemd_token(a) for a in args)]
    exec_start = " ".join(exec_parts)
    return (
        "[Unit]\n"
        "Description=noca-voice-ingress local voice daemon for NVIDIA NOCA\n"
        "After=default.target\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exec_start}\n"
        "Restart=on-failure\n"
        "RestartSec=3\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def _resolve_service_target(
    platform_name: str | None,
    home_dir: Path | None,
) -> tuple[str, Path, Path]:
    plat = (platform_name if platform_name is not None else sys.platform).lower()
    home = (home_dir if home_dir is not None else Path.home()).expanduser()
    if plat == "darwin":
        target = home / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
        return "darwin", home, target
    if plat.startswith("linux"):
        target = home / ".config" / "systemd" / "user" / SYSTEMD_UNIT_NAME
        return "linux", home, target
    raise ValueError(f"Unsupported platform {plat!r}; supported platforms are 'darwin' and 'linux'")


def install_service(
    *,
    platform_name: str | None = None,
    home_dir: Path | None = None,
    executable: str | None = None,
    args: Sequence[str] = ("daemon",),
) -> Path:
    """Write the OS background service definition and return its path."""
    plat, home, service_path = _resolve_service_target(platform_name, home_dir)
    exe, resolved_args = resolve_service_command(executable, args=args)
    service_path.parent.mkdir(parents=True, exist_ok=True)

    if plat == "darwin":
        log_dir = home / "Library" / "Logs" / "noca-voice"
        log_dir.mkdir(parents=True, exist_ok=True)
        content = render_launchd_plist(exe, args=resolved_args, log_dir=log_dir)
    else:
        content = render_systemd_unit(exe, args=resolved_args)

    service_path.write_text(content, encoding="utf-8")
    return service_path


def uninstall_service(
    *,
    platform_name: str | None = None,
    home_dir: Path | None = None,
) -> tuple[Path, bool]:
    """Remove the OS background service definition if present."""
    _, _, service_path = _resolve_service_target(platform_name, home_dir)
    if service_path.exists() or service_path.is_symlink():
        service_path.unlink()
        return service_path, True
    return service_path, False


__all__ = [
    "LAUNCHD_LABEL",
    "SYSTEMD_UNIT_NAME",
    "install_service",
    "render_launchd_plist",
    "render_systemd_unit",
    "resolve_service_command",
    "uninstall_service",
]
