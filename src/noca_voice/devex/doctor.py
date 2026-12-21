"""Environment doctor checking mic, weights, NOCA CLI, loopback port, and MCP registry."""

from __future__ import annotations

import importlib
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from noca_voice.config import Settings, load_settings, resolve_model_spec
from noca_voice.devex.init import (
    BM25_MCP_SUMMARY,
    _is_already_exists_error,
    extract_sandbox_name,
    is_ephemeral_uvx_path,
    resolve_mcp_command,
    resolve_skill_dir,
)

DEFAULT_NOCA_MCP_REGISTRY_PATH = Path("~/.noca/mcp/servers.yaml")
_SERVER_NAME = "voice-ingress"
_REQUIRED_ARG = "mcp-serve"
_VALID_ARGS: frozenset[tuple[str, ...]] = frozenset(
    {
        (_REQUIRED_ARG,),
        ("noca-voice", _REQUIRED_ARG),
    }
)


class CheckResult(BaseModel):
    """Outcome for a single doctor diagnostic check."""

    name: str
    ok: bool
    detail: str
    fixed: bool = False


class DoctorReport(BaseModel):
    """Aggregated doctor report across all system checks."""

    checks: list[CheckResult]

    @property
    def all_ok(self) -> bool:
        """Return ``True`` only when every diagnostic check passed."""
        return all(check.ok for check in self.checks)


def _default_mic_check() -> tuple[bool, str]:
    from noca_voice.core.audio import check_microphone_access

    return check_microphone_access()


def _default_runtime_check(settings: Settings) -> tuple[bool, str]:
    if settings.backend == "mock":
        return True, "Mock backend configured (no local ASR runtime required)"
    try:
        module = importlib.import_module("noca_voice.core.cadence_runtime")
    except ImportError as exc:
        return False, f"Cadence runtime module unavailable: {exc}"
    ok, detail = module.detect_available_runtime(
        resolve_model_spec(settings.model_variant),
        mlx_host_bin=settings.cadence_mlx_host_bin,
        gguf_host_bin=settings.cadence_gguf_host_bin,
    )
    return bool(ok), str(detail)


def _default_noca_cli() -> Any:
    from noca_voice.bridge.noca_cli import NocaCLI

    return NocaCLI()


def _probe_loopback_port(host: str, port: int) -> tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True, f"Listener active on {host}:{port}"
    except OSError:
        pass

    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        return True, f"Port {host}:{port} is available"
    except OSError as exc:
        return False, f"Port {host}:{port} unavailable: {exc}"


def _find_voice_ingress_entry(data: Any) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None

    for container_key in ("servers", "mcp_servers"):
        container = data.get(container_key)
        if isinstance(container, dict):
            entry = container.get(_SERVER_NAME)
            if isinstance(entry, dict):
                return entry
        elif isinstance(container, list):
            for item in container:
                if isinstance(item, dict) and item.get("name") == _SERVER_NAME:
                    return item

    direct = data.get(_SERVER_NAME)
    if isinstance(direct, dict):
        return direct

    return None


def _check_mcp_registry(registry_path: Path) -> tuple[bool, str]:
    if not registry_path.is_file():
        return False, f"MCP registry file not found: {registry_path}"

    try:
        raw_text = registry_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        return False, f"Failed to parse MCP registry {registry_path}: {exc}"

    entry = _find_voice_ingress_entry(data)
    if entry is None:
        return False, f"'{_SERVER_NAME}' is not registered in {registry_path}"

    exec_host = entry.get("execution_host")
    if exec_host != "host":
        return (
            False,
            f"'{_SERVER_NAME}' has execution_host={exec_host!r}, expected 'host'",
        )

    args = entry.get("args")
    if not isinstance(args, (list, tuple)) or tuple(args) not in _VALID_ARGS:
        return (
            False,
            f"'{_SERVER_NAME}' args {args!r} must be ['mcp-serve'] or ['noca-voice', 'mcp-serve']",
        )

    command = entry.get("command")
    if isinstance(command, str) and is_ephemeral_uvx_path(command):
        return (
            False,
            f"'{_SERVER_NAME}' uses ephemeral uvx path '{command}'; "
            "run 'noca-voice doctor --fix' or 'uv tool install noca-voice'",
        )

    return (
        True,
        f"'{_SERVER_NAME}' registered in {registry_path} (execution_host=host, args={list(args)})",
    )


def _check_model_weights(settings: Settings) -> CheckResult:
    spec = resolve_model_spec(settings.model_variant)
    model_dir = settings.model_cache_dir / spec.variant
    weight_path = model_dir / spec.filename
    if not model_dir.is_dir():
        return CheckResult(
            name="model_weights",
            ok=False,
            detail=(
                f"Model cache directory {model_dir} and weights {spec.filename} "
                "are missing (run 'noca-voice init')"
            ),
        )

    missing: list[str] = []
    if not weight_path.is_file():
        missing.append(spec.filename)
    for filename in spec.supporting_files:
        if not (model_dir / filename).is_file():
            missing.append(filename)

    if not missing:
        support_count = len(spec.supporting_files)
        detail = (
            f"Found {spec.variant} weights at {weight_path} (+{support_count} supporting files)"
            if support_count
            else f"Found {spec.variant} weights at {weight_path}"
        )
        return CheckResult(name="model_weights", ok=True, detail=detail)

    missing_list = ", ".join(missing)
    return CheckResult(
        name="model_weights",
        ok=False,
        detail=(
            f"Model directory {model_dir} is missing required file(s): "
            f"{missing_list} (run 'noca-voice init')"
        ),
    )


async def run_doctor(
    settings: Settings | None = None,
    *,
    fix: bool = False,
    sandbox: str | None = None,
    noca_mcp_registry_path: Path | None = None,
    cli: Any | None = None,
    mic_check_fn: Callable[[], tuple[bool, str]] | None = None,
    runtime_check_fn: Callable[[], tuple[bool, str]] | None = None,
    port_check_fn: Callable[[str, int], bool] | None = None,
    skill_dir: Path | None = None,
    executable_path: str | None = None,
) -> DoctorReport:
    """Run local health diagnostics and optionally repair MCP registration."""
    cfg = settings if settings is not None else load_settings()
    checks: list[CheckResult] = []

    # 1. Microphone access.
    check_mic = mic_check_fn if mic_check_fn is not None else _default_mic_check
    mic_ok, mic_detail = check_mic()
    checks.append(CheckResult(name="microphone", ok=mic_ok, detail=mic_detail))

    # 2. Model cache directory, weights, and supporting files.
    checks.append(_check_model_weights(cfg))

    # 3. Local ASR runtime availability.
    if runtime_check_fn is not None:
        rt_ok, rt_detail = runtime_check_fn()
    else:
        rt_ok, rt_detail = _default_runtime_check(cfg)
    checks.append(CheckResult(name="asr_runtime", ok=rt_ok, detail=rt_detail))

    # 4. NOCA CLI binary and version.
    resolved_cli = cli if cli is not None else _default_noca_cli()
    try:
        version_text = await resolved_cli.version()
        checks.append(
            CheckResult(
                name="noca_cli",
                ok=True,
                detail=f"noca {str(version_text).strip()}".strip(),
            )
        )
    except Exception as exc:
        checks.append(
            CheckResult(
                name="noca_cli",
                ok=False,
                detail=f"noca CLI unavailable: {exc}",
            )
        )

    # 5. Loopback host:port status.
    if port_check_fn is not None:
        port_ok = port_check_fn(cfg.host, cfg.port)
        port_detail = (
            f"Loopback endpoint {cfg.host}:{cfg.port} ready"
            if port_ok
            else f"Loopback endpoint {cfg.host}:{cfg.port} unavailable"
        )
    else:
        port_ok, port_detail = _probe_loopback_port(cfg.host, cfg.port)
    checks.append(CheckResult(name="loopback_port", ok=port_ok, detail=port_detail))

    # 6. ~/.noca/mcp/servers.yaml registration (+ optional auto-repair).
    registry_path = (
        noca_mcp_registry_path
        if noca_mcp_registry_path is not None
        else DEFAULT_NOCA_MCP_REGISTRY_PATH
    ).expanduser()
    mcp_ok, mcp_detail = _check_mcp_registry(registry_path)
    mcp_fixed = False

    if not mcp_ok and fix:
        try:
            resolved_sandbox = sandbox.strip() if sandbox and sandbox.strip() else None
            if resolved_sandbox is None:
                sandboxes = await resolved_cli.sandbox_list()
                if sandboxes:
                    resolved_sandbox = extract_sandbox_name(sandboxes[0])

            mcp_cmd, mcp_args, mcp_warning = resolve_mcp_command(executable_path)
            await resolved_cli.mcp_add(
                _SERVER_NAME,
                command=mcp_cmd,
                args=mcp_args,
                summary=BM25_MCP_SUMMARY,
                execution_host="host",
                replace=True,
            )
            repaired_steps = ["mcp_add"]

            if resolved_sandbox is not None:
                await resolved_cli.sandbox_mcp_sync(resolved_sandbox)
                repaired_steps.append(f"sandbox_mcp_sync({resolved_sandbox})")
                await resolved_cli.mcp_check(_SERVER_NAME, sandbox=resolved_sandbox)
                repaired_steps.append(f"mcp_check({resolved_sandbox})")
                resolved_skill_dir = skill_dir if skill_dir is not None else resolve_skill_dir()
                try:
                    await resolved_cli.sandbox_skill_upload(resolved_sandbox, resolved_skill_dir)
                except Exception as exc:
                    if _is_already_exists_error(exc):
                        repaired_steps.append(
                            f"sandbox_skill_upload({resolved_sandbox}, kept existing)"
                        )
                    else:
                        raise
                else:
                    repaired_steps.append(f"sandbox_skill_upload({resolved_sandbox})")

            mcp_ok = True
            mcp_fixed = True
            mcp_detail = f"Repaired '{_SERVER_NAME}' via {', '.join(repaired_steps)}"
            if mcp_warning is not None:
                mcp_detail = f"{mcp_detail}; {mcp_warning}"
        except Exception as exc:
            mcp_detail = f"{mcp_detail}; auto-fix failed: {exc}"

    checks.append(
        CheckResult(
            name="noca_mcp_registry",
            ok=mcp_ok,
            detail=mcp_detail,
            fixed=mcp_fixed,
        )
    )

    return DoctorReport(checks=checks)


__all__ = [
    "CheckResult",
    "DEFAULT_NOCA_MCP_REGISTRY_PATH",
    "DoctorReport",
    "run_doctor",
]
