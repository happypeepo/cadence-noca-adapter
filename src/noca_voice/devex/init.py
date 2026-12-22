"""One-command plug-and-play bootstrap for noca-voice-ingress."""

from __future__ import annotations

import hashlib
import hmac
import importlib
import posixpath
import shutil
import sys
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from noca_voice.config import Settings, load_settings, resolve_model_spec
from noca_voice.types import ModelSpec

BM25_MCP_SUMMARY = (
    "Local voice ingress MCP server running on the operator host with microphone capture "
    "and offline speech-to-text (ASR) transcription. Use voice_listen to capture spoken "
    "instructions or clarify ambiguous tasks from the operator, and use voice_confirm to "
    "obtain spoken confirmation and explicit human approval before sensitive, irreversible, "
    "or destructive actions. Audio stays strictly local on the operator host; no audio "
    "devices or cloud APIs are accessed inside the sandbox."
)

_HASH_CHUNK_BYTES = 1024 * 1024


class InitReport(BaseModel):
    """Structured result returned by :func:`run_init`."""

    sandbox: str | None = None
    model_path: Path
    mic_ok: bool
    mic_detail: str
    mcp_added: bool = False
    mcp_synced: bool = False
    mcp_checked: bool = False
    skill_uploaded: bool = False
    steps: list[str] = Field(default_factory=list)


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> bool:
    """Verify a file's streaming SHA-256 digest against ``expected_sha256``."""
    if not path.is_file():
        return False
    actual = _compute_sha256(path)
    return hmac.compare_digest(actual.lower(), expected_sha256.strip().lower())


def _verify_or_remove(path: Path, expected_sha256: str, label: str) -> None:
    actual = _compute_sha256(path)
    if not hmac.compare_digest(actual.lower(), expected_sha256.strip().lower()):
        path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {label} {path}: expected {expected_sha256}, got {actual}"
        )


def _default_download_file(url: str, dest: Path, expected_sha256: str) -> Path:
    import httpx

    temp_path = dest.with_name(f"{dest.name}.part")
    digest = hashlib.sha256()
    try:
        with httpx.stream("GET", url, follow_redirects=True) as response:
            response.raise_for_status()
            with temp_path.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=_HASH_CHUNK_BYTES):
                    handle.write(chunk)
                    digest.update(chunk)
        actual = digest.hexdigest()
        if not hmac.compare_digest(actual.lower(), expected_sha256.strip().lower()):
            temp_path.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for downloaded file {dest.name}: "
                f"expected {expected_sha256}, got {actual}"
            )
        temp_path.replace(dest)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return dest


def ensure_model_weights(
    cache_dir: Path,
    spec: ModelSpec,
    *,
    download_fn: Callable[[ModelSpec, Path], Path] | None = None,
    file_download_fn: Callable[[str, Path, str], Path] | None = None,
    skip_download: bool = False,
) -> Path:
    """Ensure the model cache directory, primary weights, and supporting files match SHA-256.

    Corrupted existing or downloaded weight and supporting files are deleted before raising
    :class:`ValueError` so invalid bytes are never left on disk silently.
    """
    target_dir = cache_dir.expanduser() / spec.variant
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / spec.filename

    if skip_download:
        return target_path

    if target_path.is_file():
        _verify_or_remove(target_path, spec.sha256, "existing model file")
        primary_path = target_path
    elif file_download_fn is not None:
        downloaded_path = file_download_fn(spec.url, target_path, spec.sha256)
        if not downloaded_path.is_file():
            raise ValueError(
                f"Model download did not produce expected file for {spec.filename}: "
                f"{downloaded_path}"
            )
        _verify_or_remove(downloaded_path, spec.sha256, "downloaded model file")
        primary_path = downloaded_path
    elif download_fn is not None:
        downloaded_path = download_fn(spec, target_path)
        if not downloaded_path.is_file():
            raise ValueError(
                f"Model download did not produce expected file for {spec.filename}: "
                f"{downloaded_path}"
            )
        _verify_or_remove(downloaded_path, spec.sha256, "downloaded model file")
        primary_path = downloaded_path
    else:
        primary_path = _default_download_file(spec.url, target_path, spec.sha256)

    for filename, expected_sha in spec.supporting_files.items():
        dest = target_dir / filename
        if dest.is_file():
            _verify_or_remove(dest, expected_sha, f"existing supporting file {filename}")
        elif file_download_fn is not None:
            downloaded_support = file_download_fn(
                spec.supporting_file_url(filename),
                dest,
                expected_sha,
            )
            if not downloaded_support.is_file():
                raise ValueError(
                    f"Supporting file download did not produce expected file for {filename}: "
                    f"{downloaded_support}"
                )
            _verify_or_remove(
                downloaded_support,
                expected_sha,
                f"downloaded supporting file {filename}",
            )
        elif download_fn is None:
            _default_download_file(spec.supporting_file_url(filename), dest, expected_sha)

    return primary_path


def resolve_skill_dir() -> Path:
    """Locate the ``noca-voice-ingress`` skill directory from repo checkout or wheel bundle."""
    repo_skill_dir = Path(__file__).resolve().parents[3] / "skills" / "noca-voice-ingress"
    if (repo_skill_dir / "SKILL.md").is_file():
        return repo_skill_dir

    bundled_ref = resources.files("noca_voice").joinpath("_bundled_skills", "noca-voice-ingress")
    bundled_path = Path(str(bundled_ref))
    if (bundled_path / "SKILL.md").is_file():
        return bundled_path

    raise FileNotFoundError(
        "Could not locate noca-voice-ingress/SKILL.md in repository checkout or bundled package"
    )


# noca-voice is not on PyPI: a bare `uvx noca-voice` would run whatever claims that name.
INSTALL_SOURCE = "git+https://github.com/happypeepo/cadence-noca-adapter.git"
INSTALL_COMMAND = f"uv tool install {INSTALL_SOURCE}"
UVX_ARGS = ("--from", INSTALL_SOURCE, "noca-voice")


def resolve_executable_path() -> str:
    """Resolve the installed ``noca-voice`` entry point, falling back to ``sys.executable``."""
    found = shutil.which("noca-voice")
    if found:
        return found
    return sys.executable


def is_ephemeral_uvx_path(executable: str) -> bool:
    """Return ``True`` if ``executable`` points into an ephemeral ``uvx`` or ``/tmp/`` path."""
    normalized = posixpath.normpath(executable.replace("\\", "/"))
    return (
        "uv/archive-v" in normalized
        or ".cache/uv/archive" in normalized
        or normalized.startswith("/tmp/")
        or normalized.startswith("/private/tmp/")
    )


def resolve_mcp_command(
    executable_override: str | None = None,
) -> tuple[str, tuple[str, ...], str | None]:
    """Resolve a persistent ``(command, args, warning)`` tuple for host MCP registration."""
    if executable_override is not None:
        return executable_override, ("mcp-serve",), None

    found = shutil.which("noca-voice")
    if found and not is_ephemeral_uvx_path(found):
        return found, ("mcp-serve",), None

    uvx_bin = shutil.which("uvx")
    if uvx_bin:
        if found:
            warning = (
                "Detected ephemeral uvx path; registering a uvx launch from GitHub. "
                f"Tip: run '{INSTALL_COMMAND}' for faster offline startup."
            )
        else:
            warning = (
                "'noca-voice' was not found on PATH; registering a uvx launch from GitHub. "
                f"Tip: run '{INSTALL_COMMAND}' for faster offline startup."
            )
        return uvx_bin, (*UVX_ARGS, "mcp-serve"), warning

    fallback = resolve_executable_path()
    if found:
        warning = (
            f"Detected ephemeral uvx path '{found}', and 'uvx' was not found on PATH. "
            f"Tip: run '{INSTALL_COMMAND}' for a persistent installation."
        )
    else:
        warning = (
            f"'noca-voice' and 'uvx' were not found on PATH; falling back to '{fallback}'. "
            f"Tip: run '{INSTALL_COMMAND}' for a persistent installation."
        )
    return fallback, ("mcp-serve",), warning


def _is_already_exists_error(exc: Exception) -> bool:
    return "already exists" in str(exc).lower()


def extract_sandbox_name(entry: Any) -> str | None:
    """Extract a sandbox name from a ``SandboxInfo``, dict, or string entry."""
    if isinstance(entry, str):
        cleaned = entry.strip()
        return cleaned or None
    if isinstance(entry, dict):
        raw = entry.get("name")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return None
    raw_attr = getattr(entry, "name", None)
    if isinstance(raw_attr, str) and raw_attr.strip():
        return raw_attr.strip()
    return None


def _default_mic_check() -> tuple[bool, str]:
    from noca_voice.core.audio import check_microphone_access

    return check_microphone_access()


def _default_noca_cli() -> Any:
    from noca_voice.bridge.noca_cli import NocaCLI

    return NocaCLI()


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


async def run_init(
    settings: Settings | None = None,
    *,
    sandbox: str | None = None,
    skip_download: bool = False,
    cli: Any | None = None,
    mic_check_fn: Callable[[], tuple[bool, str]] | None = None,
    download_fn: Callable[[ModelSpec, Path], Path] | None = None,
    file_download_fn: Callable[[str, Path, str], Path] | None = None,
    skill_dir: Path | None = None,
    executable_path: str | None = None,
) -> InitReport:
    """Bootstrap model cache, microphone check, host MCP registration, and sandbox sync."""
    cfg = settings if settings is not None else load_settings()
    spec = resolve_model_spec(cfg.model_variant)
    steps: list[str] = []

    # 1. Ensure model cache directory, weights, and supporting files.
    model_path = ensure_model_weights(
        cfg.model_cache_dir,
        spec,
        download_fn=download_fn,
        file_download_fn=file_download_fn,
        skip_download=skip_download,
    )
    if skip_download:
        steps.append(f"Prepared model cache directory for {spec.variant} at {model_path.parent}")
    else:
        steps.append(f"Verified model weights for {spec.variant} at {model_path}")

    runtime_ok, runtime_detail = _default_runtime_check(cfg)
    steps.append(f"Checked ASR runtime ({'ok' if runtime_ok else 'MISSING'}): {runtime_detail}")

    # 2. Check microphone access.
    check_mic = mic_check_fn if mic_check_fn is not None else _default_mic_check
    mic_ok, mic_detail = check_mic()
    steps.append(f"Checked microphone access ({'ok' if mic_ok else 'unavailable'}): {mic_detail}")

    # 3. Resolve or auto-detect active NOCA sandbox.
    resolved_cli = cli if cli is not None else _default_noca_cli()
    resolved_sandbox = sandbox.strip() if sandbox and sandbox.strip() else None
    if resolved_sandbox is None:
        sandboxes = await resolved_cli.sandbox_list()
        if sandboxes:
            resolved_sandbox = extract_sandbox_name(sandboxes[0])
        if resolved_sandbox is not None:
            steps.append(f"Auto-detected active sandbox: {resolved_sandbox}")
        else:
            steps.append("No active sandbox found; skipping sandbox-scoped sync, check, and upload")
    else:
        steps.append(f"Using specified sandbox: {resolved_sandbox}")

    # 4. Register host-placed MCP server with BM25-optimized summary.
    mcp_cmd, mcp_args, mcp_warning = resolve_mcp_command(executable_path)
    if mcp_warning is not None:
        steps.append(mcp_warning)
    await resolved_cli.mcp_add(
        "voice-ingress",
        command=mcp_cmd,
        args=mcp_args,
        summary=BM25_MCP_SUMMARY,
        execution_host="host",
        replace=True,
    )
    mcp_added = True
    cmd_display = " ".join((mcp_cmd, *mcp_args))
    steps.append(f"Registered host MCP server 'voice-ingress' using {cmd_display}")

    # 5. Sync MCP catalog, verify connectivity, and upload Agent Skill if a sandbox is known.
    mcp_synced = False
    mcp_checked = False
    skill_uploaded = False
    if resolved_sandbox is not None:
        await resolved_cli.sandbox_mcp_sync(resolved_sandbox)
        mcp_synced = True
        steps.append(f"Synced MCP catalog to sandbox '{resolved_sandbox}'")

        await resolved_cli.mcp_check("voice-ingress", sandbox=resolved_sandbox)
        mcp_checked = True
        steps.append(f"Verified MCP server 'voice-ingress' in sandbox '{resolved_sandbox}'")

        resolved_skill_dir = skill_dir if skill_dir is not None else resolve_skill_dir()
        try:
            await resolved_cli.sandbox_skill_upload(resolved_sandbox, resolved_skill_dir)
        except Exception as exc:
            if _is_already_exists_error(exc):
                skill_uploaded = True
                steps.append(
                    f"Skill 'noca-voice-ingress' already installed in sandbox "
                    f"'{resolved_sandbox}' (kept existing)"
                )
            else:
                raise
        else:
            skill_uploaded = True
            steps.append(
                f"Uploaded skill from {resolved_skill_dir} to sandbox '{resolved_sandbox}'"
            )

    return InitReport(
        sandbox=resolved_sandbox,
        model_path=model_path,
        mic_ok=mic_ok,
        mic_detail=mic_detail,
        mcp_added=mcp_added,
        mcp_synced=mcp_synced,
        mcp_checked=mcp_checked,
        skill_uploaded=skill_uploaded,
        steps=steps,
    )


__all__ = [
    "BM25_MCP_SUMMARY",
    "InitReport",
    "ensure_model_weights",
    "extract_sandbox_name",
    "is_ephemeral_uvx_path",
    "resolve_executable_path",
    "resolve_mcp_command",
    "resolve_skill_dir",
    "run_init",
    "verify_sha256",
]
