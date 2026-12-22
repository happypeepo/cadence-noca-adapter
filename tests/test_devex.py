"""Tests for plug-and-play DevEx init, mic diagnostic, doctor, and OS service manager."""

from __future__ import annotations

import hashlib
import plistlib
import resource
import shutil
import sys
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
import yaml
from rich.console import Console

from noca_voice.config import MODEL_SPECS, Settings
from noca_voice.core import cadence_runtime
from noca_voice.devex import (
    BM25_MCP_SUMMARY,
    LAUNCHD_LABEL,
    SYSTEMD_UNIT_NAME,
    ensure_model_weights,
    get_process_rss_mb,
    install_service,
    is_ephemeral_uvx_path,
    render_launchd_plist,
    render_systemd_unit,
    render_vu_bar,
    resolve_executable_path,
    resolve_mcp_command,
    resolve_service_command,
    resolve_skill_dir,
    run_doctor,
    run_init,
    run_test_mic,
    uninstall_service,
    verify_sha256,
)
from noca_voice.devex.init import INSTALL_COMMAND, INSTALL_SOURCE
from noca_voice.types import ModelSpec, TranscriptResult


class _FakeSandbox:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeCLI:
    def __init__(
        self,
        *,
        sandboxes: list[Any] | None = None,
        version_text: str = "1.2.3",
        fail_mcp_add: bool = False,
        fail_version: bool = False,
        skill_upload_error: Exception | None = None,
    ) -> None:
        self.sandboxes = sandboxes if sandboxes is not None else []
        self.version_text = version_text
        self.fail_mcp_add = fail_mcp_add
        self.fail_version = fail_version
        self.skill_upload_error = skill_upload_error
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def version(self) -> str:
        self.calls.append(("version", (), {}))
        if self.fail_version:
            raise FileNotFoundError("noca binary not found")
        return self.version_text

    async def sandbox_list(self) -> list[Any]:
        self.calls.append(("sandbox_list", (), {}))
        return list(self.sandboxes)

    async def mcp_add(
        self,
        name: str,
        *,
        command: str,
        args: tuple[str, ...] = (),
        summary: str,
        execution_host: str = "host",
        replace: bool = True,
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "mcp_add",
                (name,),
                {
                    "command": command,
                    "args": args,
                    "summary": summary,
                    "execution_host": execution_host,
                    "replace": replace,
                },
            )
        )
        if self.fail_mcp_add:
            raise RuntimeError("noca mcp add failed")
        return {"ok": True}

    async def sandbox_mcp_sync(self, sandbox: str) -> dict[str, Any]:
        self.calls.append(("sandbox_mcp_sync", (sandbox,), {}))
        return {"ok": True}

    async def mcp_check(self, name: str, *, sandbox: str | None = None) -> dict[str, Any]:
        self.calls.append(("mcp_check", (name,), {"sandbox": sandbox}))
        return {"ok": True}

    async def sandbox_skill_upload(self, sandbox: str, skill_dir: Path) -> dict[str, Any]:
        self.calls.append(("sandbox_skill_upload", (sandbox, skill_dir), {}))
        if self.skill_upload_error is not None:
            raise self.skill_upload_error
        return {"ok": True}


def _make_spec(payload: bytes, filename: str = "test-model.gguf") -> ModelSpec:
    digest = hashlib.sha256(payload).hexdigest()
    return ModelSpec(
        variant="nano-q3-gguf",
        repo_id="example/test-model",
        filename=filename,
        url="https://example.invalid/test-model.gguf",
        sha256=digest,
        size_bytes=len(payload),
        license="Apache-2.0",
    )


def _write_valid_registry(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "servers": {
            "voice-ingress": {
                "command": "/usr/local/bin/noca-voice",
                "args": ["mcp-serve"],
                "execution_host": "host",
                "summary": BM25_MCP_SUMMARY,
            }
        }
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_bm25_mcp_summary_length_and_keywords() -> None:
    assert 0 < len(BM25_MCP_SUMMARY) <= 600
    required_keywords = [
        "voice",
        "microphone",
        "speech-to-text",
        "ASR",
        "spoken confirmation",
        "human approval",
        "operator host",
        "voice_listen",
        "voice_confirm",
        "local",
    ]
    lowered = BM25_MCP_SUMMARY.lower()
    for keyword in required_keywords:
        assert keyword.lower() in lowered, f"Missing keyword: {keyword}"
    assert "ASR" in BM25_MCP_SUMMARY
    assert "voice_listen" in BM25_MCP_SUMMARY
    assert "voice_confirm" in BM25_MCP_SUMMARY


def test_verify_sha256_valid_mismatch_and_missing(tmp_path: Path) -> None:
    payload = b"cadence-weights-payload"
    expected = hashlib.sha256(payload).hexdigest()
    target = tmp_path / "weights.bin"
    target.write_bytes(payload)

    assert verify_sha256(target, expected) is True
    assert verify_sha256(target, f"  {expected.upper()}  ") is True
    assert verify_sha256(target, "0" * 64) is False
    assert verify_sha256(tmp_path / "does-not-exist.bin", expected) is False


def test_ensure_model_weights_skip_download(tmp_path: Path) -> None:
    spec = MODEL_SPECS["nano-q3-gguf"]
    called = False

    def fail_download(_spec: ModelSpec, _dest: Path) -> Path:
        nonlocal called
        called = True
        raise AssertionError("download_fn must not be called when skip_download=True")

    path = ensure_model_weights(tmp_path, spec, download_fn=fail_download, skip_download=True)
    assert called is False
    assert path == tmp_path / spec.variant / spec.filename
    assert path.parent.is_dir()


def test_ensure_model_weights_existing_valid_and_corrupt(tmp_path: Path) -> None:
    payload = b"verified-model-bytes"
    spec = _make_spec(payload)
    target = tmp_path / spec.variant / spec.filename
    target.parent.mkdir(parents=True)
    target.write_bytes(payload)

    def fail_download(_spec: ModelSpec, _dest: Path) -> Path:
        raise AssertionError("Should reuse valid cached file")

    assert ensure_model_weights(tmp_path, spec, download_fn=fail_download) == target

    target.write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_model_weights(tmp_path, spec, download_fn=fail_download)
    assert not target.exists()


def test_ensure_model_weights_download_success_and_mismatch(tmp_path: Path) -> None:
    payload = b"freshly-downloaded-model"
    spec = _make_spec(payload)

    def good_download(_spec: ModelSpec, dest: Path) -> Path:
        dest.write_bytes(payload)
        return dest

    result = ensure_model_weights(tmp_path / "good", spec, download_fn=good_download)
    assert result == tmp_path / "good" / spec.variant / spec.filename
    assert result.read_bytes() == payload

    bad_dest_holder: list[Path] = []

    def bad_download(_spec: ModelSpec, dest: Path) -> Path:
        dest.write_bytes(b"tampered")
        bad_dest_holder.append(dest)
        return dest

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_model_weights(tmp_path / "bad", spec, download_fn=bad_download)
    assert bad_dest_holder and not bad_dest_holder[0].exists()

    def missing_download(_spec: ModelSpec, dest: Path) -> Path:
        return dest

    with pytest.raises(ValueError, match="did not produce"):
        ensure_model_weights(tmp_path / "missing", spec, download_fn=missing_download)


def _make_mlx_spec_with_payloads() -> tuple[ModelSpec, dict[str, bytes]]:
    base = MODEL_SPECS["nano-q3-mlx"]
    payloads: dict[str, bytes] = {base.filename: b"primary-mlx-weights"}
    supporting_hashes: dict[str, str] = {}
    for filename in base.supporting_files:
        data = f"support-bytes:{filename}".encode()
        payloads[filename] = data
        supporting_hashes[filename] = hashlib.sha256(data).hexdigest()
    spec = base.model_copy(
        update={
            "sha256": hashlib.sha256(payloads[base.filename]).hexdigest(),
            "size_bytes": len(payloads[base.filename]),
            "supporting_files": supporting_hashes,
        }
    )
    return spec, payloads


def test_ensure_model_weights_downloads_and_verifies_all_supporting_files(tmp_path: Path) -> None:
    assert len(MODEL_SPECS["nano-q3-mlx"].supporting_files) == 7
    spec, payloads = _make_mlx_spec_with_payloads()
    downloaded_calls: list[tuple[str, str, str]] = []

    def fake_file_download(url: str, dest: Path, expected_sha: str) -> Path:
        downloaded_calls.append((url, dest.name, expected_sha))
        dest.write_bytes(payloads[dest.name])
        return dest

    result = ensure_model_weights(tmp_path, spec, file_download_fn=fake_file_download)
    model_dir = tmp_path / spec.variant
    assert result == model_dir / spec.filename
    assert len(downloaded_calls) == 8
    expected_calls = [
        (spec.url, spec.filename, spec.sha256),
        *[
            (spec.supporting_file_url(name), name, sha)
            for name, sha in spec.supporting_files.items()
        ],
    ]
    assert downloaded_calls == expected_calls
    for filename, data in payloads.items():
        assert (model_dir / filename).read_bytes() == data

    def fail_if_called(_url: str, _dest: Path, _sha: str) -> Path:
        raise AssertionError("Should reuse verified primary and supporting files")

    assert ensure_model_weights(tmp_path, spec, file_download_fn=fail_if_called) == result


def test_ensure_model_weights_deletes_corrupted_supporting_file(tmp_path: Path) -> None:
    spec, payloads = _make_mlx_spec_with_payloads()
    model_dir = tmp_path / "existing" / spec.variant
    model_dir.mkdir(parents=True)
    for filename, data in payloads.items():
        (model_dir / filename).write_bytes(data)

    corrupted = model_dir / "tokenizer.json"
    corrupted.write_bytes(b"corrupted-tokenizer")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_model_weights(tmp_path / "existing", spec)
    assert not corrupted.exists()
    assert (model_dir / spec.filename).is_file()
    assert (model_dir / "config.json").is_file()

    def bad_support_download(_url: str, dest: Path, _sha: str) -> Path:
        if dest.name == "chat_template.jinja":
            dest.write_bytes(b"bad-template")
        else:
            dest.write_bytes(payloads[dest.name])
        return dest

    bad_dir = tmp_path / "bad_dl"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_model_weights(bad_dir, spec, file_download_fn=bad_support_download)
    assert not (bad_dir / spec.variant / "chat_template.jinja").exists()

    legacy_dir = tmp_path / "legacy"

    def legacy_download(_spec: ModelSpec, dest: Path) -> Path:
        dest.write_bytes(payloads[dest.name])
        return dest

    ensure_model_weights(legacy_dir, spec, download_fn=legacy_download)
    assert (legacy_dir / spec.variant / spec.filename).is_file()
    assert not (legacy_dir / spec.variant / "config.json").exists()


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/home/alice/.cache/uv/archive-v0/abc123/bin/noca-voice", True),
        ("/root/.local/share/uv/archive-v1/xyz/bin/noca-voice", True),
        ("/Users/bob/.cache/uv/archive/xyz/bin/noca-voice", True),
        ("/tmp/uvx-12345/bin/noca-voice", True),
        ("/private/tmp/noca-voice", True),
        (r"C:\Users\bob\.cache\uv\archive-v0\abc\Scripts\noca-voice.exe", True),
        ("/home/alice/.local/bin/noca-voice", False),
        ("/opt/homebrew/bin/noca-voice", False),
        ("/usr/local/bin/noca-voice", False),
        ("/home/alice/.local/share/uv/tools/noca-voice/bin/noca-voice", False),
    ],
)
def test_is_ephemeral_uvx_path(path: str, expected: bool) -> None:
    assert is_ephemeral_uvx_path(path) is expected


def test_resolve_mcp_command(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_mcp_command("/custom/noca-voice") == (
        "/custom/noca-voice",
        ("mcp-serve",),
        None,
    )

    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/home/alice/.local/bin/noca-voice" if name == "noca-voice" else None,
    )
    assert resolve_mcp_command() == ("/home/alice/.local/bin/noca-voice", ("mcp-serve",), None)

    def which_ephemeral_with_uvx(name: str) -> str | None:
        if name == "noca-voice":
            return "/home/alice/.cache/uv/archive-v0/abc/bin/noca-voice"
        if name == "uvx":
            return "/opt/bin/uvx"
        return None

    monkeypatch.setattr(shutil, "which", which_ephemeral_with_uvx)
    cmd, args, warning = resolve_mcp_command()
    assert cmd == "/opt/bin/uvx"
    assert args == ("--from", INSTALL_SOURCE, "noca-voice", "mcp-serve")
    assert warning is not None
    assert "ephemeral" in warning.lower()
    assert INSTALL_COMMAND in warning

    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/opt/bin/uvx" if name == "uvx" else None,
    )
    cmd, args, warning = resolve_mcp_command()
    assert cmd == "/opt/bin/uvx"
    assert args == ("--from", INSTALL_SOURCE, "noca-voice", "mcp-serve")
    assert warning is not None
    assert "not found" in warning.lower()

    ephemeral_path = "/tmp/uvx-xyz/bin/noca-voice"
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: ephemeral_path if name == "noca-voice" else None,
    )
    cmd, args, warning = resolve_mcp_command()
    assert cmd == ephemeral_path
    assert args == ("mcp-serve",)
    assert warning is not None

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    cmd, args, warning = resolve_mcp_command()
    assert cmd == sys.executable
    assert args == ("mcp-serve",)
    assert warning is not None


def test_resolve_skill_dir_and_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    skill_dir = resolve_skill_dir()
    assert skill_dir.name == "noca-voice-ingress"
    assert (skill_dir / "SKILL.md").is_file()

    monkeypatch.setattr(shutil, "which", lambda name: "/opt/bin/noca-voice")
    assert resolve_executable_path() == "/opt/bin/noca-voice"

    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert resolve_executable_path() == sys.executable


async def test_run_init_auto_detect_sandbox_executes_all_steps(tmp_path: Path) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    cli = _FakeCLI(sandboxes=[_FakeSandbox("dev-box"), _FakeSandbox("secondary-box")])
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: noca-voice-ingress\n---\n", encoding="utf-8")

    report = await run_init(
        settings,
        skip_download=True,
        cli=cli,
        mic_check_fn=lambda: (True, "Microphone ready"),
        skill_dir=skill_dir,
        executable_path="/usr/local/bin/noca-voice",
    )

    assert report.sandbox == "dev-box"
    assert report.mic_ok is True
    assert report.mic_detail == "Microphone ready"
    assert report.mcp_added is True
    assert report.mcp_synced is True
    assert report.mcp_checked is True
    assert report.skill_uploaded is True
    assert report.model_path.parent.is_dir()
    assert [name for name, _, _ in cli.calls] == [
        "sandbox_list",
        "mcp_add",
        "sandbox_mcp_sync",
        "mcp_check",
        "sandbox_skill_upload",
    ]
    mcp_add_name, mcp_add_args, mcp_add_kwargs = cli.calls[1][0], cli.calls[1][1], cli.calls[1][2]
    assert mcp_add_name == "mcp_add"
    assert mcp_add_args == ("voice-ingress",)
    assert mcp_add_kwargs == {
        "command": "/usr/local/bin/noca-voice",
        "args": ("mcp-serve",),
        "summary": BM25_MCP_SUMMARY,
        "execution_host": "host",
        "replace": True,
    }
    assert cli.calls[2][1] == ("dev-box",)
    assert cli.calls[3][1] == ("voice-ingress",)
    assert cli.calls[3][2] == {"sandbox": "dev-box"}
    assert cli.calls[4][1] == ("dev-box", skill_dir)


async def test_run_init_explicit_sandbox_skips_auto_detect(tmp_path: Path) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    cli = _FakeCLI(sandboxes=[_FakeSandbox("unused")])
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: noca-voice-ingress\n---\n", encoding="utf-8")

    report = await run_init(
        settings,
        sandbox="explicit-sbx",
        skip_download=True,
        cli=cli,
        mic_check_fn=lambda: (False, "No PortAudio"),
        skill_dir=skill_dir,
        executable_path="/bin/noca-voice",
    )

    assert report.sandbox == "explicit-sbx"
    assert report.mic_ok is False
    assert [name for name, _, _ in cli.calls] == [
        "mcp_add",
        "sandbox_mcp_sync",
        "mcp_check",
        "sandbox_skill_upload",
    ]


async def test_run_init_no_sandbox_skips_sandbox_scoped_steps(tmp_path: Path) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    cli = _FakeCLI(sandboxes=[])

    report = await run_init(
        settings,
        skip_download=True,
        cli=cli,
        mic_check_fn=lambda: (True, "ok"),
        executable_path="/bin/noca-voice",
    )

    assert report.sandbox is None
    assert report.mcp_added is True
    assert report.mcp_synced is False
    assert report.mcp_checked is False
    assert report.skill_uploaded is False
    assert [name for name, _, _ in cli.calls] == ["sandbox_list", "mcp_add"]
    assert any("skipping" in step.lower() for step in report.steps)


async def test_run_init_ephemeral_uvx_warns_and_registers_uvx_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_which(name: str) -> str | None:
        if name == "noca-voice":
            return "/home/alice/.cache/uv/archive-v0/xyz/bin/noca-voice"
        if name == "uvx":
            return "/opt/bin/uvx"
        return None

    monkeypatch.setattr(shutil, "which", fake_which)
    monkeypatch.setattr(cadence_runtime, "DEFAULT_BIN_DIR", tmp_path)
    monkeypatch.delenv(cadence_runtime.CADENCE_GGUF_HOST_ENV, raising=False)
    monkeypatch.delenv(cadence_runtime.TRANSCRIBE_BIN_ENV, raising=False)
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    cli = _FakeCLI(sandboxes=[])
    payload = b"gguf-bytes"
    spec = MODEL_SPECS["nano-q3-gguf"]
    downloaded: list[str] = []

    def fake_file_download(url: str, dest: Path, _sha: str) -> Path:
        downloaded.append(url)
        dest.write_bytes(payload)
        return dest

    monkeypatch.setitem(
        MODEL_SPECS,
        "nano-q3-gguf",
        spec.model_copy(
            update={"sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}
        ),
    )

    report = await run_init(
        settings,
        skip_download=False,
        cli=cli,
        mic_check_fn=lambda: (True, "ok"),
        file_download_fn=fake_file_download,
    )

    assert any("Checked ASR runtime (MISSING)" in step for step in report.steps)
    assert downloaded == [spec.url]
    assert report.mcp_added is True
    assert any(INSTALL_COMMAND in step for step in report.steps)
    mcp_add_kwargs = cli.calls[1][2]
    assert mcp_add_kwargs["command"] == "/opt/bin/uvx"
    assert mcp_add_kwargs["args"] == ("--from", INSTALL_SOURCE, "noca-voice", "mcp-serve")


async def test_run_init_idempotent_skill_upload_already_exists_and_other_error(
    tmp_path: Path,
) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: noca-voice-ingress\n---\n", encoding="utf-8")

    cli_exists = _FakeCLI(skill_upload_error=RuntimeError("destination already exists"))
    report = await run_init(
        settings,
        sandbox="dev-box",
        skip_download=True,
        cli=cli_exists,
        mic_check_fn=lambda: (True, "ok"),
        skill_dir=skill_dir,
        executable_path="/usr/local/bin/noca-voice",
    )
    assert report.skill_uploaded is True
    assert any(
        "already installed" in step.lower() and "kept existing" in step.lower()
        for step in report.steps
    )

    cli_perm = _FakeCLI(skill_upload_error=RuntimeError("permission denied"))
    with pytest.raises(RuntimeError, match="permission denied"):
        await run_init(
            settings,
            sandbox="dev-box",
            skip_download=True,
            cli=cli_perm,
            mic_check_fn=lambda: (True, "ok"),
            skill_dir=skill_dir,
            executable_path="/usr/local/bin/noca-voice",
        )


def test_get_process_rss_mb_platform_units(monkeypatch: pytest.MonkeyPatch) -> None:
    rss = get_process_rss_mb()
    assert isinstance(rss, float)
    assert rss > 0.0

    class _FakeUsage:
        ru_maxrss = 2048

    monkeypatch.setattr(resource, "getrusage", lambda _who: _FakeUsage())
    monkeypatch.setattr(sys, "platform", "linux")
    assert get_process_rss_mb() == pytest.approx(2.0)

    monkeypatch.setattr(sys, "platform", "darwin")
    assert get_process_rss_mb() == pytest.approx(2048 / (1024.0 * 1024.0))


def test_render_vu_bar_clamping_and_width() -> None:
    assert render_vu_bar(-0.5, width=10) == f"[{'░' * 10}]"
    assert render_vu_bar(0.0, width=10) == f"[{'░' * 10}]"
    assert render_vu_bar(0.5, width=10) == f"[{'█' * 5}{'░' * 5}]"
    assert render_vu_bar(1.0, width=10) == f"[{'█' * 10}]"
    assert render_vu_bar(9.9, width=10) == f"[{'█' * 10}]"
    assert render_vu_bar(0.5, width=0) == "[]"


def test_run_test_mic_with_fake_frames_and_console() -> None:
    # 16kHz 16-bit mono = 32 bytes/ms; 960 bytes = 30 ms per frame.
    frames = [b"\x00" * 960, b"\x10" * 960, b"\x20" * 960]
    rms_values = iter([0.1, 0.75, 0.25])
    output = StringIO()
    console = Console(file=output, force_terminal=False, width=100)
    captured: list[bytes] = []

    def fake_transcribe(pcm: bytes) -> TranscriptResult:
        captured.append(pcm)
        return TranscriptResult(text="hello noca", duration_ms=90, inference_ms=42, timed_out=False)

    report = run_test_mic(
        console=console,
        frames_iter=frames,
        rms_fn=lambda _chunk: next(rms_values),
        transcribe_fn=fake_transcribe,
    )

    assert captured == [b"".join(frames)]
    assert report.transcript == "hello noca"
    assert report.duration_ms == 90
    assert report.inference_ms == 42
    assert report.peak_rms == pytest.approx(0.75)
    assert report.rss_mb > 0.0
    assert report.timed_out is False

    rendered = output.getvalue()
    assert "hello noca" in rendered
    assert "42 ms" in rendered
    assert "RSS:" in rendered
    assert "MB" in rendered


async def test_run_doctor_healthy(tmp_path: Path) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    spec = MODEL_SPECS["nano-q3-gguf"]
    weight_path = settings.model_cache_dir / spec.variant / spec.filename
    weight_path.parent.mkdir(parents=True)
    weight_path.write_bytes(b"ok")
    registry = _write_valid_registry(tmp_path / "servers.yaml")
    cli = _FakeCLI(version_text="2.0.1")

    report = await run_doctor(
        settings,
        noca_mcp_registry_path=registry,
        cli=cli,
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (True, "cadence-gguf-host ready"),
        port_check_fn=lambda _host, _port: True,
    )

    assert report.all_ok is True
    by_name = {check.name: check for check in report.checks}
    assert set(by_name.keys()) == {
        "microphone",
        "model_weights",
        "asr_runtime",
        "noca_cli",
        "loopback_port",
        "noca_mcp_registry",
    }
    assert all(check.ok and not check.fixed for check in report.checks)


async def test_run_doctor_missing_supporting_files_fails(tmp_path: Path) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-mlx")
    spec = MODEL_SPECS["nano-q3-mlx"]
    model_dir = settings.model_cache_dir / spec.variant
    model_dir.mkdir(parents=True)
    (model_dir / spec.filename).write_bytes(b"weights")
    omitted = {"tokenizer.json", "chat_template.jinja"}
    for filename in spec.supporting_files:
        if filename not in omitted:
            (model_dir / filename).write_bytes(b"ok")
    registry = _write_valid_registry(tmp_path / "servers.yaml")

    report = await run_doctor(
        settings,
        noca_mcp_registry_path=registry,
        cli=_FakeCLI(),
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (True, "mlx ready"),
        port_check_fn=lambda _host, _port: True,
    )

    assert report.all_ok is False
    by_name = {check.name: check for check in report.checks}
    model_check = by_name["model_weights"]
    assert model_check.ok is False
    assert "tokenizer.json" in model_check.detail
    assert "chat_template.jinja" in model_check.detail
    assert "config.json" not in model_check.detail

    for filename in omitted:
        (model_dir / filename).write_bytes(b"ok")
    healthy = await run_doctor(
        settings,
        noca_mcp_registry_path=registry,
        cli=_FakeCLI(),
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (True, "mlx ready"),
        port_check_fn=lambda _host, _port: True,
    )
    assert healthy.all_ok is True


@pytest.mark.parametrize(
    "content",
    [
        None,
        "servers: [unclosed",
        yaml.safe_dump({"servers": {"other": {"execution_host": "host", "args": ["mcp-serve"]}}}),
        yaml.safe_dump(
            {"servers": {"voice-ingress": {"execution_host": "sandbox", "args": ["mcp-serve"]}}}
        ),
        yaml.safe_dump(
            {"servers": {"voice-ingress": {"execution_host": "host", "args": ["other"]}}}
        ),
        yaml.safe_dump(
            {
                "servers": {
                    "voice-ingress": {
                        "execution_host": "host",
                        "args": ["other", "mcp-serve"],
                    }
                }
            }
        ),
        yaml.safe_dump(
            {"servers": {"voice-ingress": {"execution_host": "host", "args": "mcp-serve"}}}
        ),
        yaml.safe_dump(
            {
                "servers": {
                    "voice-ingress": {
                        "command": "/home/alice/.cache/uv/archive-v0/abc/bin/noca-voice",
                        "execution_host": "host",
                        "args": ["mcp-serve"],
                    }
                }
            }
        ),
        yaml.safe_dump(
            {
                "servers": {
                    "voice-ingress": {
                        "command": "/tmp/uvx-ephemeral/bin/noca-voice",
                        "execution_host": "host",
                        "args": ["mcp-serve"],
                    }
                }
            }
        ),
    ],
)
async def test_run_doctor_detects_broken_mcp_registry(
    tmp_path: Path,
    content: str | None,
) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    spec = MODEL_SPECS["nano-q3-gguf"]
    weight_path = settings.model_cache_dir / spec.variant / spec.filename
    weight_path.parent.mkdir(parents=True)
    weight_path.write_bytes(b"ok")

    registry = tmp_path / "servers.yaml"
    if content is not None:
        registry.write_text(content, encoding="utf-8")

    report = await run_doctor(
        settings,
        noca_mcp_registry_path=registry,
        cli=_FakeCLI(),
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (True, "ok"),
        port_check_fn=lambda _host, _port: True,
    )

    assert report.all_ok is False
    by_name = {check.name: check for check in report.checks}
    assert by_name["noca_mcp_registry"].ok is False
    assert by_name["noca_mcp_registry"].fixed is False
    if content is not None and ("archive-v0" in content or "/tmp/" in content):
        assert "ephemeral" in by_name["noca_mcp_registry"].detail
        assert "doctor --fix" in by_name["noca_mcp_registry"].detail


async def test_run_doctor_accepts_list_shaped_servers_yaml(tmp_path: Path) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    spec = MODEL_SPECS["nano-q3-gguf"]
    weight_path = settings.model_cache_dir / spec.variant / spec.filename
    weight_path.parent.mkdir(parents=True)
    weight_path.write_bytes(b"ok")

    registry = tmp_path / "servers.yaml"
    registry.write_text(
        yaml.safe_dump(
            {
                "servers": [
                    {
                        "name": "voice-ingress",
                        "command": "/opt/bin/uvx",
                        "execution_host": "host",
                        "args": ["--from", INSTALL_SOURCE, "noca-voice", "mcp-serve"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = await run_doctor(
        settings,
        noca_mcp_registry_path=registry,
        cli=_FakeCLI(),
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (True, "ok"),
        port_check_fn=lambda _host, _port: True,
    )

    assert report.all_ok is True


async def test_run_doctor_asr_runtime_mock_and_injected(tmp_path: Path) -> None:
    spec = MODEL_SPECS["nano-q3-gguf"]
    cache_dir = tmp_path / "cache"
    weight_path = cache_dir / spec.variant / spec.filename
    weight_path.parent.mkdir(parents=True)
    weight_path.write_bytes(b"ok")
    registry = _write_valid_registry(tmp_path / "servers.yaml")

    mock_settings = Settings(
        model_cache_dir=cache_dir,
        model_variant="nano-q3-gguf",
        backend="mock",
    )
    mock_report = await run_doctor(
        mock_settings,
        noca_mcp_registry_path=registry,
        cli=_FakeCLI(),
        mic_check_fn=lambda: (True, "mic ready"),
        port_check_fn=lambda _host, _port: True,
    )
    assert mock_report.all_ok is True
    mock_rt = {check.name: check for check in mock_report.checks}["asr_runtime"]
    assert mock_rt.ok is True
    assert "mock" in mock_rt.detail.lower()

    real_settings = Settings(
        model_cache_dir=cache_dir,
        model_variant="nano-q3-gguf",
        backend="cadence_local",
    )
    fail_report = await run_doctor(
        real_settings,
        noca_mcp_registry_path=registry,
        cli=_FakeCLI(),
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (False, "install cadence-gguf-host"),
        port_check_fn=lambda _host, _port: True,
    )
    assert fail_report.all_ok is False
    fail_rt = {check.name: check for check in fail_report.checks}["asr_runtime"]
    assert fail_rt.ok is False
    assert fail_rt.detail == "install cadence-gguf-host"

    pass_report = await run_doctor(
        real_settings,
        noca_mcp_registry_path=registry,
        cli=_FakeCLI(),
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (True, "cadence-gguf-host found"),
        port_check_fn=lambda _host, _port: True,
    )
    assert pass_report.all_ok is True
    pass_rt = {check.name: check for check in pass_report.checks}["asr_runtime"]
    assert pass_rt.ok is True
    assert pass_rt.detail == "cadence-gguf-host found"


async def test_run_doctor_fix_repairs_missing_mcp_registration(tmp_path: Path) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    spec = MODEL_SPECS["nano-q3-gguf"]
    weight_path = settings.model_cache_dir / spec.variant / spec.filename
    weight_path.parent.mkdir(parents=True)
    weight_path.write_bytes(b"ok")
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: noca-voice-ingress\n---\n", encoding="utf-8")

    cli = _FakeCLI(sandboxes=[_FakeSandbox("auto-sbx")])
    report = await run_doctor(
        settings,
        fix=True,
        noca_mcp_registry_path=tmp_path / "missing-servers.yaml",
        cli=cli,
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (True, "ok"),
        port_check_fn=lambda _host, _port: True,
        skill_dir=skill_dir,
        executable_path="/usr/bin/noca-voice",
    )

    assert report.all_ok is True
    by_name = {check.name: check for check in report.checks}
    assert by_name["noca_mcp_registry"].ok is True
    assert by_name["noca_mcp_registry"].fixed is True
    assert [name for name, _, _ in cli.calls] == [
        "version",
        "sandbox_list",
        "mcp_add",
        "sandbox_mcp_sync",
        "mcp_check",
        "sandbox_skill_upload",
    ]


async def test_run_doctor_fix_uses_resolve_mcp_command_and_idempotent_skill_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(model_cache_dir=tmp_path / "cache", model_variant="nano-q3-gguf")
    spec = MODEL_SPECS["nano-q3-gguf"]
    weight_path = settings.model_cache_dir / spec.variant / spec.filename
    weight_path.parent.mkdir(parents=True)
    weight_path.write_bytes(b"ok")
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: noca-voice-ingress\n---\n", encoding="utf-8")

    def fake_which(name: str) -> str | None:
        if name == "noca-voice":
            return "/home/alice/.cache/uv/archive-v0/xyz/bin/noca-voice"
        if name == "uvx":
            return "/opt/bin/uvx"
        return None

    monkeypatch.setattr(shutil, "which", fake_which)

    cli_exists = _FakeCLI(
        sandboxes=[_FakeSandbox("auto-sbx")],
        skill_upload_error=RuntimeError("skill destination already exists"),
    )
    report = await run_doctor(
        settings,
        fix=True,
        noca_mcp_registry_path=tmp_path / "missing-servers.yaml",
        cli=cli_exists,
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (True, "ok"),
        port_check_fn=lambda _host, _port: True,
        skill_dir=skill_dir,
    )

    assert report.all_ok is True
    mcp_check = {check.name: check for check in report.checks}["noca_mcp_registry"]
    assert mcp_check.fixed is True
    assert "kept existing" in mcp_check.detail
    assert INSTALL_COMMAND in mcp_check.detail
    mcp_add_kwargs = cli_exists.calls[2][2]
    assert mcp_add_kwargs["command"] == "/opt/bin/uvx"
    assert mcp_add_kwargs["args"] == ("--from", INSTALL_SOURCE, "noca-voice", "mcp-serve")

    cli_perm = _FakeCLI(
        sandboxes=[_FakeSandbox("auto-sbx")],
        skill_upload_error=RuntimeError("permission denied"),
    )
    fail_report = await run_doctor(
        settings,
        fix=True,
        noca_mcp_registry_path=tmp_path / "missing-servers.yaml",
        cli=cli_perm,
        mic_check_fn=lambda: (True, "mic ready"),
        runtime_check_fn=lambda: (True, "ok"),
        port_check_fn=lambda _host, _port: True,
        skill_dir=skill_dir,
    )
    assert fail_report.all_ok is False
    fail_check = {check.name: check for check in fail_report.checks}["noca_mcp_registry"]
    assert fail_check.ok is False
    assert fail_check.fixed is False
    assert "permission denied" in fail_check.detail


async def test_run_doctor_reports_failures_and_failed_fix(tmp_path: Path) -> None:
    settings = Settings(model_cache_dir=tmp_path / "empty-cache", model_variant="nano-q3-gguf")
    cli = _FakeCLI(fail_version=True, fail_mcp_add=True)

    report = await run_doctor(
        settings,
        fix=True,
        sandbox="explicit-sbx",
        noca_mcp_registry_path=tmp_path / "missing.yaml",
        cli=cli,
        mic_check_fn=lambda: (False, "no mic"),
        runtime_check_fn=lambda: (False, "no runtime"),
        port_check_fn=lambda _host, _port: False,
    )

    assert report.all_ok is False
    by_name = {check.name: check for check in report.checks}
    assert by_name["microphone"].ok is False
    assert by_name["model_weights"].ok is False
    assert by_name["asr_runtime"].ok is False
    assert by_name["noca_cli"].ok is False
    assert by_name["loopback_port"].ok is False
    assert by_name["noca_mcp_registry"].ok is False
    assert by_name["noca_mcp_registry"].fixed is False
    assert "auto-fix failed" in by_name["noca_mcp_registry"].detail


def test_service_render_and_install_uninstall_darwin(tmp_path: Path) -> None:
    plist_text = render_launchd_plist(
        "/opt/homebrew/bin/noca-voice",
        args=("daemon", "--port", "8091"),
        log_dir=tmp_path / "logs",
    )
    parsed = plistlib.loads(plist_text.encode("utf-8"))
    assert parsed["Label"] == LAUNCHD_LABEL
    assert parsed["ProgramArguments"] == [
        "/opt/homebrew/bin/noca-voice",
        "daemon",
        "--port",
        "8091",
    ]
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] is True
    assert parsed["StandardOutPath"] == str(tmp_path / "logs" / "noca-voice.out.log")
    assert parsed["StandardErrorPath"] == str(tmp_path / "logs" / "noca-voice.err.log")

    installed = install_service(
        platform_name="darwin",
        home_dir=tmp_path,
        executable="/opt/homebrew/bin/noca-voice",
    )
    assert installed == tmp_path / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    assert installed.is_file()
    assert (tmp_path / "Library" / "Logs" / "noca-voice").is_dir()
    loaded = plistlib.loads(installed.read_bytes())
    assert loaded["Label"] == LAUNCHD_LABEL
    assert loaded["ProgramArguments"] == ["/opt/homebrew/bin/noca-voice", "daemon"]

    removed_path, removed = uninstall_service(platform_name="darwin", home_dir=tmp_path)
    assert removed_path == installed
    assert removed is True
    assert not installed.exists()

    removed_again_path, removed_again = uninstall_service(platform_name="darwin", home_dir=tmp_path)
    assert removed_again_path == installed
    assert removed_again is False


def test_service_render_and_install_uninstall_linux(tmp_path: Path) -> None:
    unit_text = render_systemd_unit("/opt/my bin/noca-voice", args=("daemon",))
    assert "[Unit]" in unit_text
    assert "[Service]" in unit_text
    assert 'ExecStart="/opt/my bin/noca-voice" daemon' in unit_text
    assert "Restart=on-failure" in unit_text
    assert "[Install]" in unit_text
    assert "WantedBy=default.target" in unit_text

    installed = install_service(
        platform_name="linux",
        home_dir=tmp_path,
        executable="/usr/local/bin/noca-voice",
    )
    assert installed == tmp_path / ".config" / "systemd" / "user" / SYSTEMD_UNIT_NAME
    assert installed.is_file()
    assert "ExecStart=/usr/local/bin/noca-voice daemon" in installed.read_text(encoding="utf-8")

    removed_path, removed = uninstall_service(platform_name="linux", home_dir=tmp_path)
    assert removed_path == installed
    assert removed is True
    assert not installed.exists()

    _, removed_again = uninstall_service(platform_name="linux", home_dir=tmp_path)
    assert removed_again is False


def test_service_resolve_command_and_install_with_ephemeral_uvx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_which_ephemeral(name: str) -> str | None:
        if name == "noca-voice":
            return "/home/alice/.cache/uv/archive-v0/xyz/bin/noca-voice"
        if name == "uvx":
            return "/usr/local/bin/uvx"
        return None

    monkeypatch.setattr(shutil, "which", fake_which_ephemeral)
    assert resolve_service_command() == (
        "/usr/local/bin/uvx",
        ("--from", INSTALL_SOURCE, "noca-voice", "daemon"),
    )
    assert resolve_service_command(args=("daemon", "--port", "9000")) == (
        "/usr/local/bin/uvx",
        ("--from", INSTALL_SOURCE, "noca-voice", "daemon", "--port", "9000"),
    )

    plist_path = install_service(platform_name="darwin", home_dir=tmp_path)
    loaded = plistlib.loads(plist_path.read_bytes())
    assert loaded["ProgramArguments"] == [
        "/usr/local/bin/uvx",
        "--from",
        INSTALL_SOURCE,
        "noca-voice",
        "daemon",
    ]

    unit_path = install_service(platform_name="linux", home_dir=tmp_path)
    assert f"ExecStart=/usr/local/bin/uvx --from {INSTALL_SOURCE} noca-voice daemon" in (
        unit_path.read_text(encoding="utf-8")
    )

    assert resolve_service_command(executable="/custom/noca-voice") == (
        "/custom/noca-voice",
        ("daemon",),
    )

    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/home/alice/.local/bin/noca-voice" if name == "noca-voice" else None,
    )
    assert resolve_service_command() == ("/home/alice/.local/bin/noca-voice", ("daemon",))


def test_service_unsupported_platform_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported platform"):
        install_service(platform_name="win32", home_dir=tmp_path, executable="noca-voice.exe")
    with pytest.raises(ValueError, match="Unsupported platform"):
        uninstall_service(platform_name="win32", home_dir=tmp_path)
