"""Stage 0 contract tests for config, types, and confirmation grammar."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from noca_voice.config import MODEL_SPECS, Settings, load_settings, resolve_model_spec
from noca_voice.types import (
    ASREngine,
    ConfirmResult,
    TranscriptResult,
    VoiceEvent,
    classify_confirmation,
)


def test_settings_zero_config_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("NOCA_VOICE_CONFIG_FILE", str(tmp_path / "missing.toml"))
    settings = Settings()
    assert settings.host == "127.0.0.1"
    assert settings.port == 8091
    assert settings.idle_unload_seconds == 300
    assert settings.model_cache_dir == Path("~/.cache/noca-voice").expanduser()
    assert settings.backend == "cadence_local"
    assert settings.model_variant == "auto"
    assert settings.language == "en"
    assert settings.cadence_mlx_host_bin is None
    assert settings.cadence_gguf_host_bin is None
    assert settings.barge_in_enabled is True
    assert settings.tts_enabled is True
    assert settings.post_tts_cooldown_ms == 3000
    assert settings.normalize_dev_terms is True


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "::", "*", "192.168.1.5", "example.com", ""])
def test_settings_rejects_non_loopback_hosts(bad_host: str) -> None:
    with pytest.raises(ValidationError):
        Settings(host=bad_host)


@pytest.mark.parametrize("good_host", ["127.0.0.1", "127.0.0.2", "::1", "localhost"])
def test_settings_accepts_loopback_hosts(good_host: str) -> None:
    settings = Settings(host=good_host)
    assert settings.host == good_host


def test_settings_rejects_two_bit_model_variant() -> None:
    assert "nano-q2-mlx" not in MODEL_SPECS
    with pytest.raises(ValidationError):
        Settings(model_variant=cast(Any, "nano-q2-mlx"))


def test_settings_env_and_toml_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        'port = 9010\nbackend = "mock"\nidle_unload_seconds = 0\nnormalize_dev_terms = false\n'
        'language = "de"\nbarge_in_enabled = false\n',
        encoding="utf-8",
    )
    loaded = load_settings(config_path=cfg)
    assert loaded.port == 9010
    assert loaded.backend == "mock"
    assert loaded.idle_unload_seconds == 0
    assert loaded.normalize_dev_terms is False
    assert loaded.language == "de"
    assert loaded.barge_in_enabled is False

    monkeypatch.setenv("NOCA_VOICE_CONFIG_FILE", str(cfg))
    monkeypatch.setenv("NOCA_VOICE_PORT", "9022")
    monkeypatch.setenv("NOCA_VOICE_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("NOCA_VOICE_CADENCE_MLX_HOST_BIN", "~/bin/cadence-engine-host")
    monkeypatch.setenv("NOCA_VOICE_CADENCE_GGUF_HOST_BIN", "~/bin/cadence-gguf-host")
    env_loaded = Settings()
    assert env_loaded.port == 9022
    assert env_loaded.backend == "mock"
    assert env_loaded.model_cache_dir == tmp_path / "models"
    assert env_loaded.cadence_mlx_host_bin == Path("~/bin/cadence-engine-host").expanduser()
    assert env_loaded.cadence_gguf_host_bin == Path("~/bin/cadence-gguf-host").expanduser()


def test_shared_models_and_protocol() -> None:
    transcript = TranscriptResult(text="hello", duration_ms=1200, inference_ms=45)
    assert transcript.timed_out is False
    confirm = ConfirmResult(decision="approve", raw_transcript="yes")
    assert confirm.decision == "approve"
    event = VoiceEvent(event="transcript", data={"text": "hello"})
    assert event.event == "transcript"
    assert hasattr(ASREngine, "transcribe_pcm")


@pytest.mark.parametrize(
    ("raw", "timed_out", "expected"),
    [
        ("approve", False, "approve"),
        ("  Confirm! ", False, "approve"),
        ("YES.", False, "approve"),
        ("deny", False, "deny"),
        ("Reject!", False, "deny"),
        ("no", False, "deny"),
        ("cancel.", False, "deny"),
        ("", False, "ambiguous"),
        ("maybe", False, "ambiguous"),
        ("sure", False, "ambiguous"),
        ("do not approve", False, "ambiguous"),
        ("yes maybe", False, "ambiguous"),
        ("approve", True, "timeout"),
        ("", True, "timeout"),
    ],
)
def test_classify_confirmation_strict_grammar(raw: str, timed_out: bool, expected: str) -> None:
    result = classify_confirmation(raw, timed_out=timed_out)
    assert result.decision == expected
    assert result.raw_transcript == raw


def test_resolve_model_spec_platform_selection_3bit_only() -> None:
    assert set(MODEL_SPECS.keys()) == {"nano-q3-mlx", "nano-q3-gguf"}

    mac = resolve_model_spec("auto", system="Darwin", machine="arm64")
    linux = resolve_model_spec("auto", system="Linux", machine="x86_64")
    windows = resolve_model_spec("auto", system="Windows", machine="AMD64")

    assert mac == MODEL_SPECS["nano-q3-mlx"]
    assert mac.sha256 == "26eb9715c85af4138a426fa08010ba0635a18ed835710568f6d6b343d5daa598"
    assert mac.size_bytes == 217613190
    assert mac.cache_limit_mb == 12
    assert len(mac.supporting_files) == 7
    assert mac.supporting_files["config.json"] == (
        "9ce461272937e681a3903784e0ff92a8cf2ba7feb526eda410ab2810cf072d89"
    )
    assert mac.supporting_file_url("tokenizer.json") == (
        "https://huggingface.co/happypeepo/cohere-transcribe-2.0-nano-3bit"
        "/resolve/main/tokenizer.json"
    )

    assert linux == MODEL_SPECS["nano-q3-gguf"]
    assert windows == MODEL_SPECS["nano-q3-gguf"]
    assert linux.sha256 == "b06dff801de51751bdc252d6d13955e13214ecd6d30cf0c0f09c58a5e74427ae"
    assert linux.size_bytes == 228251072
    assert linux.supporting_files == {}

    assert resolve_model_spec("nano-q3-mlx", system="Linux", machine="x86_64") == mac
    assert resolve_model_spec("nano-q3-gguf", system="Darwin", machine="arm64") == linux
