"""Stage 0 contract tests for config, types, and confirmation grammar."""

from __future__ import annotations

from pathlib import Path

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


def test_settings_env_and_toml_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        'port = 9010\nbackend = "mock"\nidle_unload_seconds = 0\nnormalize_dev_terms = false\n',
        encoding="utf-8",
    )
    loaded = load_settings(config_path=cfg)
    assert loaded.port == 9010
    assert loaded.backend == "mock"
    assert loaded.idle_unload_seconds == 0
    assert loaded.normalize_dev_terms is False

    monkeypatch.setenv("NOCA_VOICE_CONFIG_FILE", str(cfg))
    monkeypatch.setenv("NOCA_VOICE_PORT", "9022")
    monkeypatch.setenv("NOCA_VOICE_MODEL_CACHE_DIR", str(tmp_path / "models"))
    env_loaded = Settings()
    assert env_loaded.port == 9022
    assert env_loaded.backend == "mock"
    assert env_loaded.model_cache_dir == tmp_path / "models"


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


def test_resolve_model_spec_platform_selection() -> None:
    mac = resolve_model_spec("auto", system="Darwin", machine="arm64")
    linux = resolve_model_spec("auto", system="Linux", machine="x86_64")
    assert mac == MODEL_SPECS["nano-q2-mlx"]
    assert mac.sha256 == "063096001c9e062c8541582aaece8479ea94845d497c638133061ebd6ae1f802"
    assert linux == MODEL_SPECS["nano-q3-gguf"]
    assert linux.sha256 == "b06dff801de51751bdc252d6d13955e13214ecd6d30cf0c0f09c58a5e74427ae"
    assert resolve_model_spec("nano-q2-mlx", system="Linux", machine="x86_64") == mac
    assert resolve_model_spec("nano-q3-gguf", system="Darwin", machine="arm64") == linux
