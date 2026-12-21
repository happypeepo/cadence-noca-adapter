"""Frozen zero-config settings and 3-bit Cadence model weight catalog."""

from __future__ import annotations

import ipaddress
import os
import platform
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from noca_voice.types import ModelSpec

DEFAULT_CONFIG_PATH = Path("~/.config/noca-voice/config.toml")
_CONFIG_ENV_VAR = "NOCA_VOICE_CONFIG_FILE"

MODEL_SPECS: dict[str, ModelSpec] = {
    "nano-q3-mlx": ModelSpec(
        variant="nano-q3-mlx",
        repo_id="happypeepo/cohere-transcribe-2.0-nano-3bit",
        filename="model.safetensors",
        url=(
            "https://huggingface.co/happypeepo/cohere-transcribe-2.0-nano-3bit"
            "/resolve/main/model.safetensors"
        ),
        sha256="26eb9715c85af4138a426fa08010ba0635a18ed835710568f6d6b343d5daa598",
        size_bytes=217613190,
        license="PolyForm-Noncommercial-1.0.0 (upstream CohereLabs base: Apache-2.0)",
        cache_limit_mb=12,
        supporting_files={
            "config.json": "9ce461272937e681a3903784e0ff92a8cf2ba7feb526eda410ab2810cf072d89",
            "generation_config.json": (
                "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4"
            ),
            "processor_config.json": (
                "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"
            ),
            "special_tokens_map.json": (
                "d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf"
            ),
            "tokenizer.json": "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
            "tokenizer_config.json": (
                "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3"
            ),
            "chat_template.jinja": (
                "54a355aeca36937a3152140f93316847497717c68bdcbd534ec0db154812746c"
            ),
        },
    ),
    "nano-q3-gguf": ModelSpec(
        variant="nano-q3-gguf",
        repo_id="happypeepo/cohere-transcribe-2.0-nano-3bit-gguf",
        filename="nano-Q3_K_M-text.gguf",
        url=(
            "https://huggingface.co/happypeepo/cohere-transcribe-2.0-nano-3bit-gguf"
            "/resolve/main/nano-Q3_K_M-text.gguf"
        ),
        sha256="b06dff801de51751bdc252d6d13955e13214ecd6d30cf0c0f09c58a5e74427ae",
        size_bytes=228251072,
        license="PolyForm-Noncommercial-1.0.0 (upstream CohereLabs base: Apache-2.0)",
    ),
}


def resolve_model_spec(
    variant: Literal["auto", "nano-q3-mlx", "nano-q3-gguf"] = "auto",
    *,
    system: str | None = None,
    machine: str | None = None,
) -> ModelSpec:
    """Resolve the 3-bit Cadence ASR model bundle for the current platform or explicit variant."""
    if variant != "auto":
        return MODEL_SPECS[variant]

    os_name = (system if system is not None else platform.system()).lower()
    arch = (machine if machine is not None else platform.machine()).lower()
    if os_name == "darwin" and arch in {"arm64", "aarch64"}:
        return MODEL_SPECS["nano-q3-mlx"]
    return MODEL_SPECS["nano-q3-gguf"]


def _resolve_config_path() -> Path:
    override = os.environ.get(_CONFIG_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return DEFAULT_CONFIG_PATH.expanduser()


class _OptionalTomlSettingsSource(PydanticBaseSettingsSource):
    """Load settings from an optional TOML file, returning empty defaults when absent."""

    def __init__(self, settings_cls: type[BaseSettings], config_path: Path | None = None) -> None:
        super().__init__(settings_cls)
        self._config_path = config_path

    def _read_toml(self) -> dict[str, Any]:
        path = (
            self._config_path.expanduser()
            if self._config_path is not None
            else _resolve_config_path()
        )
        if not path.is_file():
            return {}
        with path.open("rb") as handle:
            data = tomllib.load(handle)
        if not isinstance(data, dict):
            return {}
        return data

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        data = self._read_toml()
        return data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        data = self._read_toml()
        valid_fields = self.settings_cls.model_fields.keys()
        return {k: v for k, v in data.items() if k in valid_fields}


class Settings(BaseSettings):
    """Zero-config settings backed by ``NOCA_VOICE_*`` env vars and optional TOML."""

    model_config = SettingsConfigDict(env_prefix="NOCA_VOICE_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = Field(default=8091, ge=1, le=65535)
    idle_unload_seconds: int = Field(default=300, ge=0)
    model_cache_dir: Path = Path("~/.cache/noca-voice")
    backend: Literal["cadence_local", "mock"] = "cadence_local"
    model_variant: Literal["auto", "nano-q3-mlx", "nano-q3-gguf"] = "auto"
    language: str = "en"
    cadence_mlx_host_bin: Path | None = None
    cadence_gguf_host_bin: Path | None = None
    barge_in_enabled: bool = True
    tts_enabled: bool = True
    post_tts_cooldown_ms: int = Field(default=3000, ge=0)
    normalize_dev_terms: bool = True

    @field_validator("host")
    @classmethod
    def _validate_loopback_host(cls, value: str) -> str:
        candidate = value.strip()
        if not candidate:
            raise ValueError("host must be a loopback address (e.g., 127.0.0.1, ::1, localhost)")
        if candidate.lower() == "localhost":
            return candidate
        try:
            addr = ipaddress.ip_address(candidate)
        except ValueError as exc:
            raise ValueError(
                f"Non-loopback host {candidate!r} is forbidden; "
                "bind to 127.0.0.1, ::1, or localhost"
            ) from exc
        if not addr.is_loopback:
            raise ValueError(
                f"Non-loopback host {candidate!r} is forbidden; "
                "bind to 127.0.0.1, ::1, or localhost"
            )
        return candidate

    @field_validator("model_cache_dir", mode="before")
    @classmethod
    def _expand_cache_dir(cls, value: Any) -> Path:
        return Path(str(value)).expanduser()

    @field_validator("cadence_mlx_host_bin", "cadence_gguf_host_bin", mode="before")
    @classmethod
    def _expand_optional_bin_path(cls, value: Any) -> Path | None:
        if value is None or value == "":
            return None
        return Path(str(value)).expanduser()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            _OptionalTomlSettingsSource(settings_cls),
            dotenv_settings,
            file_secret_settings,
        )


def load_settings(config_path: Path | None = None, **overrides: Any) -> Settings:
    """Load settings with optional explicit TOML path and keyword overrides."""
    if config_path is not None:
        toml_data = _OptionalTomlSettingsSource(Settings, config_path=config_path)()
        merged = {**toml_data, **overrides}
        return Settings(**merged)
    return Settings(**overrides)


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "MODEL_SPECS",
    "Settings",
    "load_settings",
    "resolve_model_spec",
]
