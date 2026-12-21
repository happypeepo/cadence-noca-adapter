# noca-voice-ingress

Standalone, zero-config, Apache-2.0 local ASR adapter, NOCA control-plane daemon, and bundled NOCA Agent Skill. Raw audio and microphone access stay **strictly on the Operator Host** — never inside the OpenShell sandbox or target VM.

## 2-Command Quickstart

```bash
uvx noca-voice init
uvx noca-voice test-mic
```

For faster offline MCP startup (avoiding ephemeral `uvx` cache lookups on each launch), install persistently with:

```bash
uv tool install noca-voice
```

Before PyPI publication, run directly from GitHub:

```bash
uvx --from git+https://github.com/happypeepo/cadence-noca-adapter.git noca-voice init
uvx --from git+https://github.com/happypeepo/cadence-noca-adapter.git noca-voice test-mic
```

`init` creates the model cache directory, downloads and SHA-256 verifies the 3-bit ASR weights (including all 7 supporting JSON/tokenizer/template files for `nano-q3-mlx`), checks microphone access, auto-detects your active NOCA sandbox (or accepts `--sandbox <name>`), registers the host-placed `voice-ingress` MCP server with a BM25-optimized summary, syncs the sandbox, uploads the bundled `noca-voice-ingress` skill (idempotently when it already exists), and runs `noca mcp check`.

## Security Boundary

- **Host-only audio:** Microphone capture, VAD, ASR inference, and optional TTS run solely on the operator machine.
- **Loopback only:** The HTTP/SSE server rejects `0.0.0.0`, `::`, `*`, and any non-loopback host.
- **Fail-closed approvals:** Spoken confirmations accept only exact `approve` / `confirm` / `yes` or `deny` / `reject` / `no` / `cancel`. Ambiguous or timed-out responses never auto-approve.
- **Minimal MCP footprint:** `noca-voice mcp-serve` exposes only two tools (`voice_listen` and `voice_confirm`) over `stdio` via NOCA's host relay.

## Three Consumption Modes

### 1. OpenAI-Compatible Loopback HTTP (`127.0.0.1:8091/v1`)

Start the server with `uvx noca-voice serve`, then point the OpenAI SDK at loopback:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8091/v1", api_key="local")
with open("sample.wav", "rb") as audio_file:
    transcript = client.audio.transcriptions.create(
        model="cadence-nano",
        file=audio_file,
    )
print(transcript.text)
```

Endpoints: `GET /health`, `POST /v1/audio/transcriptions` (`json` | `text` | `verbose_json`), `POST /v1/listen`, and `GET /v1/events` (SSE).

### 2. Host-Placed `stdio` MCP Server

`uvx noca-voice init` automatically registers `voice-ingress` with `--execution-host host`, syncs it to your sandbox, and uploads the bundled skill. If invoked from an ephemeral `uvx` archive path, `init` registers `uvx noca-voice mcp-serve` instead of pinning the expiring path and recommends `uv tool install noca-voice` for offline startup.

Re-running `noca-voice init` is safe: if the `noca-voice-ingress` skill is already installed in the sandbox, upload is treated as idempotent and the existing skill is kept. To upload the skill manually:

```bash
noca sandbox skill upload <sandbox> ./skills/noca-voice-ingress
```

The skill lives at [`skills/noca-voice-ingress/SKILL.md`](skills/noca-voice-ingress/SKILL.md) (and is force-included in wheels for `uvx`).

### 3. 2-Line Python SDK

```python
from noca_voice import confirm, listen

command = listen(timeout_seconds=15, normalize=True)
decision = confirm("Deploy build to staging?", timeout_seconds=15)
```

## Local Cadence ASR Weights (3-Bit Only)

| Platform | Variant | Hugging Face Repo | Artifact | Size | Memory Note | License |
| --- | --- | --- | --- | --- | --- | --- |
| macOS Apple Silicon | `nano-q3-mlx` | [`happypeepo/cohere-transcribe-2.0-nano-3bit`](https://huggingface.co/happypeepo/cohere-transcribe-2.0-nano-3bit) | `model.safetensors` | 217,613,190 bytes (~219.5 MB incl. supporting files) | `cache_limit_mb=12` | PolyForm Noncommercial 1.0.0 (upstream base: Apache-2.0) |
| Linux / Windows / Intel CPU | `nano-q3-gguf` | [`happypeepo/cohere-transcribe-2.0-nano-3bit-gguf`](https://huggingface.co/happypeepo/cohere-transcribe-2.0-nano-3bit-gguf) | `nano-Q3_K_M-text.gguf` | 228,251,072 bytes (~228.3 MB) | — | PolyForm Noncommercial 1.0.0 (upstream base: Apache-2.0) |

All artifacts are verified via pinned SHA-256 digests on download and cached under `~/.cache/noca-voice/<variant>/`. For `nano-q3-mlx`, `noca-voice init` also downloads and SHA-256 verifies all 7 supporting files (`config.json`, `generation_config.json`, `processor_config.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja`). Corrupted files are deleted immediately and rejected.

## Runtime Setup

Install optional extras depending on your platform and VAD preference:

```bash
# Apple Silicon MLX backend (mlx-audio[stt])
uv tool install 'noca-voice[mlx]'   # or: pip install 'noca-voice[mlx]'

# Optional Silero-ONNX VAD hook (onnxruntime); falls back cleanly to RMS energy if omitted
uv tool install 'noca-voice[vad]'   # or: pip install 'noca-voice[vad]'

# Both extras (mlx-audio[stt] installed only on darwin/arm64)
uv tool install 'noca-voice[all]'
```

Runtime discovery order:

- **`nano-q3-mlx` (Apple Silicon):**
  1. `cadence-engine-host` via `cadence_mlx_host_bin` (`NOCA_VOICE_CADENCE_MLX_HOST_BIN`), `NOCA_VOICE_CADENCE_MLX_HOST`, `PATH`, `~/.cache/noca-voice/bin/cadence-engine-host`, or `/Applications/Cadence.app/Contents/MacOS/cadence-engine-host`.
  2. `mlx-audio` in-process fallback (`pip install 'noca-voice[mlx]'`).
- **`nano-q3-gguf` (Linux / Windows / Intel CPU):**
  1. `cadence-gguf-host` via `cadence_gguf_host_bin` (`NOCA_VOICE_CADENCE_GGUF_HOST_BIN`), `NOCA_VOICE_CADENCE_GGUF_HOST`, `PATH`, or `~/.cache/noca-voice/bin/cadence-gguf-host`.
  2. Patched `transcribe` CLI via `NOCA_VOICE_TRANSCRIBE_BIN`, `PATH`, or `~/.cache/noca-voice/bin/transcribe`.

## CLI Commands

- `noca-voice init [--sandbox <name>] [--skip-download] [--backend <backend>] [--variant auto|nano-q3-mlx|nano-q3-gguf]`
- `noca-voice serve [--host 127.0.0.1] [--port 8091] [--backend <backend>] [--variant auto|nano-q3-mlx|nano-q3-gguf]`
- `noca-voice mcp-serve [--backend <backend>] [--variant auto|nano-q3-mlx|nano-q3-gguf]`
- `noca-voice daemon [--sandbox <name> --task-id <id>] [--host 127.0.0.1] [--port 8091] [--backend <backend>] [--variant auto|nano-q3-mlx|nano-q3-gguf] [--barge-in | --no-barge-in]`
- `noca-voice test-mic [--duration 3.0] [--backend <backend>] [--variant auto|nano-q3-mlx|nano-q3-gguf]`
- `noca-voice doctor [--fix] [--sandbox <name>] [--variant auto|nano-q3-mlx|nano-q3-gguf]`
- `noca-voice service install | uninstall`

When `--sandbox` and `--task-id` are supplied to `noca-voice daemon`, the daemon runs `ApprovalLoop` and the cooperative `BargeInLoop` concurrently against a shared microphone lock and SSE `EventBus` (pass `--no-barge-in` to disable voice barge-in).

## Configuration (Optional)

Zero configuration is required. Overrides can be passed via `NOCA_VOICE_*` environment variables or an optional `~/.config/noca-voice/config.toml` (override path with `NOCA_VOICE_CONFIG_FILE`):

| Key | Default | Notes |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | Must be loopback (`127.0.0.1`, `::1`, `localhost`) |
| `port` | `8091` | Loopback HTTP/SSE port |
| `idle_unload_seconds` | `300` | Auto-unload weights after idle (`0` = unload after each call) |
| `model_cache_dir` | `"~/.cache/noca-voice"` | Local verified weight cache |
| `backend` | `"cadence_local"` | `"cadence_local"` or `"mock"` |
| `model_variant` | `"auto"` | `"auto"`, `"nano-q3-mlx"`, or `"nano-q3-gguf"` |
| `language` | `"en"` | ASR language code passed to the Cadence runtime |
| `cadence_mlx_host_bin` | `null` | Optional path to `cadence-engine-host` |
| `cadence_gguf_host_bin` | `null` | Optional path to `cadence-gguf-host` |
| `barge_in_enabled` | `true` | Run live cooperative `BargeInLoop` alongside `ApprovalLoop` in `daemon` |
| `tts_enabled` | `true` | Optional macOS `say` / stderr prompt output |
| `post_tts_cooldown_ms` | `3000` | Cooldown before opening the mic after TTS |
| `normalize_dev_terms` | `true` | Post-ASR developer vocabulary normalization |

## Real-Host Smoke Checklist

1. **Microphone & ASR check:** run `noca-voice test-mic` and verify live VU bars, transcript output, latency, and RSS.
2. **Bootstrap & weight verification:** run `noca-voice init` (with `--sandbox <name>` if multiple exist) and confirm SHA-256 verification and idempotent skill upload succeed.
3. **MCP relay check:** run `noca mcp check` and `noca-voice doctor` to confirm `voice-ingress` is registered with a persistent command, supporting files are complete, and `asr_runtime` passes.
4. **Background daemon check:** run `noca-voice service install`, then load/verify:
   - macOS: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.noca-voice.daemon.plist && launchctl list | grep com.noca-voice.daemon`
   - Linux: `systemctl --user daemon-reload && systemctl --user enable --now noca-voice.service && systemctl --user status noca-voice.service`

## License

This adapter repository is licensed under the [Apache License 2.0](LICENSE). Both optional 3-bit quantized weight bundles (`nano-q3-mlx` and `nano-q3-gguf`) carry their own PolyForm Noncommercial 1.0.0 terms (the upstream CohereLabs base remains Apache-2.0).
