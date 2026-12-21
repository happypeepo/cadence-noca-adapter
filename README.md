# noca-voice-ingress

Standalone, zero-config, Apache-2.0 local ASR adapter, NOCA control-plane daemon, and bundled NOCA Agent Skill. Raw audio and microphone access stay **strictly on the Operator Host** — never inside the OpenShell sandbox or target VM.

## 2-Command Quickstart

```bash
uvx noca-voice init
uvx noca-voice test-mic
```

`init` ensures the model cache directory and verifies weights, checks microphone access, auto-detects your active NOCA sandbox (or accepts `--sandbox <name>`), registers the host-placed `voice-ingress` MCP server with a BM25-optimized summary, syncs the sandbox, uploads the bundled `noca-voice-ingress` skill, and runs `noca mcp check`.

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

`uvx noca-voice init` automatically registers `voice-ingress` with `--execution-host host`, syncs it to your sandbox, and uploads the bundled skill. To upload the skill manually:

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

## Local Cadence ASR Weights

| Platform | Variant | Hugging Face Repo | Artifact | License |
| --- | --- | --- | --- | --- |
| macOS Apple Silicon | `nano-q2-mlx` | [`happypeepo/cohere-transcribe-2.0-nano-2bit`](https://huggingface.co/happypeepo/cohere-transcribe-2.0-nano-2bit) | `model.safetensors` (189.5 MB) | Apache-2.0 |
| Linux / Windows CPU | `nano-q3-gguf` | [`happypeepo/cohere-transcribe-2.0-nano-3bit-gguf`](https://huggingface.co/happypeepo/cohere-transcribe-2.0-nano-3bit-gguf) | `nano-Q3_K_M-text.gguf` (228.3 MB) | PolyForm Noncommercial 1.0.0 (upstream base: Apache-2.0) |

Weights are verified via SHA-256 on download and cached under `~/.cache/noca-voice/<variant>/`.

## CLI Commands

- `noca-voice init [--sandbox <name>] [--skip-download] [--backend <backend>]`
- `noca-voice serve [--host 127.0.0.1] [--port 8091] [--backend <backend>]`
- `noca-voice mcp-serve [--backend <backend>]`
- `noca-voice daemon [--sandbox <name> --task-id <id>] [--host 127.0.0.1] [--port 8091]`
- `noca-voice test-mic [--duration 3.0] [--backend <backend>]`
- `noca-voice doctor [--fix] [--sandbox <name>]`
- `noca-voice service install | uninstall`

## Configuration (Optional)

Zero configuration is required. Overrides can be passed via `NOCA_VOICE_*` environment variables or an optional `~/.config/noca-voice/config.toml` (override path with `NOCA_VOICE_CONFIG_FILE`):

| Key | Default | Notes |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | Must be loopback (`127.0.0.1`, `::1`, `localhost`) |
| `port` | `8091` | Loopback HTTP/SSE port |
| `idle_unload_seconds` | `300` | Auto-unload weights after idle (`0` = unload after each call) |
| `model_cache_dir` | `"~/.cache/noca-voice"` | Local verified weight cache |
| `backend` | `"cadence_local"` | `"cadence_local"` or `"mock"` |
| `model_variant` | `"auto"` | `"auto"`, `"nano-q2-mlx"`, or `"nano-q3-gguf"` |
| `tts_enabled` | `true` | Optional macOS `say` / stderr prompt output |
| `post_tts_cooldown_ms` | `3000` | Cooldown before opening the mic after TTS |
| `normalize_dev_terms` | `true` | Post-ASR developer vocabulary normalization |

## License

This adapter repository is licensed under the [Apache License 2.0](LICENSE). Note that the optional `nano-q3-gguf` quantized weights carry their own PolyForm Noncommercial 1.0.0 terms (upstream CohereLabs base remains Apache-2.0).
