"""Core audio, VAD, normalizer, and ASR engine lifecycle modules."""

from noca_voice.core.audio import (
    BYTES_PER_SECOND,
    CHANNELS,
    DEFAULT_BLOCK_MS,
    SAMPLE_RATE,
    SAMPLE_WIDTH_BYTES,
    AudioCapture,
    AudioRingBuffer,
    check_microphone_access,
    compute_rms,
    pcm_duration_ms,
    read_pcm_from_file,
)
from noca_voice.core.engine import (
    CadenceLocalEngine,
    EngineManager,
    MockASREngine,
    build_engine_manager,
    default_model_dir,
)
from noca_voice.core.normalizer import normalize_dev_transcript
from noca_voice.core.vad import EndpointingVAD, SpeechDetector, VADConfig, VADResult

__all__ = [
    "BYTES_PER_SECOND",
    "CHANNELS",
    "DEFAULT_BLOCK_MS",
    "SAMPLE_RATE",
    "SAMPLE_WIDTH_BYTES",
    "AudioCapture",
    "AudioRingBuffer",
    "CadenceLocalEngine",
    "EndpointingVAD",
    "EngineManager",
    "MockASREngine",
    "SpeechDetector",
    "VADConfig",
    "VADResult",
    "build_engine_manager",
    "check_microphone_access",
    "compute_rms",
    "default_model_dir",
    "normalize_dev_transcript",
    "pcm_duration_ms",
    "read_pcm_from_file",
]
