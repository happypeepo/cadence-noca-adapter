"""Voice activity detection (RMS energy + optional Silero ONNX hook) and endpointing."""

from __future__ import annotations

import importlib
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from noca_voice.core.audio import SAMPLE_RATE, compute_rms, pcm_duration_ms


@dataclass(frozen=True)
class VADConfig:
    """Timing and sensitivity settings for end-of-speech endpointing."""

    silence_ms: int = 800
    timeout_ms: int = 15000
    energy_threshold: float = 0.015
    frame_ms: int = 30
    min_speech_ms: int = 90
    # Audio kept from before the detector fires, so soft onsets (the "a" in "approve") survive.
    pre_roll_ms: int = 300


@dataclass(frozen=True)
class VADResult:
    """Captured utterance and endpointing metadata returned by ``EndpointingVAD``."""

    pcm_16k_mono: bytes
    duration_ms: int
    speech_detected: bool
    timed_out: bool


class SpeechDetector:
    """Lightweight RMS energy detector with an optional Silero-ONNX inference hook."""

    def __init__(
        self,
        energy_threshold: float = 0.015,
        silero_model_path: Path | None = None,
        speech_probability_threshold: float = 0.5,
    ) -> None:
        self.energy_threshold = energy_threshold
        self.speech_probability_threshold = speech_probability_threshold
        self.silero_model_path = silero_model_path
        self._silero_session: Any = None
        self._silero_state: Any = None
        self._backend = "rms_energy"
        self._maybe_load_silero(silero_model_path)

    def _maybe_load_silero(self, model_path: Path | None) -> None:
        if model_path is None or not Path(model_path).is_file():
            return
        try:
            ort = importlib.import_module("onnxruntime")

            self._silero_session = ort.InferenceSession(str(model_path))
            self._silero_state = np.zeros((2, 1, 128), dtype=np.float32)
            self._backend = "silero_onnx"
        except Exception:
            self._silero_session = None
            self._silero_state = None
            self._backend = "rms_energy"

    @property
    def backend(self) -> str:
        """Active detection backend: ``'silero_onnx'`` or ``'rms_energy'``."""
        return self._backend

    @property
    def using_silero(self) -> bool:
        """True when a Silero ONNX session was loaded and is active."""
        return self._silero_session is not None

    def _is_speech_silero(self, frame: bytes) -> bool:
        if not frame or len(frame) % 2 != 0:
            return False
        audio = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        inputs: dict[str, Any] = {
            "input": audio.reshape(1, -1),
            "sr": np.array(SAMPLE_RATE, dtype=np.int64),
            "state": self._silero_state,
        }
        outputs = self._silero_session.run(None, inputs)
        probability = float(np.asarray(outputs[0]).reshape(-1)[0])
        if len(outputs) > 1:
            self._silero_state = outputs[1]
        return probability >= self.speech_probability_threshold

    def is_speech(self, frame: bytes) -> bool:
        """Return True if the PCM frame contains speech."""
        if self._silero_session is not None:
            try:
                return self._is_speech_silero(frame)
            except Exception:
                # Fall back cleanly to RMS energy if ONNX runtime rejects the frame shape/model.
                self._silero_session = None
                self._silero_state = None
                self._backend = "rms_energy"
        return compute_rms(frame) >= self.energy_threshold


class EndpointingVAD:
    """Capture a single utterance, stopping after trailing silence or timeout."""

    def __init__(
        self,
        config: VADConfig | None = None,
        detector: SpeechDetector | None = None,
    ) -> None:
        self.config = config if config is not None else VADConfig()
        self.detector = (
            detector
            if detector is not None
            else SpeechDetector(energy_threshold=self.config.energy_threshold)
        )

    def capture_utterance(
        self,
        frames: Iterable[bytes],
        clock: Callable[[], float] = time.monotonic,
    ) -> VADResult:
        """Accumulate speech frames until trailing silence or ``timeout_ms`` elapses."""
        cfg = self.config
        start_time = clock()
        total_frame_ms = 0

        speech_detected = False
        pending_speech_frames: list[bytes] = []
        pending_speech_ms = 0
        pre_roll: deque[bytes] = deque(maxlen=max(0, cfg.pre_roll_ms // cfg.frame_ms))
        collected = bytearray()

        silence_frame_ms = 0
        silence_started_at: float | None = None

        for frame in frames:
            now = clock()
            frame_ms = pcm_duration_ms(len(frame)) or cfg.frame_ms
            total_frame_ms += frame_ms
            elapsed_ms = max((now - start_time) * 1000.0, float(total_frame_ms))

            is_voice = self.detector.is_speech(frame)

            if not speech_detected:
                if is_voice:
                    pending_speech_frames.append(frame)
                    pending_speech_ms += frame_ms
                    if pending_speech_ms >= cfg.min_speech_ms:
                        speech_detected = True
                        for buffered in (*pre_roll, *pending_speech_frames):
                            collected.extend(buffered)
                        pending_speech_frames.clear()
                else:
                    pre_roll.extend(pending_speech_frames)
                    pre_roll.append(frame)
                    pending_speech_frames.clear()
                    pending_speech_ms = 0

                if not speech_detected and elapsed_ms >= cfg.timeout_ms:
                    return VADResult(
                        pcm_16k_mono=b"",
                        duration_ms=0,
                        speech_detected=False,
                        timed_out=True,
                    )
                continue

            collected.extend(frame)
            if is_voice:
                silence_frame_ms = 0
                silence_started_at = None
            else:
                if silence_started_at is None:
                    silence_started_at = now
                    silence_wall_ms = 0.0
                else:
                    silence_wall_ms = (now - silence_started_at) * 1000.0
                silence_frame_ms += frame_ms
                if max(float(silence_frame_ms), silence_wall_ms) >= cfg.silence_ms:
                    pcm = bytes(collected)
                    return VADResult(
                        pcm_16k_mono=pcm,
                        duration_ms=pcm_duration_ms(len(pcm)),
                        speech_detected=True,
                        timed_out=False,
                    )

            if elapsed_ms >= cfg.timeout_ms:
                pcm = bytes(collected)
                return VADResult(
                    pcm_16k_mono=pcm,
                    duration_ms=pcm_duration_ms(len(pcm)),
                    speech_detected=True,
                    timed_out=True,
                )

        if not speech_detected:
            # The mic iterator's own deadline usually ends the stream just before timeout_ms;
            # no speech at all must still read as a timeout so confirmations fail closed.
            return VADResult(
                pcm_16k_mono=b"",
                duration_ms=0,
                speech_detected=False,
                timed_out=True,
            )

        pcm = bytes(collected)
        return VADResult(
            pcm_16k_mono=pcm,
            duration_ms=pcm_duration_ms(len(pcm)),
            speech_detected=True,
            timed_out=False,
        )


__all__ = [
    "EndpointingVAD",
    "SpeechDetector",
    "VADConfig",
    "VADResult",
]
