"""noca-voice-ingress: Plug-and-play local ASR adapter and NOCA control-plane daemon."""

from noca_voice.config import Settings
from noca_voice.sdk import confirm, listen
from noca_voice.types import ConfirmResult, TranscriptResult

__version__ = "0.1.0"

__all__ = [
    "ConfirmResult",
    "Settings",
    "TranscriptResult",
    "__version__",
    "confirm",
    "listen",
]
