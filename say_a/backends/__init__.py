"""Say-A TTS backend registry (CC BY-NC-SA 4.0 — zero GPL/BSL dependencies)."""
from __future__ import annotations

from .audiocpp import AUDIOCPP_TTS_FAMILIES, DEFAULT_AUDIOCPP_BIN, AudioCppBackend, infer_family_from_filename
from .base import (
    DRAMA3_SPEAKER_MODES,
    PCM,
    BackendEvent,
    BaseTTSBackend,
    CancelToken,
    Outcome,
    SpeakerRef,
    SynthesisRequest,
    SynthesisResult,
    collect_events,
    events_to_tuples,
)
from .dry_run import DryRunBackend
from .fitq_drama3 import FitqDrama3Backend
from .gptsovits_http import GPTSoVITSHttpBackend
from .http_omni import HttpOmniBackend
from .irodori_native import IrodoriNativeBackend
from .say_a_native import SayANativeBackend

PERMISSIVE_BACKENDS = ("say_a_native", "audiocpp", "fitq_drama3", "irodori_native", "gptsovits_http", "http_omni", "dry_run")


def make_backend(name: str) -> BaseTTSBackend:
    if name == "say_a_native":
        return SayANativeBackend()
    if name == "audiocpp":
        return AudioCppBackend()
    if name == "fitq_drama3":
        return FitqDrama3Backend()
    if name == "irodori_native":
        return IrodoriNativeBackend()
    if name == "gptsovits_http":
        return GPTSoVITSHttpBackend()
    if name == "http_omni":
        return HttpOmniBackend()
    if name == "dry_run":
        return DryRunBackend()
    raise ValueError(f"허용되지 않거나 알 수 없는 백엔드입니다: {name}")


__all__ = [
    "AUDIOCPP_TTS_FAMILIES",
    "DEFAULT_AUDIOCPP_BIN",
    "DRAMA3_SPEAKER_MODES",
    "PERMISSIVE_BACKENDS",
    "AudioCppBackend",
    "BackendEvent",
    "BaseTTSBackend",
    "CancelToken",
    "DryRunBackend",
    "FitqDrama3Backend",
    "GPTSoVITSHttpBackend",
    "HttpOmniBackend",
    "IrodoriNativeBackend",
    "Outcome",
    "PCM",
    "SayANativeBackend",
    "SpeakerRef",
    "SynthesisRequest",
    "SynthesisResult",
    "collect_events",
    "events_to_tuples",
    "infer_family_from_filename",
    "make_backend",
]
