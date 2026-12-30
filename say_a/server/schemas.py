# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
"""Pydantic request/response schemas for Fish Audio, OpenAI Compat, Batch, and Memory APIs."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..config import (
    MAX_BATCH_ITEMS,
    PYTHON_MAX_NEW_TOKENS_LIMIT,
    PYTHON_MAX_TEMPERATURE,
    PYTHON_MAX_TOP_K,
)
from ..hardware import MEMORY_MODES
from .security import (
    ALLOWED_SAMPLE_RATES,
    MAX_AUDIO_B64_BYTES,
    MAX_REF_TEXT_CHARS,
    MAX_REFS,
    MAX_TEXT_CHARS,
)

FISH_AUDIO_MODEL_ALIASES = (
    "drama-3",
    "s3-pro",
    "s3-pro-free",
    "s2.1-pro",
    "s2.1-pro-free",
    "s2-pro",
    "s1",
    "irodori-v5",
)


class FishProsody(BaseModel):
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    volume: float = Field(default=0.0, ge=-20.0, le=20.0)


class FishReferenceAudio(BaseModel):
    """Official Fish Audio `ReferenceAudio` (raw bytes via msgpack or base64 via JSON)."""

    model_config = ConfigDict(extra="ignore")

    audio: Optional[Union[bytes, str]] = None
    text: str = Field(default="", max_length=MAX_REF_TEXT_CHARS)
    audio_base64: Optional[str] = Field(default=None, max_length=MAX_AUDIO_B64_BYTES)
    audio_path: Optional[str] = Field(default=None, max_length=512)
    speaker_id: Optional[int] = Field(default=None, ge=0, le=15)
    lang: str = Field(default="auto", max_length=16)
    start_sec: Optional[float] = Field(default=None, ge=0.0, le=3600.0)
    end_sec: Optional[float] = Field(default=None, gt=0.0, le=3600.0)


class FishBatchItem(BaseModel):
    """Single item inside `POST /v1/tts/batch`."""

    model_config = ConfigDict(extra="ignore")

    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)
    temperature: Optional[float] = Field(default=None, ge=0.05, le=PYTHON_MAX_TEMPERATURE)
    top_p: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1, le=PYTHON_MAX_TOP_K)
    max_new_tokens: Optional[int] = Field(default=None, ge=0, le=PYTHON_MAX_NEW_TOKENS_LIMIT)
    references: Optional[List[FishReferenceAudio]] = Field(default=None, max_length=MAX_REFS)
    reference_id: Optional[Union[str, List[str]]] = None

    @field_validator("reference_id")
    @classmethod
    def _validate_item_ref_id(cls, v: Optional[Union[str, List[str]]]) -> Optional[Union[str, List[str]]]:
        if isinstance(v, list):
            if len(v) > MAX_REFS:
                raise ValueError(f"At most {MAX_REFS} reference_id entries are supported.")
            return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(v, str):
            s = v.strip()
            return s or None
        return v


class FishBatchTTSRequest(BaseModel):
    """Batch synthesis payload for `POST /v1/tts/batch` (1..32 sequential GPU items)."""

    model_config = ConfigDict(extra="ignore")

    items: List[Union[str, FishBatchItem]] = Field(..., min_length=1, max_length=MAX_BATCH_ITEMS)
    model: Optional[str] = Field(default=None, max_length=256)
    format: Literal["wav", "pcm", "mp3", "opus"] = "wav"
    mp3_bitrate: Literal[64, 128, 192] = 128
    opus_bitrate: Literal[-1000, 24, 32, 48, 64] = -1000
    sample_rate: Optional[int] = None
    references: List[FishReferenceAudio] = Field(default_factory=list, max_length=MAX_REFS)
    reference_id: Optional[Union[str, List[str]]] = None
    max_new_tokens: int = Field(default=1024, ge=0, le=PYTHON_MAX_NEW_TOKENS_LIMIT)
    top_p: float = Field(default=0.8, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=0.9, le=2.0)
    temperature: float = Field(default=0.8, ge=0.05, le=PYTHON_MAX_TEMPERATURE)
    top_k: int = Field(default=PYTHON_MAX_TOP_K, ge=1, le=PYTHON_MAX_TOP_K)
    prosody: Optional[FishProsody] = None
    speaker_mode: str = Field(default="one take per line", max_length=64)
    voice_guidance: float = Field(default=0.0, ge=0.0, le=3.0)
    language: str = Field(default="auto", max_length=16)
    extra: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("sample_rate")
    @classmethod
    def _validate_sr(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and int(v) not in ALLOWED_SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {ALLOWED_SAMPLE_RATES}")
        return v

    @field_validator("reference_id")
    @classmethod
    def _validate_batch_ref_id(cls, v: Optional[Union[str, List[str]]]) -> Optional[Union[str, List[str]]]:
        if isinstance(v, list):
            if len(v) > MAX_REFS:
                raise ValueError(f"At most {MAX_REFS} reference_id entries are supported.")
            return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(v, str):
            s = v.strip()
            return s or None
        return v

    @model_validator(mode="after")
    def _normalize_and_validate_items(self) -> "FishBatchTTSRequest":
        normalized: List[FishBatchItem] = []
        for idx, raw_item in enumerate(self.items):
            if isinstance(raw_item, str):
                normalized.append(FishBatchItem(text=raw_item))
            else:
                if raw_item.reference_id and raw_item.references:
                    raise ValueError(f"Batch item {idx} cannot combine reference_id and references.")
                normalized.append(raw_item)
        if self.reference_id and self.references:
            raise ValueError("Do not combine shared reference_id and shared references in the same batch request.")
        self.items = normalized
        return self


class FishTTSRequest(BaseModel):
    """Exact mirror of Fish Audio `POST /v1/tts` (`ServeTTSRequest`)."""

    model_config = ConfigDict(extra="ignore")

    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    model: Optional[str] = Field(default=None, max_length=256)
    chunk_length: int = Field(default=200, ge=100, le=300)
    format: Literal["wav", "pcm", "mp3", "opus"] = "mp3"
    mp3_bitrate: Literal[64, 128, 192] = 128
    opus_bitrate: Literal[-1000, 24, 32, 48, 64] = -1000
    sample_rate: Optional[int] = None
    references: List[FishReferenceAudio] = Field(default_factory=list, max_length=MAX_REFS)
    reference_id: Optional[Union[str, List[str]]] = None
    normalize: bool = True
    latency: Literal["normal", "balanced", "low"] = "normal"
    streaming: Optional[bool] = None
    stream: Optional[bool] = None
    max_new_tokens: int = Field(default=1024, ge=0, le=PYTHON_MAX_NEW_TOKENS_LIMIT)
    top_p: float = Field(default=0.8, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=0.9, le=2.0)
    temperature: float = Field(default=0.8, ge=0.05, le=PYTHON_MAX_TEMPERATURE)
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)
    prosody: Optional[FishProsody] = None

    speaker_mode: str = Field(default="one take per line", max_length=64)
    voice_guidance: float = Field(default=0.0, ge=0.0, le=3.0)
    batch_size: int = Field(default=1, ge=1, le=128)
    top_k: int = Field(default=PYTHON_MAX_TOP_K, ge=1, le=PYTHON_MAX_TOP_K)
    language: str = Field(default="auto", max_length=16)
    extra: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("sample_rate")
    @classmethod
    def _validate_sr(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and int(v) not in ALLOWED_SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {ALLOWED_SAMPLE_RATES}")
        return v

    @field_validator("reference_id")
    @classmethod
    def _validate_ref_id(cls, v: Optional[Union[str, List[str]]]) -> Optional[Union[str, List[str]]]:
        if isinstance(v, list):
            if len(v) > MAX_REFS:
                raise ValueError(f"At most {MAX_REFS} reference_id entries are supported.")
            return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(v, str):
            s = v.strip()
            return s or None
        return v

    def is_streaming(self) -> bool:
        if self.streaming is not None:
            return bool(self.streaming)
        if self.stream is not None:
            return bool(self.stream)
        return self.latency == "low"


class FishModelPatchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: Optional[str] = Field(default=None, min_length=1, max_length=128)
    description: Optional[str] = Field(default=None, max_length=1000)
    visibility: Optional[Literal["public", "unlist", "private"]] = None
    tags: Optional[List[str]] = Field(default=None, max_length=16)


class OpenAISpeechCompatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = Field(default="drama-3", max_length=64)
    input: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    voice: Optional[str] = Field(default=None, max_length=128)
    response_format: Literal["wav", "pcm", "mp3", "opus"] = "wav"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    references: List[FishReferenceAudio] = Field(default_factory=list, max_length=MAX_REFS)
    temperature: float = Field(default=0.8, ge=0.05, le=PYTHON_MAX_TEMPERATURE)
    seed: Optional[int] = Field(default=42, ge=0, le=2**31 - 1)
    stream: bool = False
    speaker_mode: str = Field(default="one take per line", max_length=64)
    voice_guidance: float = Field(default=0.0, ge=0.0, le=3.0)
    batch_size: int = Field(default=1, ge=1, le=128)
    irodori: Optional[Dict[str, Any]] = None


class MemoryClearCacheRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    clear_prefix: bool = True
    clear_refs: bool = True
    release_runner: bool = True
    timeout: float = Field(default=30.0, ge=0.1, le=120.0)


class MemoryUnloadRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    timeout: float = Field(default=30.0, ge=0.1, le=120.0)


class MemoryReloadRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    memory_mode: Optional[str] = Field(default=None, max_length=32)
    vram_budget_gib: Optional[float] = Field(default=None, ge=0.0, le=512.0)
    clear_vram_budget: bool = False
    model_name: Optional[str] = Field(default=None, max_length=256)
    device: Optional[str] = Field(default=None, max_length=128)
    backend: Optional[str] = Field(default=None, max_length=32)
    family: Optional[str] = Field(default=None, max_length=32)
    pin_experts: Optional[bool] = None

    @field_validator("memory_mode")
    @classmethod
    def _validate_mem_mode(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {MEMORY_MODES}")
        return v
