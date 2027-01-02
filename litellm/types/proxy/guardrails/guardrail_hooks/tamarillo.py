from __future__ import annotations

import re
from typing import Final, Literal

from pydantic import ConfigDict, Field, field_validator

from litellm.types.llms.base import LiteLLMBaseModel

from .base import GuardrailConfigModel

_HF_MODEL_ID_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_hf_model_id(value: str | None) -> str | None:
    if value is None or value == "":
        return value
    if ".." in value or not _HF_MODEL_ID_PATTERN.fullmatch(value):
        raise ValueError("Model ID must be a valid Hugging Face repository identifier in 'org/model' format.")
    return value


class TamarilloGuardrailConfigModelOptionalParams(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    backend: Literal["onnx", "torch"] | None = Field(
        default=None,
        description="Local inference backend ('onnx' or 'torch'). Leave empty for the package default ('onnx').",
    )
    pii_model: str | None = Field(
        default=None,
        description="Hugging Face model ID for local PII and secrets redaction. Leave empty for the package default.",
    )
    injection_model: str | None = Field(
        default=None,
        description="Hugging Face model ID for prompt injection span detection. Leave empty for the package default.",
    )
    toxicity_model: str | None = Field(
        default=None,
        description="Hugging Face model ID for toxicity and safety screening. Leave empty for the package default.",
    )
    gibberish_model: str | None = Field(
        default=None,
        description="Optional Hugging Face model ID for gibberish/noise filtering. Leave empty to keep it off.",
    )
    block_on_injection: bool | None = Field(
        default=None,
        description="Block requests when prompt injection is detected (true), or sanitize spans inline (false).",
    )
    redact_pii: bool | None = Field(
        default=None,
        description="Redact detected PII and secrets in-place when true.",
    )
    injection_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Detection threshold for prompt injection spans.",
    )
    pii_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for PII and secrets redaction.",
    )
    toxicity_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for toxicity labels.",
    )
    safety_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for safety categories.",
    )
    gibberish_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for gibberish/noise filtering.",
    )
    threads: int | None = Field(
        default=None,
        gt=0,
        description="ONNX Runtime intra-op CPU thread count. Leave empty for the package default.",
    )

    @field_validator("pii_model", "injection_model", "toxicity_model", "gibberish_model")
    @classmethod
    def _check_model_id(cls, value: str | None) -> str | None:
        return _validate_hf_model_id(value)


class TamarilloGuardrailConfigModel(GuardrailConfigModel[TamarilloGuardrailConfigModelOptionalParams]):
    model_config = ConfigDict(frozen=True)

    @staticmethod
    def ui_friendly_name() -> str:
        return "Tamarillo"
