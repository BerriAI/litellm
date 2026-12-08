# Derived from tm-v1-ai-guard-litellm-plugin revision 6cafc143f62962a98d4eb5abe9f608c61ff194d4.
# This file has been modified for integration into LiteLLM.

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field


class TrendAISettings(BaseModel, frozen=True):
    app_name: str | None = None
    unreachable_fallback: Literal["fail_closed", "fail_open"] = "fail_closed"
    timeout: float = 5.0
    stream_overlap_size: int = 256
    response_content_chunk_size_bytes: int = 49_500
    request_content_chunk_size_bytes: int = 49_500
    streaming_buffer_until_moderated: bool = True


class TrendAIChatMessage(BaseModel, frozen=True):
    role: Literal["assistant"] = "assistant"
    content: str


class TrendAIChatChoice(BaseModel, frozen=True):
    index: int = 0
    message: TrendAIChatMessage
    finish_reason: Literal["stop"] = "stop"


class TrendAIChatCompletionPayload(BaseModel, frozen=True):
    """The OpenAI chat-completion shape Trend AI Guard scans model output as."""

    id: str = "chatcmpl-stream"
    object: Literal["chat.completion"] = "chat.completion"
    created: int = 0
    model: str
    choices: tuple[TrendAIChatChoice, ...]

    @classmethod
    def for_content(cls, content: str, model: str) -> "TrendAIChatCompletionPayload":
        return cls(model=model, choices=(TrendAIChatChoice(message=TrendAIChatMessage(content=content)),))


class TrendAIRedactedMessage(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    content: str | None = None


class TrendAIRedactedChoice(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    message: TrendAIRedactedMessage | None = None


class TrendAIRedactedResponse(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    choices: tuple[TrendAIRedactedChoice, ...] = ()


class TrendAIRedactedPrompt(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    prompt: str | None = None


class TrendAISensitiveRule(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    id: str = ""


class TrendAISensitiveInformation(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    has_policy_violation: bool = Field(default=False, alias="hasPolicyViolation")
    rules: tuple[TrendAISensitiveRule, ...] = ()


class TrendAIPromptAttack(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    has_policy_violation: bool = Field(default=False, alias="hasPolicyViolation")
    confidence_score: float | None = Field(default=None, alias="confidenceScore")


class TrendAIHarmfulContent(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    category: str | None = None
    has_policy_violation: bool = Field(default=False, alias="hasPolicyViolation")
    confidence_score: float | None = Field(default=None, alias="confidenceScore")


class TrendAIResponse(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    action: str
    reasons: tuple[str, ...] = ()
    reason: str = ""
    redacted_request: Mapping[str, object] | None = Field(default=None, alias="redactedRequest")
    sensitive_information: TrendAISensitiveInformation | None = Field(default=None, alias="sensitiveInformation")
    prompt_attacks: tuple[TrendAIPromptAttack, ...] | None = Field(default=None, alias="promptAttacks")
    harmful_content: tuple[TrendAIHarmfulContent, ...] | None = Field(default=None, alias="harmfulContent")


class TrendAIErrorDetail(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    code: str = ""
    message: str = ""


class TrendAIErrorResponse(BaseModel, frozen=True):
    model_config = ConfigDict(extra="ignore")

    error: TrendAIErrorDetail = TrendAIErrorDetail()


@dataclass(frozen=True, slots=True)
class TrendAIAllow:
    kind: Literal["allow"] = "allow"
    redacted_content: str | None = None
    masked_entity_count: tuple[tuple[str, int], ...] = ()
    detected_categories: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class TrendAIBlock:
    reason: str
    status_code: int = 400
    kind: Literal["block"] = "block"


@dataclass(frozen=True, slots=True)
class TrendAIRedactionFailure:
    reason: str
    kind: Literal["redaction_failure"] = "redaction_failure"


@dataclass(frozen=True, slots=True)
class TrendAIProviderFailure:
    reason: str
    status_code: int | None = None
    kind: Literal["provider_failure"] = "provider_failure"


TrendAIScanResult: TypeAlias = TrendAIAllow | TrendAIBlock | TrendAIRedactionFailure | TrendAIProviderFailure


@dataclass(frozen=True, slots=True)
class TrendAITextWindow:
    text: str
    start: int


@dataclass(frozen=True, slots=True)
class TrendAIWindowScan:
    window: TrendAITextWindow
    result: TrendAIScanResult
