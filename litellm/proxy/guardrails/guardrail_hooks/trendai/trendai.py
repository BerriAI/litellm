import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from itertools import chain
from typing import Final, Literal, TypeAlias

import httpx
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict, Unpack, assert_never

from litellm._logging import verbose_proxy_logger
from litellm._version import version as litellm_version
from litellm.exceptions import GuardrailRaisedException, Timeout
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # the decorator is untyped upstream
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.guardrail_translation.utils import message_slot_texts
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # the factory's params are untyped upstream
    httpxSpecialProvider,
)
from litellm.proxy.guardrails.guardrail_hooks.stream_rewrite import stream_cannot_carry_a_rewrite
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.guardrail_hooks.trendai import TrendAIGuardrailConfigModel
from litellm.types.utils import GenericGuardrailAPIInputs

SCAN_PATH: Final = "/applyGuardrails"
RESPONSE_REQUEST_TYPE: Final = "OpenAIChatCompletionResponseV1"
SENSITIVE_DATA_ERROR_CODE: Final = "SensitiveDataDetected"
DEFAULT_APP_NAME: Final = "litellm"
DEFAULT_TIMEOUT_SECONDS: Final = 10.0
DEFAULT_BLOCK_REASON: Final = "policy violation"
UNDELIVERABLE_REDACTION_REASON: Final = "sensitive data in a streamed response that cannot be masked on this route"

# AI Guard answers HTTP 413 above 102400 bytes of request body (observed 2026-12-01), so longer
# texts are scanned in windows that leave room for the JSON envelope around them.
MAX_WINDOW_BYTES: Final = 90_000
MAX_CONCURRENT_SCANS: Final = 8

SUPPORTED_EVENT_HOOKS: Final = (GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call)

InputType: TypeAlias = Literal["request", "response"]


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    pass


class _RedactedMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: str | None = None


class _RedactedChoice(BaseModel):
    model_config = ConfigDict(frozen=True)

    message: _RedactedMessage | None = None


class _RedactedPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt: str | None = None
    choices: tuple[_RedactedChoice, ...] = ()


class _Verdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    action: str = ""
    reasons: tuple[str, ...] = ()
    redacted: _RedactedPayload | None = Field(default=None, alias="redactedRequest")


class _ErrorDetail(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str = ""
    message: str = ""


class _ErrorBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    error: _ErrorDetail = _ErrorDetail()


@dataclass(frozen=True, slots=True)
class _Allowed:
    text: str


@dataclass(frozen=True, slots=True)
class _Blocked:
    reason: str


@dataclass(frozen=True, slots=True)
class _NotEvaluated:
    detail: str


_Outcome: TypeAlias = _Allowed | _Blocked | _NotEvaluated


def _encoded_size(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8"))


def _windows(text: str) -> tuple[str, ...]:
    if len(text) < 2 or _encoded_size(text) <= MAX_WINDOW_BYTES:
        return (text,)
    middle: Final = len(text) // 2
    after_whitespace: Final = max(text.rfind(" ", 0, middle), text.rfind("\n", 0, middle)) + 1
    cut: Final = after_whitespace or middle
    return (*_windows(text[:cut]), *_windows(text[cut:]))


def _latest_user_message_texts(inputs: GenericGuardrailAPIInputs) -> range | None:
    """Positions in ``texts`` taken from the latest user message, or None when the two cannot be lined up."""
    messages: Final[Sequence[Mapping[str, object]]] = inputs.get("structured_messages") or []
    texts_per_message: Final = tuple(message_slot_texts(message) for message in messages)
    if not messages or [*chain.from_iterable(texts_per_message)] != (inputs.get("texts") or []):
        return None
    latest: Final = max(
        (index for index, message in enumerate(messages) if message.get("role") == "user"), default=None
    )
    if latest is None:
        return range(0)
    start: Final = sum(len(texts) for texts in texts_per_message[:latest])
    return range(start, start + len(texts_per_message[latest]))


def _payload(text: str, input_type: InputType, model: str | None) -> Mapping[str, object]:
    if input_type == "request":
        return {"prompt": text}
    return {
        "id": "chatcmpl-litellm",
        "object": "chat.completion",
        "created": 0,
        "model": model or "unknown",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    }


def _redacted_text(redacted: _RedactedPayload | None, input_type: InputType) -> str | None:
    if redacted is None:
        return None
    if input_type == "request":
        return redacted.prompt
    message: Final = redacted.choices[0].message if redacted.choices else None
    return message.content if message is not None else None


def _outcome_of_verdict(verdict: _Verdict, text: str, input_type: InputType) -> _Outcome:
    action: Final = verdict.action.lower()
    if action == "block":
        return _Blocked(", ".join(verdict.reasons) or DEFAULT_BLOCK_REASON)
    if action != "allow":
        return _NotEvaluated(f"unrecognized action {verdict.action!r}")
    redacted: Final = _redacted_text(verdict.redacted, input_type)
    return _Allowed(text if redacted is None else redacted)


def _error_detail(response: httpx.Response) -> _ErrorDetail:
    try:
        return _ErrorBody.model_validate(response.json()).error
    except ValueError:
        return _ErrorDetail()


def _outcome_of_error_status(response: httpx.Response) -> _Outcome:
    detail: Final = _error_detail(response)
    # AI Guard reports sensitive data its policy blocks as an error status, not as a Block action
    # (HTTP 403 SensitiveDataDetected, observed 2026-12-01).
    if response.status_code == HTTPStatus.FORBIDDEN and detail.code == SENSITIVE_DATA_ERROR_CODE:
        return _Blocked(detail.message or DEFAULT_BLOCK_REASON)
    return _NotEvaluated(
        " ".join(part for part in (f"HTTP {response.status_code}", detail.code, detail.message) if part)
    )


class TrendAIGuardrail(CustomGuardrail):
    """Scans prompts and responses with TrendAI Vision One AI Guard."""

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        app_name: str | None = None,
        unreachable_fallback: Literal["fail_closed", "fail_open"] = "fail_closed",
        experimental_use_latest_role_message_only: bool | None = None,
        supported_event_hooks: list[GuardrailEventHooks] | None = None,  # mutable-ok: matches CustomGuardrail.__init__
        async_handler: AsyncHTTPHandler | None = None,
        **kwargs: Unpack[_CustomGuardrailOptions],  # kwargs-ok: passed straight through to CustomGuardrail.__init__
    ) -> None:
        self.api_base: Final = (
            (api_base or os.getenv("TRENDAI_AI_GUARD_BASE_URL", "")).rstrip("/").removesuffix(SCAN_PATH)
        )
        self.api_key: Final = api_key or os.getenv("TMV1_API_KEY")
        self.app_name: Final = app_name or os.getenv("TMV1_APPLICATION_NAME") or DEFAULT_APP_NAME
        self.unreachable_fallback: Final = unreachable_fallback
        self.experimental_use_latest_role_message_only: Final = experimental_use_latest_role_message_only is True
        self.async_handler: Final = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback
        )
        # A masked response must replace the text the model produced, which a stream can only do
        # once the whole response has been scanned.
        self.streaming_transform_mode: Final[Literal["block_only", "incremental_diff"]] = "incremental_diff"
        self.streaming_end_of_stream_only: Final = True
        self.streaming_buffer_until_moderated: Final = True

        if not self.api_base:
            raise ValueError(
                "TrendAIGuardrail requires api_base, or the TRENDAI_AI_GUARD_BASE_URL environment variable."
            )
        if not self.api_key:
            raise ValueError("TrendAIGuardrail requires api_key, or the TMV1_API_KEY environment variable.")

        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # parent takes untyped **kwargs
            supported_event_hooks=supported_event_hooks or [*SUPPORTED_EVENT_HOOKS],
            **kwargs,
        )

    @staticmethod
    def get_config_model() -> type[TrendAIGuardrailConfigModel] | None:
        return TrendAIGuardrailConfigModel

    def supports_structured_messages(self) -> bool:
        return False

    def supports_scan_only_tool_results(self) -> bool:
        return not self.experimental_use_latest_role_message_only

    def _texts_to_scan(self, inputs: GenericGuardrailAPIInputs, input_type: InputType) -> range:
        every_text: Final = range(len(inputs.get("texts") or []))
        if not self.experimental_use_latest_role_message_only or input_type != "request":
            return every_text
        latest_user_message: Final = _latest_user_message_texts(inputs)
        return every_text if latest_user_message is None else latest_user_message

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: the base class declares this parameter as a dict
        input_type: InputType,
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = inputs.get("texts") or []
        scanned: Final = self._texts_to_scan(inputs, input_type)
        windows_per_text: Final = tuple(_windows(text) for text in texts[scanned.start : scanned.stop])
        limiter: Final = asyncio.Semaphore(MAX_CONCURRENT_SCANS)
        outcomes_per_text: Final = await asyncio.gather(
            *(self._scan_windows(windows, input_type, inputs.get("model"), limiter) for windows in windows_per_text)
        )

        blocked: Final = next(
            (outcome for outcome in chain.from_iterable(outcomes_per_text) if isinstance(outcome, _Blocked)), None
        )
        if blocked is not None:
            raise self._blocked(blocked.reason)

        passed_texts: Final = [
            *texts[: scanned.start],
            *(
                self._passed_text(outcomes, windows, input_type)
                for outcomes, windows in zip(outcomes_per_text, windows_per_text, strict=True)
            ),
            *texts[scanned.stop :],
        ]
        if passed_texts == texts:
            return inputs
        if input_type == "response" and stream_cannot_carry_a_rewrite(request_data):
            raise self._blocked(UNDELIVERABLE_REDACTION_REASON)
        return {**inputs, "texts": passed_texts}

    async def _scan_windows(
        self, windows: Sequence[str], input_type: InputType, model: str | None, limiter: asyncio.Semaphore
    ) -> tuple[_Outcome, ...]:
        return tuple(await asyncio.gather(*(self._scan(window, input_type, model, limiter) for window in windows)))

    async def _scan(self, text: str, input_type: InputType, model: str | None, limiter: asyncio.Semaphore) -> _Outcome:
        if not text.strip():
            return _Allowed(text)
        try:
            async with limiter:
                response: Final = await self.async_handler.post(
                    f"{self.api_base}{SCAN_PATH}",
                    json=_payload(text, input_type, model),
                    headers=self._headers(input_type),
                    timeout=self.timeout or DEFAULT_TIMEOUT_SECONDS,
                )
            return _outcome_of_verdict(_Verdict.model_validate(response.json()), text, input_type)
        except httpx.HTTPStatusError as status_error:
            return _outcome_of_error_status(status_error.response)
        except (httpx.HTTPError, Timeout, ValueError) as error:
            return _NotEvaluated(f"{type(error).__name__}: {error}")

    def _headers(self, input_type: InputType) -> Mapping[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "TMV1-Application-Name": self.app_name,
            "TMV1-Client-Name": "litellm",
            "TMV1-Client-Version": litellm_version,
            "prefer": "redact-pii,return=representation",
            **({"TMV1-Request-Type": RESPONSE_REQUEST_TYPE} if input_type == "response" else {}),
        }

    def _passed_text(self, outcomes: Sequence[_Outcome], windows: Sequence[str], input_type: InputType) -> str:
        return "".join(
            self._passed_window(outcome, window, input_type) for outcome, window in zip(outcomes, windows, strict=True)
        )

    def _passed_window(self, outcome: _Outcome, window: str, input_type: InputType) -> str:
        match outcome:
            case _Allowed():
                return outcome.text
            case _Blocked():
                raise self._blocked(outcome.reason)
            case _NotEvaluated():
                if self.unreachable_fallback != "fail_open":
                    raise GuardrailRaisedException(
                        guardrail_name=self.guardrail_name,
                        message=f"TrendAI could not evaluate the {input_type}: {outcome.detail}",
                    )
                verbose_proxy_logger.critical(
                    "TrendAI could not evaluate the %s (fail_open, proceeding unscanned). guardrail_name=%s detail=%s",
                    input_type,
                    self.guardrail_name,
                    outcome.detail,
                )
                return window
            case _:
                assert_never(outcome)

    def _blocked(self, reason: str) -> GuardrailRaisedException:
        return GuardrailRaisedException(
            guardrail_name=self.guardrail_name,
            message=f"Blocked by TrendAI: {reason}",
            blocked_content=True,
        )
