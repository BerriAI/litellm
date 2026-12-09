# Derived from tm-v1-ai-guard-litellm-plugin revision 6cafc143f62962a98d4eb5abe9f608c61ff194d4.
# This file has been modified for integration into LiteLLM.

import asyncio
import os
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from http import HTTPStatus
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, Literal, NoReturn, Protocol
from urllib.parse import SplitResult, urlsplit, urlunsplit

import httpx
from pydantic import ValidationError
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm._version import version as litellm_version
from litellm.exceptions import GuardrailRaisedException, Timeout
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # legacy decorator has an untyped signature
)
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # legacy client factory has an untyped params map
    httpxSpecialProvider,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.guardrails import GuardrailEventHooks, Mode, SupportedGuardrailIntegrations
from litellm.types.proxy.guardrails.guardrail_hooks.trendai import TrendAIGuardrailConfigModel
from litellm.types.utils import GenericGuardrailAPIInputs, GuardrailStatus

from ._models import (
    TrendAIAllow,
    TrendAIBlock,
    TrendAIChatCompletionPayload,
    TrendAIErrorDetail,
    TrendAIErrorResponse,
    TrendAIProviderFailure,
    TrendAIRedactedPrompt,
    TrendAIRedactedResponse,
    TrendAIRedactionFailure,
    TrendAIResponse,
    TrendAIScanResult,
    TrendAITextWindow,
    TrendAIWindowScan,
)
from ._text import (
    CombinedTexts,
    TextGroup,
    apply_window_redaction,
    combine_texts,
    split_group_redaction,
    utf8_windows,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

GUARDRAIL_NAME: Final = SupportedGuardrailIntegrations.TRENDAI.value
OPENAI_CHAT_COMPLETION_RESPONSE_V1: Final = "OpenAIChatCompletionResponseV1"
SENSITIVE_DATA_ERROR_CODE: Final = "SensitiveDataDetected"
MAX_SCAN_WINDOWS: Final = 64
RESPONSE_CONTENT_CHUNK_SIZE_BYTES: Final = 49_500
REQUEST_CONTENT_CHUNK_SIZE_BYTES: Final = 49_500
TMV1_CLIENT_NAME: Final = "litellm"
PLUGIN_VERSION: Final = "v0.1.3"
PROVIDER_UNAVAILABLE_STATUS: Final = 503
_APPLY_GUARDRAILS_PATH: Final = "/applyGuardrails"
_TREND_AI_SECURITY_PATH: Final = "/v3.0/aiSecurity"
_RESPONSE_MODEL: Final = "guardrailed-response"
_REDACTION_FAILED_MESSAGE: Final = "Trend AI Guard could not apply the requested redaction"
_SCAN_LIMIT_EXCEEDED_MESSAGE: Final = "Trend AI Guard scan limit exceeded"
_NO_ENTITIES: Final[Mapping[str, int]] = MappingProxyType({})


class _AsyncHTTPClient(Protocol):
    async def post(
        self,
        url: str,
        *,
        json: dict[str, object] | None = None,  # mutable-ok: injected HTTP handler requires dict payloads
        headers: dict[str, str] | None = None,  # mutable-ok: injected HTTP handler requires dict headers
        timeout: float | httpx.Timeout | None = None,
    ) -> httpx.Response: ...


class TrendAIGuardrail(CustomGuardrail):
    records_own_guardrail_information: ClassVar[bool] = True

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        app_name: str | None = None,
        unreachable_fallback: Literal["fail_closed", "fail_open"] = "fail_closed",
        timeout: float = 5.0,
        stream_overlap_size: int = 256,
        response_content_chunk_size_bytes: int = RESPONSE_CONTENT_CHUNK_SIZE_BYTES,
        request_content_chunk_size_bytes: int = REQUEST_CONTENT_CHUNK_SIZE_BYTES,
        async_handler: _AsyncHTTPClient | None = None,
        guardrail_name: str | None = None,
        event_hook: (  # mutable-ok: CustomGuardrail accepts lists of hooks
            GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None
        ) = None,
        default_on: bool = False,
        streaming_buffer_until_moderated: bool = True,
    ) -> None:
        resolved_api_key: Final = api_key or get_secret_str("TMV1_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "Trend AI Guard requires an API key. Pass api_key or set the TMV1_API_KEY environment variable."
            )

        resolved_api_base: Final = api_base or os.environ.get("TRENDAI_AI_GUARD_BASE_URL")
        if not resolved_api_base:
            raise ValueError(
                "Trend AI Guard requires an API base URL. Pass api_base or set the "
                "TRENDAI_AI_GUARD_BASE_URL environment variable."
            )
        if unreachable_fallback not in ("fail_closed", "fail_open"):
            raise ValueError("unreachable_fallback must be 'fail_closed' or 'fail_open'")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if stream_overlap_size < 0:
            raise ValueError("stream_overlap_size must be non-negative")
        if response_content_chunk_size_bytes < 1:
            raise ValueError("response_content_chunk_size_bytes must be greater than zero")
        if request_content_chunk_size_bytes < 1:
            raise ValueError("request_content_chunk_size_bytes must be greater than zero")

        self.api_key: str = resolved_api_key
        self.api_url: str = _build_apply_guardrails_url(resolved_api_base)
        self.app_name: str = app_name or os.environ.get("TMV1_APPLICATION_NAME", "litellm")
        self.unreachable_fallback: Literal["fail_closed", "fail_open"] = unreachable_fallback
        self.timeout = timeout
        self.stream_overlap_size: int = stream_overlap_size
        self.response_content_chunk_size_bytes: int = response_content_chunk_size_bytes
        self.request_content_chunk_size_bytes: int = request_content_chunk_size_bytes
        self.streaming_buffer_until_moderated: bool = streaming_buffer_until_moderated
        self.async_handler: _AsyncHTTPClient = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback,
            params={"follow_redirects": False},
        )

        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # base constructor retains untyped extension kwargs
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            supported_event_hooks=self.get_supported_event_hooks(),
        )

    @staticmethod
    def get_config_model() -> type[TrendAIGuardrailConfigModel] | None:
        return TrendAIGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:  # mutable-ok: CustomGuardrail contract
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.logging_only,
        ]

    def supports_structured_messages(self) -> bool:
        return False

    def _is_during_call_request(self) -> bool:
        return self._event_hook_is_event_type(GuardrailEventHooks.during_call) and not self._event_hook_is_event_type(
            GuardrailEventHooks.pre_call
        )

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail hook contract is a plain dict
        input_type: Literal["request", "response"],
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = tuple(inputs.get("texts") or ())
        match input_type:
            case "request":
                return await self._apply_request_guardrail(inputs, texts, request_data)
            case "response":
                return await self._apply_response_guardrail(inputs, texts, request_data)
            case _:
                assert_never(input_type)

    async def _apply_request_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        texts: tuple[str, ...],
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail hook contract is a plain dict
    ) -> GenericGuardrailAPIInputs:
        combined: Final = combine_texts(texts, inputs.get("structured_messages"))
        if not combined.content.strip():
            verbose_proxy_logger.debug("Trend AI Guard: no request text to scan")
            return inputs
        started_at: Final = time.time()
        skip_redaction: Final = self._is_during_call_request()
        event_type: Final = GuardrailEventHooks.during_call if skip_redaction else None
        windows: Final = utf8_windows(
            combined.content,
            chunk_size_bytes=self.request_content_chunk_size_bytes,
            overlap_chars=self.stream_overlap_size,
            max_windows=MAX_SCAN_WINDOWS + 1,
        )
        if len(windows) > MAX_SCAN_WINDOWS:
            self._raise_scan_limit_exceeded(request_data, started_at, event_type=event_type)
        scans: Final = await self._scan_windows(windows, _prompt_payload)
        verdict: Final = _window_verdict(scans)
        returned_redaction: Final = any(_is_redacting(scan.result) for scan in scans)
        has_redaction: Final = returned_redaction and not skip_redaction
        if returned_redaction and skip_redaction:
            verbose_proxy_logger.warning(
                "Trend AI Guard: skipping request redaction in during_call mode; use pre_call for request redaction"
            )
        if self._blocks_verdict(verdict) or not has_redaction:
            self._record_scan(verdict, request_data, started_at, event_type=event_type, redacted=has_redaction)
            self._enforce(verdict)
            return inputs
        redacted_texts: Final = await self._redact_combined(
            combined=combined,
            combined_scans=scans,
            combined_verdict=verdict,
            payload_builder=_prompt_payload,
            chunk_size_bytes=self.request_content_chunk_size_bytes,
            request_data=request_data,
            started_at=started_at,
        )
        return {**inputs, "texts": list(redacted_texts)}

    async def _apply_response_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        texts: tuple[str, ...],
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail hook contract is a plain dict
    ) -> GenericGuardrailAPIInputs:
        combined: Final = combine_texts(texts)
        if not combined.content.strip():
            verbose_proxy_logger.debug("Trend AI Guard: no response text to scan")
            return inputs
        model: Final = inputs.get("model") or _RESPONSE_MODEL
        started_at: Final = time.time()
        windows: Final = utf8_windows(
            combined.content,
            chunk_size_bytes=self.response_content_chunk_size_bytes,
            overlap_chars=self.stream_overlap_size,
            max_windows=MAX_SCAN_WINDOWS + 1,
        )
        if len(windows) > MAX_SCAN_WINDOWS:
            self._raise_scan_limit_exceeded(request_data, started_at, event_type=None)

        def build_response_payload(window: str) -> Mapping[str, object]:
            return _chat_completion_payload(window, model)

        scans: Final = await self._scan_windows(
            windows,
            build_response_payload,
            request_type=OPENAI_CHAT_COMPLETION_RESPONSE_V1,
        )
        verdict: Final = _window_verdict(scans)
        has_redaction: Final = any(_is_redacting(scan.result) for scan in scans)
        if self._blocks_verdict(verdict) or not has_redaction:
            self._record_scan(verdict, request_data, started_at, event_type=None, redacted=has_redaction)
            self._enforce(verdict)
            return inputs
        redacted_texts: Final = await self._redact_combined(
            combined=combined,
            combined_scans=scans,
            combined_verdict=verdict,
            payload_builder=build_response_payload,
            chunk_size_bytes=self.response_content_chunk_size_bytes,
            request_data=request_data,
            started_at=started_at,
            request_type=OPENAI_CHAT_COMPLETION_RESPONSE_V1,
        )
        redacted_inputs: Final[GenericGuardrailAPIInputs] = {
            **inputs,
            "texts": list(redacted_texts),
        }
        return redacted_inputs

    async def _redact_combined(
        self,
        *,
        combined: CombinedTexts,
        combined_scans: tuple[TrendAIWindowScan, ...],
        combined_verdict: TrendAIScanResult,
        payload_builder: Callable[[str], Mapping[str, object]],
        chunk_size_bytes: int,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail hook contract is a plain dict
        started_at: float,
        request_type: str | None = None,
    ) -> tuple[str, ...]:
        """Apply redactions directly for one message group, or isolate redaction per group to keep role boundaries."""
        if len(combined.groups) == 1:
            group: Final = combined.groups[0]
            redacted: Final = _merge_scans_redactions(group.content, combined_scans)
            split: Final = None if redacted is None else split_group_redaction(group, redacted)
            if split is None:
                self._raise_redaction_failure(request_data, started_at, event_type=None)
            self._record_scan(combined_verdict, request_data, started_at, event_type=None, redacted=True)
            self._enforce(combined_verdict)
            return split

        planned: Final = _plan_group_windows(
            combined.groups,
            chunk_size_bytes=chunk_size_bytes,
            overlap_chars=self.stream_overlap_size,
            max_total_windows=MAX_SCAN_WINDOWS - len(combined_scans),
        )
        if planned is None:
            self._raise_scan_limit_exceeded(request_data, started_at, event_type=None)

        scanned_groups: Final = tuple(
            [
                entry
                async for entry in self._iter_group_scans(
                    planned,
                    payload_builder,
                    request_type=request_type,
                    fail_closed_on_provider_failure=isinstance(combined_verdict, TrendAIAllow),
                )
            ]
        )
        all_group_scans: Final = tuple(chain.from_iterable(group_scans for _, group_scans in scanned_groups))
        verdict: Final = _window_verdict(all_group_scans)
        if self._blocks_verdict(verdict):
            self._record_scan(verdict, request_data, started_at, event_type=None, redacted=False)
            self._enforce(verdict)
        if isinstance(combined_verdict, TrendAIAllow) and isinstance(verdict, TrendAIProviderFailure):
            self._raise_redaction_failure(request_data, started_at, event_type=None)
        if len(scanned_groups) != len(planned) or not any(_is_redacting(scan.result) for scan in all_group_scans):
            self._raise_redaction_failure(request_data, started_at, event_type=None)

        resolved_groups: Final = tuple(
            _resolve_group_redaction(group, group_scans) for group, group_scans in scanned_groups
        )
        if any(parts is None for parts in resolved_groups):
            self._raise_redaction_failure(request_data, started_at, event_type=None)
        final_texts: Final = tuple(chain.from_iterable(parts for parts in resolved_groups if parts is not None))
        self._record_scan(verdict, request_data, started_at, event_type=None, redacted=True)
        self._enforce(verdict)
        return final_texts

    async def _iter_group_scans(
        self,
        planned: Sequence[tuple[TextGroup, tuple[TrendAITextWindow, ...]]],
        payload_builder: Callable[[str], Mapping[str, object]],
        *,
        request_type: str | None,
        fail_closed_on_provider_failure: bool,
    ) -> AsyncIterator[tuple[TextGroup, tuple[TrendAIWindowScan, ...]]]:
        for group, group_windows in planned:
            if not group_windows:
                yield (group, ())
                continue
            group_scans = await self._scan_windows(group_windows, payload_builder, request_type=request_type)
            yield (group, group_scans)
            group_verdict = _window_verdict(group_scans)
            if self._blocks_verdict(group_verdict) or (
                fail_closed_on_provider_failure and isinstance(group_verdict, TrendAIProviderFailure)
            ):
                return

    async def _scan_windows(
        self,
        windows: Sequence[TrendAITextWindow],
        payload_builder: Callable[[str], Mapping[str, object]],
        *,
        request_type: str | None = None,
    ) -> tuple[TrendAIWindowScan, ...]:
        return tuple(
            [
                scan
                async for scan in self._iter_window_scans(
                    windows,
                    payload_builder,
                    request_type=request_type,
                )
            ]
        )

    async def _iter_window_scans(
        self,
        windows: Sequence[TrendAITextWindow],
        payload_builder: Callable[[str], Mapping[str, object]],
        *,
        request_type: str | None = None,
    ) -> AsyncIterator[TrendAIWindowScan]:
        """Scan ``windows`` in order, stopping as soon as a verdict will block the request."""
        for window in windows:
            result = await self._scan_payload(
                payload_builder(window.text),
                request_type=request_type,
            )
            yield TrendAIWindowScan(window=window, result=result)
            if self._blocks_verdict(result):
                return

    def _raise_scan_limit_exceeded(
        self,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail hook contract is a plain dict
        started_at: float,
        *,
        event_type: GuardrailEventHooks | None,
    ) -> NoReturn:
        self._record_failure(_SCAN_LIMIT_EXCEEDED_MESSAGE, request_data, started_at, event_type=event_type)
        raise GuardrailRaisedException(
            guardrail_name=self.guardrail_name,
            message=_SCAN_LIMIT_EXCEEDED_MESSAGE,
            should_wrap_with_default_message=False,
            status_code=400,
        )

    def _raise_redaction_failure(
        self,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail hook contract is a plain dict
        started_at: float,
        *,
        event_type: GuardrailEventHooks | None,
    ) -> NoReturn:
        self._record_failure(_REDACTION_FAILED_MESSAGE, request_data, started_at, event_type=event_type)
        raise GuardrailRaisedException(
            guardrail_name=self.guardrail_name,
            message=_REDACTION_FAILED_MESSAGE,
            should_wrap_with_default_message=False,
            status_code=PROVIDER_UNAVAILABLE_STATUS,
        )

    def _blocks_verdict(self, result: TrendAIScanResult) -> bool:
        match result:
            case TrendAIAllow():
                return False
            case TrendAIBlock() | TrendAIRedactionFailure():
                return True
            case TrendAIProviderFailure():
                return self.unreachable_fallback != "fail_open"
            case _:
                assert_never(result)

    def _enforce(self, result: TrendAIScanResult) -> str | None:
        """Raise for a block, redaction failure, or fail-closed provider failure; else return redacted content."""
        match result:
            case TrendAIAllow(redacted_content=redacted_content):
                return redacted_content
            case TrendAIBlock(reason=reason, status_code=status_code):
                raise GuardrailRaisedException(
                    guardrail_name=self.guardrail_name,
                    message=f"Blocked by Trend AI Guard. Security violation: {reason}",
                    should_wrap_with_default_message=False,
                    status_code=status_code,
                    blocked_content=True,
                )
            case TrendAIRedactionFailure(reason=reason):
                raise GuardrailRaisedException(
                    guardrail_name=self.guardrail_name,
                    message=reason,
                    should_wrap_with_default_message=False,
                    status_code=PROVIDER_UNAVAILABLE_STATUS,
                )
            case TrendAIProviderFailure(reason=reason, status_code=status_code):
                if self.unreachable_fallback == "fail_open":
                    verbose_proxy_logger.warning(
                        "Trend AI Guard: %s (status=%s); allowing traffic (unreachable_fallback=fail_open)",
                        reason,
                        status_code,
                    )
                    return None
                verbose_proxy_logger.error(
                    "Trend AI Guard: %s (status=%s); blocking traffic (unreachable_fallback=fail_closed)",
                    reason,
                    status_code,
                )
                raise GuardrailRaisedException(
                    guardrail_name=self.guardrail_name,
                    message=f"Security Guard Error: {reason}",
                    should_wrap_with_default_message=False,
                    status_code=PROVIDER_UNAVAILABLE_STATUS,
                )
            case _:
                assert_never(result)

    def _record_scan(
        self,
        result: TrendAIScanResult,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail hook contract is a plain dict
        started_at: float,
        *,
        event_type: GuardrailEventHooks | None,
        redacted: bool | None = None,
    ) -> None:
        match result:
            case TrendAIAllow(
                redacted_content=redacted_content,
                masked_entity_count=masked_entity_count,
                detected_categories=detected_categories,
            ):
                is_redacted: Final = redacted_content is not None if redacted is None else redacted
                self._record(
                    _allow_record(is_redacted, detected_categories),
                    "success",
                    request_data,
                    started_at,
                    event_type=event_type,
                    masked_entity_count=(
                        _merge_entity_counts(_NO_ENTITIES, masked_entity_count) if is_redacted else _NO_ENTITIES
                    ),
                )
            case TrendAIBlock(reason=reason):
                self._record(
                    MappingProxyType({"action": "block", "reason": reason}),
                    "guardrail_intervened",
                    request_data,
                    started_at,
                    event_type=event_type,
                )
            case TrendAIRedactionFailure(reason=reason):
                self._record_failure(reason, request_data, started_at, event_type=event_type)
            case TrendAIProviderFailure(reason=reason, status_code=status_code):
                self._record(
                    MappingProxyType(
                        {
                            "description": reason,
                            "status_code": status_code,
                            "unreachable_fallback": self.unreachable_fallback,
                        }
                    ),
                    "guardrail_failed_to_respond",
                    request_data,
                    started_at,
                    event_type=event_type,
                )
            case _:
                assert_never(result)

    def _record_failure(
        self,
        description: str,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail hook contract is a plain dict
        started_at: float,
        *,
        event_type: GuardrailEventHooks | None,
    ) -> None:
        self._record(
            MappingProxyType({"description": description}),
            "guardrail_failed_to_respond",
            request_data,
            started_at,
            event_type=event_type,
        )

    def _record(
        self,
        guardrail_json_response: Mapping[str, object],
        guardrail_status: GuardrailStatus,
        request_data: dict[str, object],  # mutable-ok: CustomGuardrail hook contract is a plain dict
        started_at: float,
        *,
        event_type: GuardrailEventHooks | None,
        masked_entity_count: Mapping[str, int] = _NO_ENTITIES,
    ) -> None:
        ended_at: Final = time.time()
        self.add_standard_logging_guardrail_information_to_request_data(  # pyright: ignore[reportUnknownMemberType]  # base signature takes an untyped dict
            guardrail_json_response=dict(guardrail_json_response),
            request_data=request_data,
            guardrail_status=guardrail_status,
            start_time=started_at,
            end_time=ended_at,
            duration=ended_at - started_at,
            event_type=event_type,
            masked_entity_count=dict(masked_entity_count) or None,
        )

    def _build_request_headers(self, request_type: str | None = None) -> Mapping[str, str]:
        headers: Final = (
            ("TMV1-Application-Name", self.app_name),
            ("Authorization", f"Bearer {self.api_key}"),
            ("Content-Type", "application/json"),
            ("TMV1-Client-Name", TMV1_CLIENT_NAME),
            ("TMV1-Client-Version", litellm_version),
            ("TMV1-Plugin-Version", PLUGIN_VERSION),
            ("prefer", "redact-pii,return=representation"),
            *_optional_header("TMV1-Request-Type", request_type),
        )
        return MappingProxyType(dict(headers))

    async def _scan_payload(
        self,
        payload: Mapping[str, object],
        request_type: str | None = None,
    ) -> TrendAIScanResult:
        try:
            response: Final = await self.async_handler.post(
                self.api_url,
                json=dict(payload),
                headers=dict(self._build_request_headers(request_type)),
                timeout=self.timeout,
            )
            response.raise_for_status()
            parsed: Final = TrendAIResponse.model_validate_json(response.content)
        except httpx.HTTPStatusError as error:
            return _classify_http_status_error(error.response)
        except (httpx.RequestError, Timeout, asyncio.TimeoutError) as error:
            return TrendAIProviderFailure(reason=f"Trend AI Guard request failed: {type(error).__name__}")
        except ValidationError:
            return TrendAIProviderFailure(reason="Trend AI Guard returned an invalid response")

        normalized_action: Final = parsed.action.strip().lower()
        if normalized_action == "block":
            reason: Final = ", ".join(parsed.reasons) or parsed.reason or "Content policy violation"
            return TrendAIBlock(reason=reason)
        if normalized_action != "allow":
            return TrendAIProviderFailure(reason=f"Trend AI Guard returned an unsupported action: {parsed.action!r}")

        redacted_content: Final = _extract_redacted_content(request_type, parsed)
        if parsed.redacted_request is not None and redacted_content is None:
            return TrendAIRedactionFailure(reason="Trend AI Guard returned an invalid redacted payload")

        entity_counts: Final = (
            tuple(
                sorted(
                    (
                        rule_id,
                        sum(1 for candidate in parsed.sensitive_information.rules if candidate.id.strip() == rule_id),
                    )
                    for rule_id in frozenset(
                        rule.id.strip() for rule in parsed.sensitive_information.rules if rule.id.strip()
                    )
                )
            )
            if parsed.sensitive_information is not None and redacted_content is not None
            else ()
        )
        detected_categories: Final = _extract_detected_categories(parsed)
        return TrendAIAllow(
            redacted_content=redacted_content,
            masked_entity_count=entity_counts,
            detected_categories=detected_categories,
        )


def _parse_error_detail(content: bytes) -> TrendAIErrorDetail:
    try:
        return TrendAIErrorResponse.model_validate_json(content).error
    except ValidationError:
        return TrendAIErrorDetail()


def _classify_http_status_error(response: httpx.Response) -> TrendAIScanResult:
    if response.status_code == HTTPStatus.FORBIDDEN:
        detail: Final = _parse_error_detail(response.content)
        if detail.code == SENSITIVE_DATA_ERROR_CODE:
            return TrendAIBlock(reason=detail.message or "Sensitive data detected")
    return TrendAIProviderFailure(
        reason="Trend AI Guard returned an HTTP error",
        status_code=response.status_code,
    )


def _prompt_payload(content: str) -> Mapping[str, object]:
    return MappingProxyType({"prompt": content})


def _chat_completion_payload(content: str, model: str) -> Mapping[str, object]:
    return MappingProxyType(TrendAIChatCompletionPayload.for_content(content, model).model_dump())


def _optional_header(name: str, value: str | None) -> tuple[tuple[str, str], ...]:
    return () if value is None else ((name, value),)


def _allow_record(
    redacted: bool,
    detected_categories: Sequence[tuple[str, float]] = (),
) -> Mapping[str, object]:
    if not detected_categories:
        return MappingProxyType({"action": "allow", "redacted": redacted})
    return MappingProxyType({"action": "allow", "redacted": redacted, "detected_categories": dict(detected_categories)})


def _is_redacting(result: TrendAIScanResult) -> bool:
    return isinstance(result, TrendAIAllow) and result.redacted_content is not None


def _extract_detected_categories(parsed: TrendAIResponse) -> tuple[tuple[str, float], ...]:
    prompt_hits: Final = tuple(
        ("prompt_attack", attack.confidence_score or 0.0)
        for attack in (parsed.prompt_attacks or ())
        if attack.has_policy_violation
    )
    harmful_hits: Final = tuple(
        (
            f"harmful_content:{(content.category or '').strip().lower() or 'unspecified'}",
            content.confidence_score or 0.0,
        )
        for content in (parsed.harmful_content or ())
        if content.has_policy_violation
    )
    sensitive: Final = parsed.sensitive_information
    sensitive_rules: Final = sensitive.rules if sensitive is not None and sensitive.has_policy_violation else ()
    sensitive_ids: Final = tuple(rule.id.strip() for rule in sensitive_rules)
    sensitive_hits: Final = tuple((f"sensitive_data:{rule_id}", 0.0) for rule_id in sensitive_ids if rule_id)
    return _merge_detected_categories((*prompt_hits, *harmful_hits, *sensitive_hits))


def _merge_detected_categories(additions: Sequence[tuple[str, float]]) -> tuple[tuple[str, float], ...]:
    """Per-category maxima across detections or overlapping windows."""
    categories: Final = sorted(frozenset(category for category, _ in additions))
    return tuple(
        (category, max(score for candidate, score in additions if candidate == category)) for category in categories
    )


def _window_verdict(scans: Sequence[TrendAIWindowScan]) -> TrendAIScanResult:
    """Collapse window scans into one verdict: block > redaction failure > provider failure > allow."""
    block: Final = next((scan.result for scan in scans if isinstance(scan.result, TrendAIBlock)), None)
    if block is not None:
        return block
    redaction_failure: Final = next(
        (scan.result for scan in scans if isinstance(scan.result, TrendAIRedactionFailure)), None
    )
    if redaction_failure is not None:
        return redaction_failure
    failure: Final = next((scan.result for scan in scans if isinstance(scan.result, TrendAIProviderFailure)), None)
    if failure is not None:
        return failure
    allowed_counts: Final = (scan.result.masked_entity_count for scan in scans if isinstance(scan.result, TrendAIAllow))
    counts: Final = tuple(chain.from_iterable(allowed_counts))
    allowed_categories: Final = (
        scan.result.detected_categories for scan in scans if isinstance(scan.result, TrendAIAllow)
    )
    categories: Final = tuple(chain.from_iterable(allowed_categories))
    return TrendAIAllow(
        masked_entity_count=tuple(sorted(_merge_entity_counts(_NO_ENTITIES, counts).items())),
        detected_categories=_merge_detected_categories(categories),
    )


def _merge_scans_redactions(content: str, scans: Sequence[TrendAIWindowScan]) -> str | None:
    """Return a single window's redaction directly, or fold overlapping windows positionally."""
    if len(scans) == 1 and isinstance(scans[0].result, TrendAIAllow) and scans[0].result.redacted_content is not None:
        return scans[0].result.redacted_content
    return _merge_window_redactions(content, scans)


def _merge_entity_counts(counts: Mapping[str, int], additions: Sequence[tuple[str, int]]) -> Mapping[str, int]:
    """Per-entity maxima: overlapping scans may report the same entity more than once."""
    entities: Final = frozenset(counts) | frozenset(entity for entity, _ in additions)
    return MappingProxyType(
        {
            entity: max((counts.get(entity, 0), *(count for candidate, count in additions if candidate == entity)))
            for entity in entities
        }
    )


def _merge_window_redactions(content: str, scans: Sequence[TrendAIWindowScan]) -> str | None:
    """Fold every window's redaction into ``content``; None if any window cannot be merged positionally."""
    merged = content  # rebind-ok: folded across the windows
    for scan in scans:
        if not isinstance(scan.result, TrendAIAllow) or scan.result.redacted_content is None:
            continue
        merged = apply_window_redaction(merged, scan.window, scan.result.redacted_content)
        if merged is None:
            return None
    return merged


def _build_apply_guardrails_url(api_base: str) -> str:
    parsed: Final = urlsplit(api_base.strip())
    normalized_path: Final = parsed.path.rstrip("/")
    path_with_product: Final = (
        f"{normalized_path}{_TREND_AI_SECURITY_PATH}"
        if parsed.hostname is not None
        and parsed.hostname.lower().endswith(".trendmicro.com")
        and "/aiSecurity" not in normalized_path
        else normalized_path
    )
    final_path: Final = (
        path_with_product
        if path_with_product.endswith(_APPLY_GUARDRAILS_PATH)
        else f"{path_with_product}{_APPLY_GUARDRAILS_PATH}"
    )
    return urlunsplit(SplitResult(parsed.scheme, parsed.netloc, final_path, parsed.query, parsed.fragment))


def _extract_redacted_content(request_type: str | None, response: TrendAIResponse) -> str | None:
    payload: Final = response.redacted_request
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        return None
    try:
        if request_type == OPENAI_CHAT_COMPLETION_RESPONSE_V1:
            parsed_response: Final = TrendAIRedactedResponse.model_validate(payload)
            if not parsed_response.choices:
                return None
            contents: Final = tuple(
                choice.message.content
                for choice in parsed_response.choices
                if choice.message is not None and choice.message.content is not None
            )
            if len(contents) != len(parsed_response.choices):
                return None
            return " ".join(contents)
        return TrendAIRedactedPrompt.model_validate(payload).prompt
    except ValidationError:
        return None


def _iter_group_windows(
    groups: Sequence[TextGroup],
    *,
    chunk_size_bytes: int,
    overlap_chars: int,
    max_total_windows: int,
) -> Iterator[tuple[TextGroup, tuple[TrendAITextWindow, ...]] | None]:
    remaining = max_total_windows  # rebind-ok: remaining window budget decrements per group
    for group in groups:
        if not group.content.strip():
            yield (group, ())
            continue
        if remaining <= 0:
            yield None
            return
        windows = utf8_windows(
            group.content,
            chunk_size_bytes=chunk_size_bytes,
            overlap_chars=overlap_chars,
            max_windows=remaining + 1,
        )
        if len(windows) > remaining:
            yield None
            return
        remaining -= len(windows)
        yield (group, windows)


def _plan_group_windows(
    groups: Sequence[TextGroup],
    *,
    chunk_size_bytes: int,
    overlap_chars: int,
    max_total_windows: int,
) -> tuple[tuple[TextGroup, tuple[TrendAITextWindow, ...]], ...] | None:
    """Build per-group scan windows lazily without exceeding ``max_total_windows`` in total."""
    entries: Final = tuple(
        _iter_group_windows(
            groups,
            chunk_size_bytes=chunk_size_bytes,
            overlap_chars=overlap_chars,
            max_total_windows=max_total_windows,
        )
    )
    if len(entries) != len(groups):
        return None
    planned: Final = tuple(entry for entry in entries if entry is not None)
    return planned if len(planned) == len(groups) else None


def _resolve_group_redaction(
    group: TextGroup,
    scans: tuple[TrendAIWindowScan, ...],
) -> tuple[str, ...] | None:
    if not any(_is_redacting(scan.result) for scan in scans):
        return group.parts
    redacted: Final = _merge_scans_redactions(group.content, scans)
    if redacted is None:
        return None
    return split_group_redaction(group, redacted)
