# +-------------------------------------------------------------+
#
#      Noma Security V2 Guardrail Integration for LiteLLM
#
# +-------------------------------------------------------------+

import asyncio
import enum
import json
import os
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Optional, cast
from urllib.parse import urlparse

from pydantic import TypeAdapter
from typing_extensions import TypedDict, Unpack

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import SupportsGet, as_str_mapping, require_get
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy.guardrails.guardrail_hooks.noma.noma import NomaBlockedMessage
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.guardrail_hooks.noma import NomaV2StreamingParams
from litellm.types.utils import GenericGuardrailAPIInputs, GuardrailStatus

if TYPE_CHECKING:
    from pydantic import BaseModel

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel


_DEFAULT_API_BASE: Final = "https://api.noma.security/"
_AIDR_SCAN_ENDPOINT: Final = "/litellm/guardrail"
_INTERVENED_INPUT_FIELDS: Final = ("texts", "images", "tools", "tool_calls")
_DEFAULT_API_BASE_HOSTNAME: Final = urlparse(_DEFAULT_API_BASE).hostname
_DECODED_JSON: Final = TypeAdapter(object)

_KEYS_DUPLICATING_SCAN_INPUTS: Final = ("messages", "input")
_LOGGING_KEYS_DUPLICATING_SCAN_INPUTS: Final = _KEYS_DUPLICATING_SCAN_INPUTS + (
    "additional_args",
    "standard_logging_object",
    "original_response",
)


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    pass


class _Action(str, enum.Enum):
    BLOCKED = "BLOCKED"
    NONE = "NONE"
    GUARDRAIL_INTERVENED = "GUARDRAIL_INTERVENED"


class NomaV2Guardrail(CustomGuardrail):
    reads_stream_marks: ClassVar[bool] = True
    """Noma keeps one record per streamed reply when every scan carries ``stream`` and only the last one carries the
    finished ``response``, as chat completions sends them, so provider streams relayed on the passthrough route mark
    this guardrail's scans that way."""

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        application_id: str | None = None,
        monitor_mode: bool | None = None,
        block_failures: bool | None = None,
        gateway_name: str | None = None,
        streaming_buffer_until_moderated: bool | None = None,
        streaming_end_of_stream_only: bool | None = None,
        streaming_sampling_rate: int | None = None,
        streaming_buffer_release_on_scan: bool | None = None,
        **kwargs: Unpack[_CustomGuardrailOptions],
    ) -> None:
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)

        self.api_key = api_key or os.environ.get("NOMA_API_KEY")
        self.api_base = (api_base or os.environ.get("NOMA_API_BASE") or _DEFAULT_API_BASE).rstrip("/")
        self.application_id = application_id or os.environ.get("NOMA_APPLICATION_ID")
        self.gateway_name = self._get_non_empty_str(gateway_name) or self._get_non_empty_str(
            os.environ.get("NOMA_GATEWAY_NAME")
        )
        if monitor_mode is None:
            self.monitor_mode = os.environ.get("NOMA_MONITOR_MODE", "false").lower() == "true"
        else:
            self.monitor_mode = monitor_mode

        if block_failures is None:
            self.block_failures = os.environ.get("NOMA_BLOCK_FAILURES", "true").lower() == "true"
        else:
            self.block_failures = block_failures

        if self._requires_api_key(api_base=self.api_base) and not self.api_key:
            raise ValueError("Noma v2 guardrail requires api_key when using Noma SaaS endpoint")

        streaming: Final = NomaV2StreamingParams.model_validate(
            {
                "streaming_buffer_until_moderated": streaming_buffer_until_moderated,
                "streaming_end_of_stream_only": streaming_end_of_stream_only,
                "streaming_sampling_rate": streaming_sampling_rate,
                "streaming_buffer_release_on_scan": streaming_buffer_release_on_scan,
            },
            context={"guardrail_name": kwargs.get("guardrail_name")},
        )
        if streaming.streaming_buffer_until_moderated is not None:
            self.streaming_buffer_until_moderated: bool = streaming.streaming_buffer_until_moderated
        if streaming.streaming_end_of_stream_only is not None:
            self.streaming_end_of_stream_only: bool = streaming.streaming_end_of_stream_only
        if streaming.streaming_sampling_rate is not None:
            self.streaming_sampling_rate: int = streaming.streaming_sampling_rate
        if streaming.streaming_buffer_release_on_scan is not None:
            self.streaming_buffer_release_on_scan: bool = streaming.streaming_buffer_release_on_scan

        options: Final[_CustomGuardrailOptions] = {
            "supported_event_hooks": list(self.get_supported_event_hooks()),
            **kwargs,
        }
        super().__init__(**options)

    @staticmethod
    def get_config_model() -> type["GuardrailConfigModel[BaseModel]"] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.noma import (
            NomaV2GuardrailConfigModel,
        )

        return NomaV2GuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.pre_mcp_call,
            GuardrailEventHooks.during_mcp_call,
        ]

    def _get_authorization_header(self) -> str:
        if not self.api_key:
            return ""
        return f"Bearer {self.api_key}"

    @staticmethod
    def _requires_api_key(api_base: str) -> bool:
        parsed: Final = urlparse(api_base)
        return parsed.hostname == _DEFAULT_API_BASE_HOSTNAME

    @staticmethod
    def _get_non_empty_str(value: object) -> str | None:
        if not isinstance(value, str):
            return None
        stripped: Final = value.strip()
        return stripped or None

    def _resolve_action_from_response(
        self,
        response_json: SupportsGet,
    ) -> _Action:
        action: Final = response_json.get("action")
        if isinstance(action, str):
            try:
                return _Action(action)
            except ValueError:
                pass

        raise ValueError("Noma v2 response missing valid action")

    def _build_scan_payload(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"],
        application_id: str | None,
    ) -> dict[str, object]:
        payload_request_data: Final = self._sanitize_payload_for_transport(
            {key: value for key, value in request_data.items() if key not in _KEYS_DUPLICATING_SCAN_INPUTS}
        )
        if logging_obj is not None:
            model_call_details: Final = getattr(logging_obj, "model_call_details", None)
            payload_request_data["litellm_logging_obj"] = (
                self._sanitize_payload_for_transport(
                    {
                        key: value
                        for key, value in self._snapshot_items(model_call_details)
                        if key not in _LOGGING_KEYS_DUPLICATING_SCAN_INPUTS
                    }
                )
                if isinstance(model_call_details, dict)
                else model_call_details
            )

        payload: Final[dict[str, object]] = {
            "inputs": inputs,
            "request_data": payload_request_data,
            "input_type": input_type,
            "monitor_mode": self.monitor_mode,
        }
        if application_id:
            payload["application_id"] = application_id
        if self.gateway_name:
            payload["gateway_name"] = self.gateway_name
        return payload

    @staticmethod
    def _snapshot_items(details: dict[str, object]) -> tuple[tuple[str, object], ...]:
        try:
            return tuple(details.items())
        except RuntimeError:
            return tuple(details.items())

    @staticmethod
    def _sanitize_payload_for_transport(payload: Mapping[str, object]) -> dict[str, object]:
        def _default(obj: object) -> object:
            model_dump: Final[Callable[[], Mapping[str, object]] | None] = getattr(obj, "model_dump", None)
            if model_dump is not None:
                try:
                    return model_dump()
                except Exception:
                    pass
            return str(obj)

        try:
            json_str = json.dumps(payload, default=_default)
        except RuntimeError:
            try:
                json_str = json.dumps(payload, default=_default)
            except (ValueError, TypeError, RuntimeError):
                json_str = "{}"
        except (ValueError, TypeError):
            try:
                json_str = safe_dumps(payload)
            except RuntimeError:
                json_str = "{}"

        safe_payload: Final = _DECODED_JSON.validate_python(safe_json_loads(json_str, default={}))
        if safe_payload == {} and payload:
            verbose_proxy_logger.warning(
                "Noma v2 guardrail: payload serialization failed, falling back to empty payload"
            )

        if isinstance(safe_payload, dict):
            return safe_payload

        verbose_proxy_logger.warning(
            "Noma v2 guardrail: payload sanitization produced non-dict output (type=%s), falling back to empty payload",
            type(safe_payload).__name__,
        )
        return {}

    async def _call_noma_scan(
        self,
        payload: Mapping[str, object],
    ) -> object:
        headers: Final[dict[str, str]] = {"Content-Type": "application/json"}
        authorization_header: Final = self._get_authorization_header()
        if authorization_header:
            headers["Authorization"] = authorization_header

        endpoint: Final = f"{self.api_base}{_AIDR_SCAN_ENDPOINT}"
        sanitized_payload: Final = self._sanitize_payload_for_transport(payload)
        response: Final = await self.async_handler.post(
            url=endpoint,
            headers=headers,
            json=sanitized_payload,
            timeout=self.timeout,
        )
        verbose_proxy_logger.debug(
            "Noma v2 AIDR response: status_code=%s body=%s",
            response.status_code,
            response.text,
        )
        response.raise_for_status()
        response_json: Final = _DECODED_JSON.validate_python(response.json())
        verbose_proxy_logger.debug(
            "Noma v2 AIDR response parsed: %s",
            json.dumps(response_json, default=str),
        )
        return response_json

    def _add_guardrail_observability(
        self,
        request_data: dict[str, object],
        start_time: datetime,
        guardrail_status: GuardrailStatus,
        guardrail_json_response: object,
    ) -> None:
        end_time: Final = datetime.now()
        duration: Final = (end_time - start_time).total_seconds()
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_provider="noma_v2",
            guardrail_json_response=guardrail_json_response,
            request_data=request_data,
            guardrail_status=guardrail_status,
            start_time=start_time.timestamp(),
            end_time=end_time.timestamp(),
            duration=duration,
        )

    def _apply_action(
        self,
        inputs: GenericGuardrailAPIInputs,
        response_json: object,
        action: _Action,
    ) -> GenericGuardrailAPIInputs:
        if action == _Action.BLOCKED:
            raise NomaBlockedMessage(response_json)

        if action == _Action.GUARDRAIL_INTERVENED:
            verdict: Final = require_get(response_json)
            updated_inputs: Final = cast(GenericGuardrailAPIInputs, dict(inputs))
            for field in _INTERVENED_INPUT_FIELDS:
                value = verdict.get(field)
                if isinstance(value, list):
                    updated_inputs[field] = value
            return updated_inputs

        return inputs

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        start_time: Final = datetime.now()
        guardrail_status: GuardrailStatus = "success"
        guardrail_json_response: object = {}
        dynamic_params = self.get_guardrail_dynamic_request_body_params(request_data)
        if not isinstance(dynamic_params, dict):
            dynamic_params = {}
        response_json: object = None

        # Per-request dynamic params can override configured application context.
        application_id = self._get_non_empty_str(dynamic_params.get("application_id"))

        if application_id is None:
            application_id = self._get_non_empty_str(self.application_id)

        # Fall back to API key alias for per-key traceability in Noma dashboard
        # (ports v1 fallback from PR #16832).
        if application_id is None:
            application_id = self._get_non_empty_str(
                request_data.get("litellm_metadata", {}).get("user_api_key_alias")
            ) or self._get_non_empty_str(request_data.get("metadata", {}).get("user_api_key_alias"))

        try:
            payload: Final = self._build_scan_payload(
                inputs=inputs,
                request_data=request_data,
                input_type=input_type,
                logging_obj=logging_obj,
                application_id=application_id,
            )

            response_json = await self._call_noma_scan(payload=payload)
            if self.monitor_mode:
                action = _Action.NONE
            else:
                action = self._resolve_action_from_response(response_json=require_get(response_json))
            guardrail_json_response = response_json
            verbose_proxy_logger.debug(
                "Noma v2 guardrail decision: input_type=%s action=%s",
                input_type,
                action.value,
            )
            processed_inputs: Final = self._apply_action(
                inputs=inputs,
                response_json=response_json,
                action=action,
            )

            guardrail_status = "success" if action == _Action.NONE else "guardrail_intervened"
            return processed_inputs

        except NomaBlockedMessage as e:
            guardrail_status = "guardrail_intervened"
            blocked_detail: Final[dict[str, object]] = {"error": "blocked"}
            blocked_response: Final = as_str_mapping(response_json)
            guardrail_json_response = (
                blocked_response if blocked_response is not None else getattr(e, "detail", blocked_detail)
            )
            raise
        except asyncio.CancelledError:
            # The caller left before Noma answered, so there is no verdict to record.
            guardrail_status = "not_run"  # rebind-ok: the status the finally block records
            raise
        except Exception as e:
            guardrail_status = "guardrail_failed_to_respond"
            guardrail_json_response = str(e)
            verbose_proxy_logger.error("Noma v2 guardrail failed: %s", str(e))
            if self.block_failures:
                raise
            return inputs
        finally:
            self._add_guardrail_observability(
                request_data=request_data,
                start_time=start_time,
                guardrail_status=guardrail_status,
                guardrail_json_response=guardrail_json_response,
            )
