from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # the decorator is untyped upstream
)
from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.generic_guardrail_api import (
    HEADER_PRESENT_PLACEHOLDER,
    GenericGuardrailAPI,
)
from litellm.proxy.guardrails.stream_rewrites import is_streamed, stream_drops_rewrites
from litellm.types.guardrails import Mode
from litellm.types.llms.openai import AllMessageValues
from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import GenericGuardrailAPIRequest
from litellm.types.proxy.guardrails.guardrail_hooks.realmlabs import (
    RealmLabsGuardrailConfigModel,
)
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

APP_ID_PARAM: Final = "realm_app_id"
APP_ID_HEADER: Final = "x-realm-appid"


class _RealmGuardVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    enforcement_time_per_policy: tuple[JsonValue, ...] | None = None


_CHECKED_TEXTS: Final = TypeAdapter(tuple[str, ...])


class _CheckedFunction(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    name: str | None = None
    arguments: str | None = None


class _CheckedToolCall(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    function: _CheckedFunction | None = None


_CHECKED_TOOL_CALLS: Final = TypeAdapter(tuple[_CheckedToolCall, ...])


def _rewrote_texts(inputs: GenericGuardrailAPIInputs, checked: GenericGuardrailAPIInputs) -> bool:
    return (checked.get("texts") or []) != (inputs.get("texts") or [])


def _rewrote_tool_calls(inputs: GenericGuardrailAPIInputs, checked: GenericGuardrailAPIInputs) -> bool:
    returned: Final = checked.get("tool_calls")
    if returned is None:
        return False
    sent: Final = inputs.get("tool_calls") or ()
    return _CHECKED_TOOL_CALLS.validate_python(returned) != _CHECKED_TOOL_CALLS.validate_python(sent)


def _known_app_runs_a_policy(payload: Mapping[str, object]) -> bool:
    return payload.get("input_type") == "response" or any(_CHECKED_TEXTS.validate_python(payload.get("texts") or ()))


def _ran_no_policy(response: httpx.Response) -> bool:
    if not response.is_success:
        return False
    try:
        verdict: Final = _RealmGuardVerdict.model_validate_json(response.content)
    except ValidationError:
        return False
    return verdict.enforcement_time_per_policy == ()


def _names_an_app(guardrail_request: GenericGuardrailAPIRequest) -> bool:
    if (guardrail_request.additional_provider_specific_params or {}).get(APP_ID_PARAM):
        return True
    forwarded: Final = (guardrail_request.request_headers or {}).items()
    return any(
        name.lower() == APP_ID_HEADER and value not in ("", HEADER_PRESENT_PLACEHOLDER) for name, value in forwarded
    )


class RealmLabsGuardrail(GenericGuardrailAPI):
    """Realm Labs guardrail via the LiteLLM Generic Guardrail API contract."""

    streaming_hold_tool_calls: Final = True

    def __init__(
        self,
        api_base: str,
        api_key: str | None = None,
        additional_provider_specific_params: Mapping[str, object] | None = None,
        unreachable_fallback: Literal["fail_closed", "fail_open"] = "fail_closed",
        fail_on_error: bool | None = True,
        extra_headers: Sequence[str] | None = None,
        guardrail_name: str | None = None,
        event_hook: str | Sequence[str] | Mode | None = None,
        default_on: bool | None = False,
        timeout: float | None = None,
        streaming_transform_mode: Literal["block_only", "incremental_diff"] | None = None,
        streaming_buffer_until_moderated: bool | None = None,
        streaming_end_of_stream_only: bool | None = None,
        streaming_sampling_rate: int | None = None,
    ) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # parent takes untyped **kwargs
            api_base=api_base,
            api_key=api_key,
            additional_provider_specific_params=additional_provider_specific_params,
            unreachable_fallback=unreachable_fallback,
            fail_on_error=fail_on_error,
            extra_headers=extra_headers,
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            timeout=timeout,
            streaming_transform_mode=(
                "incremental_diff" if streaming_transform_mode is None else streaming_transform_mode
            ),
            streaming_buffer_until_moderated=(
                True if streaming_buffer_until_moderated is None else streaming_buffer_until_moderated
            ),
            streaming_end_of_stream_only=streaming_end_of_stream_only,
            streaming_sampling_rate=streaming_sampling_rate,
        )

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: the parent's parameter type
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        checked: Final = await super().apply_guardrail(
            inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
        )
        if input_type == "request" or not self._stream_drops_rewrite(inputs, checked, request_data):
            return checked
        raise GuardrailRaisedException(
            guardrail_name=self.guardrail_name,
            message=(
                f"Guardrail '{self.guardrail_name}' blocked this streamed reply because RealmGuard redacted it and "
                "this stream cannot carry the redacted text"
            ),
            should_wrap_with_default_message=False,
            blocked_content=True,
        )

    def _stream_drops_rewrite(
        self,
        inputs: GenericGuardrailAPIInputs,
        checked: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
    ) -> bool:
        if _rewrote_texts(inputs, checked) and stream_drops_rewrites(request_data, self.streaming_transform_mode):
            return True
        return is_streamed(request_data) and _rewrote_tool_calls(inputs, checked)

    def get_guardrail_dynamic_request_body_params(
        self,
        request_data: dict[str, object],  # mutable-ok: the parent's parameter type
    ) -> dict[str, object]:  # mutable-ok: the parent's return type
        requested: Final = MappingProxyType[str, object](
            super().get_guardrail_dynamic_request_body_params(request_data)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # the base helper returns an untyped dict
            or {}
        )
        set_in_config: Final = self.additional_provider_specific_params
        overridden: Final = tuple(sorted(key for key in requested if key in set_in_config))
        if overridden:
            verbose_proxy_logger.warning(
                "Guardrail '%s' ignores %s from the request because the guardrail config sets them",
                self.guardrail_name,
                ", ".join(overridden),
            )
        return {key: value for key, value in requested.items() if key not in set_in_config}

    def _request_body(
        self,
        guardrail_request: GenericGuardrailAPIRequest,
        structured_messages: Sequence[AllMessageValues] | None,
    ) -> Mapping[str, object]:
        if self.fail_on_error and not _names_an_app(guardrail_request):
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                message=(
                    f"Guardrail '{self.guardrail_name}' has no {APP_ID_PARAM} for this request. Set {APP_ID_PARAM} "
                    f"under additional_provider_specific_params in the guardrail config, or forward an {APP_ID_HEADER} "
                    f"header by listing it in extra_headers. A {APP_ID_PARAM} sent in the request's extra_body is read "
                    "only with a LiteLLM Enterprise license"
                ),
                should_wrap_with_default_message=False,
            )
        return super()._request_body(guardrail_request, structured_messages)

    async def _post_check(
        self,
        payload: Mapping[str, object],
        headers: Mapping[str, str],
        retries_left: int,
        fresh: bool = False,
    ) -> httpx.Response:
        response: Final = await super()._post_check(payload, headers, retries_left, fresh)
        if not (_known_app_runs_a_policy(payload) and _ran_no_policy(response)):
            return response
        if not self.fail_on_error:
            verbose_proxy_logger.warning(
                "Guardrail '%s' ran no RealmGuard policy for this request and lets it through because fail_on_error "
                "is false",
                self.guardrail_name,
            )
            return response
        raise GuardrailRaisedException(
            guardrail_name=self.guardrail_name,
            message=(
                f"Guardrail '{self.guardrail_name}' ran no RealmGuard policy for this request, so RealmGuard "
                f"does not know the app it was sent or that app has no policies. Check the {APP_ID_PARAM} in the "
                f"guardrail config, or the {APP_ID_HEADER} header or {APP_ID_PARAM} the caller sent"
            ),
            should_wrap_with_default_message=False,
        )

    @staticmethod
    def get_config_model() -> type[RealmLabsGuardrailConfigModel] | None:
        return RealmLabsGuardrailConfigModel
