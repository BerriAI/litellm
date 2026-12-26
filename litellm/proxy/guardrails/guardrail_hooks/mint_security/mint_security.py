from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # decorator is untyped
)
from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.generic_guardrail_api import (
    GenericGuardrailAPI,
)
from litellm.types.guardrails import Mode
from litellm.types.proxy.guardrails.guardrail_hooks.mint_security import MintSecurityGuardrailConfigModel
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

GUARDRAIL_NAME: Final = "mint-security"
MINT_REGION_HOSTS: Final = MappingProxyType(
    {
        "us": "https://hooks.mint.security",
        "eu": "https://hooks.eu.mint.security",
    }
)
MINT_GATEWAY_NAME_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}")
MINT_DEFAULT_TIMEOUT_SECONDS: Final = 10.0
MINT_EDITED_ANSWER_MESSAGE: Final = (
    "Mint returned an edited copy of this call. This guardrail only allows or blocks, so the call was blocked."
)
MINT_ACTIONS: Final = frozenset({"NONE", "BLOCKED", "GUARDRAIL_INTERVENED"})
MINT_EDITABLE_FIELDS: Final = ("texts", "images", "tools", "tool_calls", "structured_messages")
_MINT_ANSWER: Final = TypeAdapter[Mapping[str, object]](
    Mapping[str, object], config=ConfigDict(hide_input_in_errors=True)
)
MINT_SESSION_HEADERS: Final = (
    "x-claude-code-session-id",
    "x-claude-code-agent-id",
    "x-parent-session-id",
    "x-opencode-session-id",
    "x-session-affinity",
    "session-id",
    "session_id",
    "thread-id",
    "conversation_id",
    "x-codex-parent-thread-id",
    "x-openai-subagent",
    "x-codex-window-id",
    "originator",
    "x-app",
    "anthropic-client-platform",
    "anthropic-client-version",
)


def mint_api_base(region: Literal["us", "eu"], gateway_name: str) -> str:
    if region not in MINT_REGION_HOSTS:
        raise ValueError("mint_region must be us or eu")
    if not MINT_GATEWAY_NAME_PATTERN.fullmatch(gateway_name):
        raise ValueError(
            "mint_gateway_name must be 1-63 letters, digits, underscores or hyphens, starting with a letter or digit"
        )
    return f"{MINT_REGION_HOSTS[region]}/endpoint-runtime-guard/v1/gateway/litellm/{gateway_name}"


def resolve_mint_api_base(
    api_base: str | None, mint_region: Literal["us", "eu"] | None, mint_gateway_name: str | None
) -> str:
    full_url: Final = api_base or os.environ.get("MINT_GUARDRAIL_API_BASE")
    if full_url:
        return full_url
    if mint_gateway_name:
        return mint_api_base(mint_region or "us", mint_gateway_name)
    raise ValueError("mint_gateway_name is required for the Mint guardrail unless api_base is set")


def _edits_the_call(answer: Mapping[str, object], sent: Mapping[str, object]) -> bool:
    return answer["action"] == "GUARDRAIL_INTERVENED" or any(
        answer.get(field) and answer[field] != sent.get(field) for field in MINT_EDITABLE_FIELDS
    )


def _as_function_call(call: object) -> object:
    custom: Final = stream_item_field(call, "custom")
    if custom is None:
        return call
    return {
        "id": stream_item_field(call, "id"),
        "type": "function",
        "function": {
            "name": stream_item_field(custom, "name"),
            "arguments": stream_item_field(custom, "input") or "",
        },
    }


def _legacy_function_calls(messages: Sequence[object]) -> Iterator[object]:
    for message in messages:
        if function_call := stream_item_field(message, "function_call"):
            yield {"type": "function", "function": function_call}


def _inputs_for_mint(inputs: GenericGuardrailAPIInputs) -> GenericGuardrailAPIInputs:
    checked: Final = GenericGuardrailAPIInputs(texts=inputs.get("texts", []))
    calls: Final = [
        *map(_as_function_call, inputs.get("tool_calls") or ()),
        *_legacy_function_calls(inputs.get("structured_messages") or ()),
    ]
    if calls:
        checked["tool_calls"] = calls  # pyright: ignore[reportGeneralTypeIssues]  # the parent validates every call
    if tools := inputs.get("tools"):
        checked["tools"] = tools
    if model := inputs.get("model"):
        checked["model"] = model
    return checked


def _allowed_unchanged(inputs: GenericGuardrailAPIInputs) -> GenericGuardrailAPIInputs:
    allowed: Final = GenericGuardrailAPIInputs(texts=inputs.get("texts", []))
    if images := inputs.get("images"):
        allowed["images"] = images
    if tools := inputs.get("tools"):
        allowed["tools"] = tools
    return allowed


class MintSecurityGuardrail(GenericGuardrailAPI):
    """Mint Security guardrail, on the LiteLLM Generic Guardrail API contract."""

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        mint_region: Literal["us", "eu"] | None = None,
        mint_gateway_name: str | None = None,
        unreachable_fallback: Literal["fail_closed", "fail_open"] = "fail_closed",
        fail_on_error: bool | None = True,
        extra_headers: Sequence[str] | None = None,
        headers: Mapping[str, str] | None = None,
        additional_provider_specific_params: Mapping[str, object] | None = None,
        streaming_end_of_stream_only: bool | None = None,
        streaming_sampling_rate: int | None = None,
        streaming_buffer_until_moderated: bool | None = None,
        num_retries: int | None = None,
        guardrail_name: str | None = None,
        event_hook: str | Sequence[str] | Mode | None = None,
        default_on: bool | None = False,
        timeout: float | None = None,
        async_handler: AsyncHTTPHandler | None = None,
    ) -> None:
        resolved_api_key: Final = api_key or os.environ.get("MINT_GATEWAY_KEY")
        if not resolved_api_key:
            raise ValueError("The Mint guardrail needs api_key or the MINT_GATEWAY_KEY environment variable")
        checks_reply_once: Final = (
            streaming_sampling_rate is None if streaming_end_of_stream_only is None else streaming_end_of_stream_only
        )

        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # parent takes untyped extra_headers and **kwargs
            api_base=resolve_mint_api_base(api_base, mint_region, mint_gateway_name),
            api_key=resolved_api_key,
            headers=dict(headers) if headers else None,
            additional_provider_specific_params=additional_provider_specific_params,
            unreachable_fallback=unreachable_fallback,
            fail_on_error=fail_on_error,
            extra_headers=list(dict.fromkeys(h.lower() for h in (*MINT_SESSION_HEADERS, *(extra_headers or ())))),
            streaming_end_of_stream_only=checks_reply_once,
            streaming_sampling_rate=streaming_sampling_rate,
            streaming_buffer_until_moderated=(
                checks_reply_once if streaming_buffer_until_moderated is None else streaming_buffer_until_moderated
            ),
            num_retries=num_retries,
            async_handler=async_handler,
            guardrail_name=guardrail_name or GUARDRAIL_NAME,
            event_hook=event_hook,
            default_on=default_on,
            timeout=MINT_DEFAULT_TIMEOUT_SECONDS if timeout is None else timeout,
        )
        self.streaming_hold_tool_calls: Final = True

    async def _post_check(
        self,
        payload: Mapping[str, object],
        headers: Mapping[str, str],
        retries_left: int,
        fresh: bool = False,
    ) -> httpx.Response:
        response: Final = await super()._post_check(payload, headers, retries_left, fresh)
        if not response.is_success:
            return response
        answer: Final = _MINT_ANSWER.validate_python(response.json())
        if answer.get("action") not in MINT_ACTIONS:
            raise ValueError("Mint's answer has no known action")
        if answer["action"] != "BLOCKED" and _edits_the_call(answer, payload):
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                message=MINT_EDITED_ANSWER_MESSAGE,
                should_wrap_with_default_message=False,
                blocked_content=True,
            )
        return response

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: must match GenericGuardrailAPI.apply_guardrail's own param type
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        try:
            await super().apply_guardrail(  # pyright: ignore[reportUnknownMemberType]  # parent annotates request_data as a bare dict
                inputs=_inputs_for_mint(inputs),
                request_data=request_data,
                input_type=input_type,
                logging_obj=logging_obj,
            )
        except GuardrailRaisedException as e:
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                message=e.message,
                should_wrap_with_default_message=False,
                status_code=e.status_code,
                blocked_content=e.blocked_content,
            ) from e
        return _allowed_unchanged(inputs)

    @staticmethod
    def get_config_model() -> type[MintSecurityGuardrailConfigModel] | None:
        return MintSecurityGuardrailConfigModel
