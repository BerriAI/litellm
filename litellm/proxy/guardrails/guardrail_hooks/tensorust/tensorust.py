from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal

from pydantic import TypeAdapter, ValidationError

from litellm.integrations.custom_guardrail import (
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # the decorator is untyped upstream
)
from litellm.litellm_core_utils.prompt_templates.factory import resolve_structured_messages
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.generic_guardrail_api import (
    GenericGuardrailAPI,
)
from litellm.types.guardrails import Mode
from litellm.types.llms.openai import AllMessageValues
from litellm.types.proxy.guardrails.guardrail_hooks.tensorust import (
    TensorustGuardrailConfigModel,
)
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

GUARDRAIL_NAME: Final = "tensorust"
DEFAULT_TENSORUST_API_BASE: Final = "https://router.tensorust.com"
_MESSAGES: Final = TypeAdapter(list[AllMessageValues])


def with_request_messages(
    inputs: GenericGuardrailAPIInputs, request_data: dict[str, object]
) -> GenericGuardrailAPIInputs:
    """A grounding check compares the answer with the prompt it was given, so a response check carries the request's messages."""
    if inputs.get("structured_messages"):
        return inputs
    resolved: Final = resolve_structured_messages(messages=None, request_kwargs=request_data)
    if not resolved:
        return inputs
    try:
        messages: Final = _MESSAGES.validate_python(resolved)
    except ValidationError:
        return inputs
    with_messages: Final[GenericGuardrailAPIInputs] = {**inputs, "structured_messages": messages}
    return with_messages


class TensorustGuardrail(GenericGuardrailAPI):
    """Tensorust grounding check via the LiteLLM Generic Guardrail API contract."""

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        additional_provider_specific_params: Mapping[str, object] | None = None,
        unreachable_fallback: Literal["fail_closed", "fail_open"] = "fail_closed",
        fail_on_error: bool | None = True,
        extra_headers: Sequence[str] | None = None,
        guardrail_name: str | None = None,
        event_hook: str | Sequence[str] | Mode | None = None,
        default_on: bool | None = False,
        timeout: float | None = None,
        async_handler: AsyncHTTPHandler | None = None,
    ) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # parent takes untyped extra_headers and **kwargs
            api_base=api_base or os.environ.get("TENSORUST_API_BASE") or DEFAULT_TENSORUST_API_BASE,
            api_key=api_key or os.environ.get("TENSORUST_API_KEY"),
            additional_provider_specific_params=additional_provider_specific_params,
            unreachable_fallback=unreachable_fallback,
            fail_on_error=fail_on_error,
            extra_headers=list(extra_headers) if extra_headers is not None else None,
            async_handler=async_handler,
            guardrail_name=guardrail_name or GUARDRAIL_NAME,
            event_hook=event_hook,
            default_on=default_on,
            timeout=timeout,
        )

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return await super().apply_guardrail(
            inputs=with_request_messages(inputs, request_data) if input_type == "response" else inputs,
            request_data=request_data,
            input_type=input_type,
            logging_obj=logging_obj,
        )

    @staticmethod
    def get_config_model() -> type[TensorustGuardrailConfigModel] | None:
        return TensorustGuardrailConfigModel
