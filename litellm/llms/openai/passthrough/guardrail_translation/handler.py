from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Literal, NoReturn, Optional

from fastapi import HTTPException

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.proxy.mcp_server.utils import (
    MAX_STRUCTURED_CONTENT_SCAN_DEPTH,
    json_string_leaves,
    with_json_string_leaves,
)
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_REQUEST_ROUTING_FIELDS: Final = frozenset({"model", "id"})
_OPAQUE_RESPONSE_FIELDS: Final = frozenset({"encrypted_output"})


def _too_deep_to_scan() -> NoReturn:
    raise HTTPException(
        status_code=400,
        detail=(
            f"alpha/search body nests deeper than {MAX_STRUCTURED_CONTENT_SCAN_DEPTH} levels "
            "and cannot be scanned by the configured guardrail"
        ),
    )


async def _guarded_body(
    body: Mapping[str, object],
    unscanned_fields: frozenset[str],
    guardrail_to_apply: "CustomGuardrail",
    request_data: dict[str, object],  # mutable-ok: the request dict guardrails receive
    input_type: Literal["request", "response"],
    litellm_logging_obj: Optional["LiteLLMLoggingObj"],
) -> object:
    leaves: Final = json_string_leaves({key: item for key, item in body.items() if key not in unscanned_fields})
    if leaves is None:
        _too_deep_to_scan()
    model: Final = request_data.get("model")
    guarded: Final = await guardrail_to_apply.apply_guardrail(
        inputs=GenericGuardrailAPIInputs(
            texts=[text for _, text in leaves], model=model if isinstance(model, str) else None
        ),
        request_data=request_data,
        input_type=input_type,
        logging_obj=litellm_logging_obj,
    )
    masked: Final = guarded.get("texts", [text for _, text in leaves])
    return with_json_string_leaves(body, dict(zip((path for path, _ in leaves), masked, strict=True)))


class OpenAIPassthroughGuardrailHandler(BaseTranslation):
    async def process_input_messages(
        self,
        data: dict[str, object],  # mutable-ok: the request dict guardrails receive
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> Mapping[str, object]:
        body: Final = as_str_mapping(data.get("json")) or {}
        guarded: Final = await _guarded_body(
            body, _REQUEST_ROUTING_FIELDS, guardrail_to_apply, data, "request", litellm_logging_obj
        )
        return {**data, "json": guarded}

    async def process_output_response(
        self,
        response: object,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: Optional["LiteLLMLoggingObj"] = None,
        user_api_key_dict: Optional["UserAPIKeyAuth"] = None,
        request_data: dict[str, object] | None = None,  # mutable-ok: the request dict guardrails receive
    ) -> object:
        body: Final = as_str_mapping(response)
        if body is None:
            return response
        return await _guarded_body(
            body,
            _OPAQUE_RESPONSE_FIELDS,
            guardrail_to_apply,
            request_data if request_data is not None else {},
            "response",
            litellm_logging_obj,
        )
