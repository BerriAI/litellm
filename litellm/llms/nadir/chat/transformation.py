import math
from dataclasses import replace
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm.constants import NADIR_DEFAULT_API_BASE
from litellm.litellm_core_utils.core_helpers import as_str_mapping, set_response_cost_in_hidden_params
from litellm.llms.base_llm.chat.transformation import ChatCallTarget
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

_SUPPORTED_OPENAI_PARAMS: Final = (
    "extra_headers",
    "frequency_penalty",
    "max_retries",
    "max_tokens",
    "parallel_tool_calls",
    "presence_penalty",
    "response_format",
    "service_tier",
    "stream",
    "temperature",
    "tool_choice",
    "tools",
    "top_p",
    "user",
)
_DECODED_JSON: Final = TypeAdapter(object)


def _reported_cost_usd(raw_response: httpx.Response) -> float | None:
    try:
        body: Final = as_str_mapping(_DECODED_JSON.validate_python(raw_response.json()))
    except (ValueError, KeyError, TypeError):
        return None
    metadata: Final = as_str_mapping(body.get("nadir_metadata")) if body is not None else None
    cost_block: Final = as_str_mapping(metadata.get("cost")) if metadata is not None else None
    if cost_block is None:
        return None
    # An unpriced call still carries a total (0.0, or the sum of the attempts Nadir could price),
    # flagged in its breakdown. Logging that total would record a paid call as free or cheaper than it was.
    breakdown: Final = as_str_mapping(cost_block.get("cost_breakdown"))
    if breakdown is not None and breakdown.get("pricing_failed"):
        return None
    cost: Final = cost_block.get("total_cost_usd")
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    if not math.isfinite(cost) or cost < 0:
        return None
    return float(cost)


class NadirConfig(OpenAIGPTConfig):
    def get_supported_openai_params(self, model: str) -> list:  # mutable-ok: return type fixed by the base interface
        return list(_SUPPORTED_OPENAI_PARAMS)

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: "LiteLLMLoggingObj",
        request_data: dict[str, object],  # mutable-ok: signature fixed by the base interface
        messages: list[AllMessageValues],  # mutable-ok: signature fixed by the base interface
        optional_params: dict[str, object],  # mutable-ok: signature fixed by the base interface
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by the base interface
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        transformed: Final = super().transform_response(
            model=model,
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )
        set_response_cost_in_hidden_params(transformed, _reported_cost_usd(raw_response))
        return transformed

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_base=target.api_base or litellm.api_base or get_secret_str("NADIR_API_BASE") or NADIR_DEFAULT_API_BASE,
            headers=target.headers or litellm.headers,
        )
