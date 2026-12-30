"""
OpenAI-like Responses API transformation.

Base class for JSON-declared providers that support the /v1/responses endpoint.
Inherits everything from OpenAIResponsesAPIConfig; subclasses only override
provider-specific resolution (slug, API key env var, base URL).
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.responses.codex_compat import convert_agent_messages_or_refuse
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import ResponsesAPIStreamEvents, ResponsesAPIStreamingResponse
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import ResponseInputParam

_OUTPUT_ITEM_ADDED: Final = ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED.value
_RESPONSE_SNAPSHOT_EVENTS: Final = frozenset(
    (ResponsesAPIStreamEvents.RESPONSE_CREATED.value, ResponsesAPIStreamEvents.RESPONSE_IN_PROGRESS.value)
)
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])


def _required_item_field(item_type: object) -> tuple[str, object] | None:
    match item_type:
        case "message":
            return ("content", [])
        case "function_call":
            return ("arguments", "")
        case _:
            return None


def _with_required_item_field(parsed_chunk: Mapping[str, object]) -> Mapping[str, object]:
    raw_item: Final = parsed_chunk.get("item")
    if parsed_chunk.get("type") != _OUTPUT_ITEM_ADDED or not isinstance(raw_item, dict):
        return parsed_chunk
    item: Final = _JSON_OBJECT.validate_python(raw_item)
    required: Final = _required_item_field(item.get("type"))
    if required is None or required[0] in item:
        return parsed_chunk
    return {**parsed_chunk, "item": {**item, required[0]: required[1]}}


def _with_response_output(parsed_chunk: Mapping[str, object]) -> Mapping[str, object]:
    raw_response: Final = parsed_chunk.get("response")
    if parsed_chunk.get("type") not in _RESPONSE_SNAPSHOT_EVENTS or not isinstance(raw_response, dict):
        return parsed_chunk
    response: Final = _JSON_OBJECT.validate_python(raw_response)
    if response.get("output") is not None:
        return parsed_chunk
    return {**parsed_chunk, "response": {**response, "output": []}}


class OpenAILikeResponsesConfig(OpenAIResponsesAPIConfig):
    """
    Responses API config for OpenAI-compatible providers declared via JSON.

    Concrete per-provider classes are generated dynamically in dynamic_config.py.
    This base provides the three overridable hooks that the dynamic generator
    fills in: custom_llm_provider, validate_environment, get_complete_url.
    """

    @property
    def custom_llm_provider(self) -> str | LlmProviders:
        return "openai_like"

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        litellm_params: GenericLiteLLMParams | None,
    ) -> dict[str, object]:
        litellm_params = litellm_params or GenericLiteLLMParams()
        api_key: Final = litellm_params.api_key or get_secret_str("OPENAI_LIKE_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        api_base = api_base or get_secret_str("OPENAI_LIKE_API_BASE")
        if not api_base:
            raise ValueError("api_base is required for openai_like provider")
        return join_api_base(api_base, "responses")

    def transform_responses_api_request(
        self,
        model: str,
        input: "str | ResponseInputParam",
        response_api_optional_request_params: dict[str, object],  # mutable-ok: signature fixed by override contract
        litellm_params: GenericLiteLLMParams,
        headers: dict,  # mutable-ok: same
    ) -> dict[str, object]:  # mutable-ok: same
        return super().transform_responses_api_request(
            model=model,
            input=(
                convert_agent_messages_or_refuse(input, model=model, provider=str(self.custom_llm_provider))
                if litellm_params.convert_agent_messages
                else input
            ),
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def transform_streaming_response(
        self,
        model: str,
        parsed_chunk: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
    ) -> ResponsesAPIStreamingResponse:
        return super().transform_streaming_response(  # pyright: ignore[reportUnknownMemberType]  # base takes an untyped dict
            model=model,
            parsed_chunk=dict(_with_response_output(_with_required_item_field(parsed_chunk))),
            logging_obj=logging_obj,
        )
