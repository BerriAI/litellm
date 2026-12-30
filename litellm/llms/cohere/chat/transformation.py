import json
import reprlib
import time
from collections.abc import AsyncIterator, Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

import httpx
from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm.litellm_core_utils.prompt_templates.factory import cohere_messages_pt_v2
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException, ChatCallTarget
from litellm.llms.openai_like.dynamic_config import MapsAllowedOpenAIParams
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse, Usage

from ..common_utils import ModelResponseIterator as CohereModelResponseIterator
from ..common_utils import validate_environment as cohere_validate_environment

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


@with_config(ConfigDict(extra="allow", strict=True))
class _CohereToolCall(TypedDict):
    name: NotRequired[ReadOnly[object]]
    generation_id: NotRequired[ReadOnly[object]]
    parameters: NotRequired[ReadOnly[object]]


@with_config(ConfigDict(extra="allow", strict=True))
class _CohereBilledUnits(TypedDict):
    input_tokens: NotRequired[ReadOnly[int | float]]
    output_tokens: NotRequired[ReadOnly[int | float]]


@with_config(ConfigDict(extra="allow", strict=True))
class _CohereMeta(TypedDict):
    billed_units: NotRequired[ReadOnly[_CohereBilledUnits]]


@with_config(ConfigDict(extra="allow", strict=True))
class _CohereChatResponse(TypedDict):
    text: ReadOnly[str | None]
    citations: NotRequired[ReadOnly[object]]
    tool_calls: NotRequired[ReadOnly[Sequence[_CohereToolCall] | None]]
    meta: NotRequired[ReadOnly[_CohereMeta]]


_COHERE_CHAT_RESPONSE: Final = TypeAdapter(_CohereChatResponse)


class CohereError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: httpx.Headers | None = None,
    ):
        self.status_code = status_code
        self.message = message
        self.request = httpx.Request(method="POST", url="https://api.cohere.ai/v1/chat")
        self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(
            status_code=status_code,
            message=message,
            headers=headers,
        )


class CohereChatConfig(BaseConfig, MapsAllowedOpenAIParams):
    """
    Configuration class for Cohere's API interface.

    Args:
        preamble (str, optional): When specified, the default Cohere preamble will be replaced with the provided one.
        chat_history (List[Dict[str, str]], optional): A list of previous messages between the user and the model.
        generation_id (str, optional): Unique identifier for the generated reply.
        response_id (str, optional): Unique identifier for the response.
        conversation_id (str, optional): An alternative to chat_history, creates or resumes a persisted conversation.
        prompt_truncation (str, optional): Dictates how the prompt will be constructed. Options: 'AUTO', 'AUTO_PRESERVE_ORDER', 'OFF'.
        connectors (List[Dict[str, str]], optional): List of connectors (e.g., web-search) to enrich the model's reply.
        search_queries_only (bool, optional): When true, the response will only contain a list of generated search queries.
        documents (List[Dict[str, str]], optional): A list of relevant documents that the model can cite.
        temperature (float, optional): A non-negative float that tunes the degree of randomness in generation.
        max_tokens [DEPRECATED - use max_completion_tokens] (int, optional): The maximum number of tokens the model will generate as part of the response.
        max_completion_tokens (int, optional): The maximum number of tokens the model will generate as part of the response.
        k (int, optional): Ensures only the top k most likely tokens are considered for generation at each step.
        p (float, optional): Ensures that only the most likely tokens, with total probability mass of p, are considered for generation.
        frequency_penalty (float, optional): Used to reduce repetitiveness of generated tokens.
        presence_penalty (float, optional): Used to reduce repetitiveness of generated tokens.
        tools (List[Dict[str, str]], optional): A list of available tools (functions) that the model may suggest invoking.
        tool_results (List[Dict[str, Any]], optional): A list of results from invoking tools.
        seed (int, optional): A seed to assist reproducibility of the model's response.
    """

    preamble: str | None = None
    chat_history: list[object] | None = None
    generation_id: str | None = None
    response_id: str | None = None
    conversation_id: str | None = None
    prompt_truncation: str | None = None
    connectors: list[object] | None = None
    search_queries_only: bool | None = None
    documents: list[object] | None = None
    temperature: int | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    k: int | None = None
    p: int | None = None
    frequency_penalty: int | None = None
    presence_penalty: int | None = None
    tools: list[object] | None = None
    tool_results: list[object] | None = None
    seed: int | None = None

    def __init__(
        self,
        preamble: str | None = None,
        chat_history: Sequence[object] | None = None,
        generation_id: str | None = None,
        response_id: str | None = None,
        conversation_id: str | None = None,
        prompt_truncation: str | None = None,
        connectors: Sequence[object] | None = None,
        search_queries_only: bool | None = None,
        documents: Sequence[object] | None = None,
        temperature: int | None = None,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        k: int | None = None,
        p: int | None = None,
        frequency_penalty: int | None = None,
        presence_penalty: int | None = None,
        tools: Sequence[object] | None = None,
        tool_results: Sequence[object] | None = None,
        seed: int | None = None,
    ) -> None:
        locals_: Final[dict[str, object]] = locals().copy()
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        return cohere_validate_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            api_key=api_key,
        )

    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "stream",
            "temperature",
            "max_tokens",
            "max_completion_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "n",
            "tools",
            "tool_choice",
            "seed",
            "extra_headers",
        ]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        return self.map_openai_params_allowing(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
            allowed_openai_params=(),
        )

    def map_openai_params_allowing(
        self,
        non_default_params: dict[str, object],  # mutable-ok: same caller dicts map_openai_params takes
        optional_params: dict[str, object],  # mutable-ok: filled in place like map_openai_params
        model: str,
        drop_params: bool,
        allowed_openai_params: Collection[str],
    ) -> dict[str, object]:  # mutable-ok: get_optional_params keeps building on the mapped params
        tool_choice: Final = non_default_params.get("tool_choice")
        has_tools: Final = bool(non_default_params.get("tools") or non_default_params.get("functions"))
        is_dropped_or_forwarded: Final = (
            drop_params or litellm.drop_params is True or "tool_choice" in allowed_openai_params
        )
        if tool_choice not in (None, "auto") and has_tools and not is_dropped_or_forwarded:
            raise litellm.utils.UnsupportedParamsError(
                status_code=400,
                message=(
                    f"Cohere's v1 chat API has no tool_choice, so {model} cannot take "
                    f"tool_choice={reprlib.repr(tool_choice)}. Set `litellm.drop_params=True` or pass "
                    "`drop_params=True` to drop it."
                ),
            )
        return self.map_params_cohere_v1_can_send(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
        )

    def map_params_cohere_v1_can_send(
        self,
        non_default_params: dict[str, object],  # mutable-ok: same caller dicts map_openai_params takes
        optional_params: dict[str, object],  # mutable-ok: filled in place like map_openai_params
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: get_optional_params keeps building on the mapped params
        for param, value in non_default_params.items():
            if param == "stream":
                optional_params["stream"] = value
            if param == "temperature":
                optional_params["temperature"] = value
            if param == "max_tokens":
                optional_params["max_tokens"] = value
            if param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            if param == "n":
                optional_params["num_generations"] = value
            if param == "top_p":
                optional_params["p"] = value
            if param == "frequency_penalty":
                optional_params["frequency_penalty"] = value
            if param == "presence_penalty":
                optional_params["presence_penalty"] = value
            if param == "stop":
                optional_params["stop_sequences"] = [value] if isinstance(value, str) else value
            if param == "tools":
                optional_params["tools"] = value
            if param == "seed":
                optional_params["seed"] = value
        return optional_params

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict[str, object],
    ) -> dict:
        ## Load Config
        config: Final[Mapping[str, object]] = litellm.CohereChatConfig.get_config()
        for k, v in config.items():
            if (
                k not in optional_params
            ):  # completion(top_k=3) > cohere_config(top_k=3) <- allows for dynamic variables to be passed in
                optional_params[k] = v

        most_recent_message, chat_history = cohere_messages_pt_v2(
            messages=messages, model=model, llm_provider="cohere_chat"
        )

        ## Handle Tool Calling
        if "tools" in optional_params:
            _is_function_call: Final = True
            cohere_tools: Final = self._construct_cohere_tool(tools=optional_params["tools"])
            optional_params["tools"] = cohere_tools
        if isinstance(most_recent_message, dict):
            optional_params["tool_results"] = [most_recent_message]
        elif isinstance(most_recent_message, str):
            optional_params["message"] = most_recent_message

        ## check if chat history message is 'user' and 'tool_results' is given -> force_single_step=True, else cohere api fails
        if len(chat_history) > 0 and chat_history[-1]["role"] == "USER":
            optional_params["force_single_step"] = True

        return optional_params

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        try:
            raw_response_json: Final = _COHERE_CHAT_RESPONSE.validate_python(raw_response.json())
            model_response.choices[0].message.content = raw_response_json["text"]
        except Exception:
            raise CohereError(message=raw_response.text, status_code=raw_response.status_code)

        ## ADD CITATIONS
        if "citations" in raw_response_json:
            setattr(model_response, "citations", raw_response_json["citations"])

        ## Tool calling response
        cohere_tools_response: Final = raw_response_json.get("tool_calls", None)
        if cohere_tools_response is not None and cohere_tools_response != []:
            # convert cohere_tools_response to OpenAI response format
            tool_calls: Final[list[Mapping[str, object]]] = []
            for tool in cohere_tools_response:
                function_name = tool.get("name", "")
                generation_id = tool.get("generation_id", "")
                parameters = tool.get("parameters", {})
                tool_call = {
                    "id": f"call_{generation_id}",
                    "type": "function",
                    "function": {
                        "name": function_name,
                        "arguments": json.dumps(parameters),
                    },
                }
                tool_calls.append(tool_call)
            _message: Final = litellm.Message(
                tool_calls=tool_calls,
                content=None,
            )
            model_response.choices[0].message = _message

        ## CALCULATING USAGE - use cohere `billed_units` for returning usage
        billed_units: Final = raw_response_json.get("meta", {}).get("billed_units", {})

        prompt_tokens: Final = billed_units.get("input_tokens", 0)
        completion_tokens: Final = billed_units.get("output_tokens", 0)

        model_response.created = int(time.time())
        model_response.model = model
        usage: Final = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        setattr(model_response, "usage", usage)
        return model_response

    def _construct_cohere_tool(
        self,
        tools: list | None = None,
    ) -> list[Mapping[str, object]]:
        if tools is None:
            tools = []
        cohere_tools: Final[list[Mapping[str, object]]] = []
        for tool in tools:
            cohere_tool = self._translate_openai_tool_to_cohere(tool)
            cohere_tools.append(cohere_tool)
        return cohere_tools

    def _translate_openai_tool_to_cohere(
        self,
        openai_tool: dict,
    ) -> Mapping[str, object]:
        # cohere tools look like this
        """
        {
        "name": "query_daily_sales_report",
        "description": "Connects to a database to retrieve overall sales volumes and sales information for a given day.",
        "parameter_definitions": {
            "day": {
                "description": "Retrieves sales data for this day, formatted as YYYY-MM-DD.",
                "type": "str",
                "required": True
            }
        }
        }
        """

        # OpenAI tools look like this
        """
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }
        """
        function: Final = openai_tool["function"]
        cohere_tool: Final = {
            "name": function["name"],
            "description": function.get("description") or "",
            "parameter_definitions": {},
        }

        parameters: Final = function.get("parameters") or {}
        properties: Final = parameters.get("properties") or {}
        required_params: Final = parameters.get("required") or []

        for param_name, param_def in properties.items():
            cohere_param_def: Final = {
                "description": param_def.get("description", ""),
                "type": param_def.get("type", ""),
                "required": param_name in required_params,
            }
            cohere_tool["parameter_definitions"][param_name] = cohere_param_def

        return cohere_tool

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ):
        return CohereModelResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return CohereError(status_code=status_code, message=error_message)

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_key=target.api_key
            or litellm.cohere_key
            or get_secret_str("COHERE_API_KEY")
            or get_secret_str("CO_API_KEY")
            or litellm.api_key,
            api_base=target.api_base
            or litellm.api_base
            or get_secret_str("COHERE_API_BASE")
            or "https://api.cohere.ai/v1/chat",
            headers={**(target.headers or litellm.headers or {}), **(target.extra_headers or {})},
        )
