import json
import os
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from httpx._models import Headers, Response
from pydantic import BaseModel, TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm._uuid import uuid
from litellm.constants import LITELLM_MODEL_PREFIX_HIDDEN_PARAM
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    decoded_json_object,
    json_contains,
    json_loaded,
    keyword_arguments,
    map_finish_reason,
    require_attributes,
    require_get,
    subscript,
    sum_of,
)
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    convert_content_list_to_str,
    extract_images_from_message,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    concatenated_argument_object_count,
    split_tool_use_ids_of_message,
    split_tool_use_ids_per_message,
)
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    extract_reasoning_content,
    parse_content_for_reasoning,
)
from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
    parse_tool_call_arguments,
    salvage_concatenated_tool_arguments,
)
from litellm.litellm_core_utils.reasoning_effort_utils import OPAQUE_VALUE
from litellm.litellm_core_utils.token_counter import without_input_audio
from litellm.litellm_core_utils.tool_fields import tool_params_without_hosted_mcp
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException, ChatCallTarget
from litellm.llms.ollama.common_utils import with_bearer_authorization
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.ollama import (
    OllamaChatCompletionMessage,
    OllamaToolCall,
    OllamaToolCallFunction,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantToolCall,
    ChatCompletionUsageBlock,
    OpenAIChatCompletionFinishReason,
)
from litellm.types.utils import ModelResponse, ModelResponseStream

from ..common_utils import OllamaError, cached_prompt_tokens_details, done_chunk_usage, ollama_think, reject_input_audio

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_REQUEST_PARAMS: Final = TypeAdapter(dict[str, object])
_DECODED_JSON: Final = TypeAdapter(object)


_TOOL_CALL_ARGUMENTS: Final = TypeAdapter(dict[str, object])
_TOOL_CALL_ITEMS: Final = TypeAdapter(list[object])


class _KeywordFields(TypedDict, total=False, extra_items=object):
    pass


class _SupportsSetItem(Protocol):
    def __setitem__(self, key: str, value: object, /) -> None: ...


class _MessageSlots(_SupportsSetItem, Protocol):
    def __delitem__(self, key: str, /) -> None: ...


_NON_STRING_FINISH_REASONS: Final[Mapping[object, OpenAIChatCompletionFinishReason]] = MappingProxyType({})


def _json_finish_reason(value: object) -> OpenAIChatCompletionFinishReason:
    if isinstance(value, str):
        return map_finish_reason(value)
    return _NON_STRING_FINISH_REASONS.get(value) or map_finish_reason(str(value))


def _split_json_reasoning_content(content: object) -> tuple[str | None, str | None]:
    return parse_content_for_reasoning(content)  # pyright: ignore[reportArgumentType]  # re raises its own TypeError


def _ollama_tool_call(tool_id: str | None, function: OllamaToolCallFunction) -> OllamaToolCall:
    return OllamaToolCall(function=function) if tool_id is None else OllamaToolCall(id=tool_id, function=function)


def _salvaged_tool_calls(
    name: str, raw_arguments: object, tool_id: str | None, split_ids: Mapping[str, tuple[str, ...]]
) -> tuple[OllamaToolCall, ...]:
    if not isinstance(raw_arguments, str):
        return ()
    objects: Final = salvage_concatenated_tool_arguments(raw_arguments)
    call_ids: Final = (tool_id, *split_ids.get(tool_id, ())) if isinstance(tool_id, str) and tool_id else (tool_id,)
    if len(objects) > len(call_ids):
        return ()
    return tuple(
        _ollama_tool_call(call_id, OllamaToolCallFunction(name=name, arguments=call_arguments))
        for call_id, call_arguments in zip(call_ids, objects, strict=False)
    )


def _to_ollama_tool_calls(
    model: str, tool_call: ChatCompletionAssistantToolCall, split_ids: Mapping[str, tuple[str, ...]]
) -> tuple[OllamaToolCall, ...]:
    function: Final = tool_call["function"]
    name: Final = function.get("name") or ""
    raw_arguments: Final[object] = function.get("arguments")
    tool_id: Final = tool_call.get("id")
    try:
        parsed: Final[object] = (
            _DECODED_JSON.validate_python(
                parse_tool_call_arguments(raw_arguments, tool_name=name, context="Ollama chat request")
            )
            if isinstance(raw_arguments, str) or raw_arguments is None
            else raw_arguments
        )
        arguments: Final = _TOOL_CALL_ARGUMENTS.validate_python({} if parsed is None else parsed)
    except ValueError:
        salvaged: Final = _salvaged_tool_calls(name, raw_arguments, tool_id, split_ids)
        if not salvaged:
            raise litellm.BadRequestError(
                message=f"OllamaException - arguments of assistant tool call {tool_id!r} are not a JSON object",
                model=model,
                llm_provider="ollama_chat",
            ) from None
        return salvaged
    return (_ollama_tool_call(tool_id, OllamaToolCallFunction(name=name, arguments=arguments)),)


def _tool_result_copies(
    message: OllamaChatCompletionMessage, split_ids: Mapping[str, tuple[str, ...]]
) -> tuple[OllamaChatCompletionMessage, ...]:
    tool_call_id: Final = message.get("tool_call_id")
    if not isinstance(tool_call_id, str):
        return ()
    return tuple({**message, "tool_call_id": split_id} for split_id in split_ids.get(tool_call_id, ()))


def _tool_names_by_call_id(messages: Sequence[object]) -> Mapping[str, str]:
    pairs: Final = tuple(map(_call_id_and_name, chain.from_iterable(map(_assistant_tool_calls, messages))))
    return MappingProxyType(dict(pair for pair in pairs if pair is not None))


def _call_id_and_name(tool_call: Mapping[str, object]) -> tuple[str, str] | None:
    call_id: Final = tool_call.get("id")
    function: Final = as_str_mapping(tool_call.get("function"))
    name: Final = None if function is None else function.get("name")
    return (call_id, name) if isinstance(call_id, str) and isinstance(name, str) and name else None


def _assistant_tool_calls(message: object) -> tuple[Mapping[str, object], ...]:
    fields: Final = as_str_mapping(message.model_dump(exclude_none=True) if isinstance(message, BaseModel) else message)
    tool_calls: Final = None if fields is None else fields.get("tool_calls")
    if not isinstance(tool_calls, list):
        return ()
    parsed: Final = tuple(map(as_str_mapping, _TOOL_CALL_ITEMS.validate_python(tool_calls)))
    return tuple(tool_call for tool_call in parsed if tool_call is not None)


def _tool_result_name(message: object, tool_names_by_call_id: Mapping[str, str]) -> str | None:
    fields: Final = as_str_mapping(message)
    if fields is None or fields.get("role") != "tool":
        return None
    explicit_name: Final = fields.get("name")
    if isinstance(explicit_name, str) and explicit_name:
        return explicit_name
    tool_call_id: Final = fields.get("tool_call_id")
    return tool_names_by_call_id.get(tool_call_id) if isinstance(tool_call_id, str) else None


class OllamaChatConfig(BaseConfig):
    """
    Reference: https://github.com/ollama/ollama/blob/main/docs/api.md#parameters

    The class `OllamaConfig` provides the configuration for the Ollama's API interface. Below are the parameters:

    - `mirostat` (int): Enable Mirostat sampling for controlling perplexity. Default is 0, 0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0. Example usage: mirostat 0

    - `mirostat_eta` (float): Influences how quickly the algorithm responds to feedback from the generated text. A lower learning rate will result in slower adjustments, while a higher learning rate will make the algorithm more responsive. Default: 0.1. Example usage: mirostat_eta 0.1

    - `mirostat_tau` (float): Controls the balance between coherence and diversity of the output. A lower value will result in more focused and coherent text. Default: 5.0. Example usage: mirostat_tau 5.0

    - `num_ctx` (int): Sets the size of the context window used to generate the next token. Default: 2048. Example usage: num_ctx 4096

    - `num_gqa` (int): The number of GQA groups in the transformer layer. Required for some models, for example it is 8 for llama2:70b. Example usage: num_gqa 1

    - `num_gpu` (int): The number of layers to send to the GPU(s). On macOS it defaults to 1 to enable metal support, 0 to disable. Example usage: num_gpu 0

    - `num_thread` (int): Sets the number of threads to use during computation. By default, Ollama will detect this for optimal performance. It is recommended to set this value to the number of physical CPU cores your system has (as opposed to the logical number of cores). Example usage: num_thread 8

    - `repeat_last_n` (int): Sets how far back for the model to look back to prevent repetition. Default: 64, 0 = disabled, -1 = num_ctx. Example usage: repeat_last_n 64

    - `repeat_penalty` (float): Sets how strongly to penalize repetitions. A higher value (e.g., 1.5) will penalize repetitions more strongly, while a lower value (e.g., 0.9) will be more lenient. Default: 1.1. Example usage: repeat_penalty 1.1

    - `temperature` (float): The temperature of the model. Increasing the temperature will make the model answer more creatively. Default: 0.8. Example usage: temperature 0.7

    - `seed` (int): Sets the random number seed to use for generation. Setting this to a specific number will make the model generate the same text for the same prompt. Example usage: seed 42

    - `stop` (string[]): Sets the stop sequences to use. Example usage: stop "AI assistant:"

    - `tfs_z` (float): Tail free sampling is used to reduce the impact of less probable tokens from the output. A higher value (e.g., 2.0) will reduce the impact more, while a value of 1.0 disables this setting. Default: 1. Example usage: tfs_z 1

    - `num_predict` (int): Maximum number of tokens to predict when generating text. Default: 128, -1 = infinite generation, -2 = fill context. Example usage: num_predict 42

    - `top_k` (int): Reduces the probability of generating nonsense. A higher value (e.g. 100) will give more diverse answers, while a lower value (e.g. 10) will be more conservative. Default: 40. Example usage: top_k 40

    - `top_p` (float): Works together with top-k. A higher value (e.g., 0.95) will lead to more diverse text, while a lower value (e.g., 0.5) will generate more focused and conservative text. Default: 0.9. Example usage: top_p 0.9

    - `system` (string): system prompt for model (overrides what is defined in the Modelfile)

    - `template` (string): the full prompt or prompt template (overrides what is defined in the Modelfile)
    """

    mirostat: int | None = None
    mirostat_eta: float | None = None
    mirostat_tau: float | None = None
    num_ctx: int | None = None
    num_gqa: int | None = None
    num_thread: int | None = None
    repeat_last_n: int | None = None
    repeat_penalty: float | None = None
    seed: int | None = None
    tfs_z: float | None = None
    num_predict: int | None = None
    top_k: int | None = None
    system: str | None = None
    template: str | None = None

    def __init__(
        self,
        mirostat: int | None = None,
        mirostat_eta: float | None = None,
        mirostat_tau: float | None = None,
        num_ctx: int | None = None,
        num_gqa: int | None = None,
        num_thread: int | None = None,
        repeat_last_n: int | None = None,
        repeat_penalty: float | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        stop: Sequence[object] | None = None,
        tfs_z: float | None = None,
        num_predict: int | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        system: str | None = None,
        template: str | None = None,
    ) -> None:
        locals_: Final[dict[str, object]] = locals().copy()
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls) -> dict[str, object]:
        return super().get_config()

    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "top_p",
            "temperature",
            "seed",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "tools",
            "tool_choice",
            "functions",
            "response_format",
            "reasoning_effort",
        ]

    def hosted_mcp_tool_handling(self, model: str) -> HostedMcpToolHandling:
        return "drops"

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        request_params: Final = tool_params_without_hosted_mcp(
            _REQUEST_PARAMS.validate_python(non_default_params),
            model=model,
            route="ollama_chat",
            drop_params=drop_params,
            handling=self.hosted_mcp_tool_handling(model),
        )
        for param, value in request_params.items():
            if param == "max_tokens" or param == "max_completion_tokens":
                optional_params["num_predict"] = value
            if param == "stream":
                optional_params["stream"] = value
            if param == "temperature":
                optional_params["temperature"] = value
            if param == "seed":
                optional_params["seed"] = value
            if param == "top_p":
                optional_params["top_p"] = value
            if param in {"frequency_penalty", "presence_penalty"}:
                optional_params[param] = value
            if param == "stop":
                optional_params["stop"] = value
            if param == "response_format" and isinstance(value, dict) and value.get("type") == "json_object":
                optional_params["format"] = "json"
            if param == "response_format" and isinstance(value, dict) and value.get("type") == "json_schema":
                if value.get("json_schema") and value["json_schema"].get("schema"):
                    optional_params["format"] = value["json_schema"]["schema"]
            if param == "reasoning_effort" and value is not None:
                optional_params["think"] = ollama_think(model, OPAQUE_VALUE.validate_python(value))
            ### FUNCTION CALLING LOGIC ###
            # Ollama 0.4+ supports native tool calling - pass tools directly
            # and let Ollama handle model capability detection
            # Fixes: https://github.com/BerriAI/litellm/issues/18922
            if param == "tools":
                optional_params["tools"] = value

            if param == "functions":
                optional_params["tools"] = value
        non_default_params.pop("tool_choice", None)  # causes ollama requests to hang
        non_default_params.pop("functions", None)  # causes ollama requests to hang
        return optional_params

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        if api_key is not None and "Authorization" not in headers:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        OPTIONAL

        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        return ensure_api_route(api_base or "http://localhost:11434", "api/chat")

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        stream: Final = optional_params.pop("stream", False)
        format: Final = optional_params.pop("format", None)
        keep_alive: Final = optional_params.pop("keep_alive", None)
        think: Final = optional_params.pop("think", None)
        function_name: Final = optional_params.pop("function_name", None)
        litellm_params["function_name"] = function_name
        tools: Final = optional_params.pop("tools", None)
        reject_input_audio("ollama_chat", messages, litellm_params)

        split_ids_by_message: Final = split_tool_use_ids_per_message(
            messages, concatenated_argument_object_count, str, "_"
        )

        tool_names_by_call_id: Final = _tool_names_by_call_id(messages)
        new_messages: Final[list[OllamaChatCompletionMessage]] = []
        for message_index, m in enumerate(messages):
            if isinstance(
                m, BaseModel
            ):  # avoid message serialization issues - https://github.com/BerriAI/litellm/issues/5319
                m = m.model_dump(exclude_none=True)
            tool_calls = m.get("tool_calls")
            new_tools: list[OllamaToolCall] | None = None
            if tool_calls is not None and isinstance(tool_calls, list):
                new_tools = []
                for tool in tool_calls:
                    typed_tool = ChatCompletionAssistantToolCall(**tool)
                    if typed_tool["type"] == "function":
                        new_tools.extend(
                            _to_ollama_tool_calls(
                                model, typed_tool, split_tool_use_ids_of_message(split_ids_by_message, message_index)
                            )
                        )
            reasoning_content, parsed_content = extract_reasoning_content(cast(dict, m))
            content_str = convert_content_list_to_str(cast(AllMessageValues, m))
            images = extract_images_from_message(cast(AllMessageValues, m))

            ollama_message = OllamaChatCompletionMessage(
                role=cast(str, m.get("role")),
            )
            if reasoning_content is not None:
                ollama_message["thinking"] = reasoning_content
            if content_str is not None:
                ollama_message["content"] = content_str
            if images is not None:
                ollama_message["images"] = images
            if new_tools is not None:
                ollama_message["tool_calls"] = new_tools
            tool_call_id = m.get("tool_call_id")
            if tool_call_id is not None:
                ollama_message["tool_call_id"] = cast(str, tool_call_id)
            tool_name = _tool_result_name(m, tool_names_by_call_id)
            if tool_name is not None:
                ollama_message["tool_name"] = tool_name

            new_messages.append(ollama_message)
            new_messages.extend(
                _tool_result_copies(ollama_message, split_tool_use_ids_of_message(split_ids_by_message, message_index))
            )

        # Load Config
        config: Final = self.get_config()
        for k, v in config.items():
            if k not in optional_params:
                optional_params[k] = v

        data: Final[dict[str, object]] = {
            "model": model,
            "messages": new_messages,
            "options": optional_params,
            "stream": stream,
        }
        if format is not None:
            data["format"] = format
        if tools is not None:
            data["tools"] = tools
        if keep_alive is not None:
            data["keep_alive"] = keep_alive
        if think is not None:
            data["think"] = think

        return data

    def transform_response(
        self,
        model: str,
        raw_response: Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        ## LOGGING
        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response=raw_response.text,
            additional_args={
                "headers": None,
                "api_base": litellm_params.get("api_base"),
            },
        )

        response_json: Final = raw_response.json()
        response_fields: Final = require_get(_DECODED_JSON.validate_python(response_json))

        ## RESPONSE OBJECT
        _done_reason: Final = _json_finish_reason(response_fields.get("done_reason") or "stop")
        model_response.choices[0].finish_reason = _done_reason
        response_json_message: Final = response_fields.get("message")
        if response_json_message is not None:
            if json_contains(response_json_message, "thinking"):
                # remap 'thinking' to 'reasoning_content'
                thinking: Final = subscript(response_json_message, "thinking")
                message_slots: Final = require_attributes(
                    response_json_message, _MessageSlots, "__setitem__", "__delitem__"
                )
                message_slots["reasoning_content"] = thinking
                del message_slots["thinking"]
            elif decoded_json_object(response_json_message).get("content") is not None:
                # parse reasoning content from content
                reasoning_content, content = _split_json_reasoning_content(subscript(response_json_message, "content"))
                content_slots: Final = require_attributes(response_json_message, _SupportsSetItem, "__setitem__")
                content_slots["reasoning_content"] = reasoning_content
                content_slots["content"] = content

        if (
            request_data.get("format", "") == "json"
            and litellm_params.get("function_name") is not None
            and response_json_message is not None
        ):
            function_call: Final = decoded_json_object(json_loaded(subscript(response_json_message, "content")))
            message: Final = litellm.Message(
                **_KeywordFields(
                    content=None,
                    tool_calls=[
                        {
                            "id": f"call_{uuid.uuid4()}",
                            "function": {
                                "name": function_call.get(
                                    "name", _DECODED_JSON.validate_python(litellm_params.get("function_name"))
                                ),
                                "arguments": json.dumps(function_call.get("arguments", function_call)),
                            },
                            "type": "function",
                        }
                    ],
                    reasoning_content=require_get(response_json_message).get("reasoning_content"),
                )
            )
            model_response.choices[0].message = message
            model_response.choices[0].finish_reason = "tool_calls"
        else:
            _message: Final = litellm.Message(
                **_KeywordFields(**keyword_arguments(response_json_message, litellm.Message))
            )
            model_response.choices[0].message = _message
            # Set finish_reason to "tool_calls" when tool_calls are present
            # Fixes: https://github.com/BerriAI/litellm/issues/18922
            if _message.tool_calls:
                model_response.choices[0].finish_reason = "tool_calls"
        model_response.created = int(time.time())
        model_response.model = "ollama_chat/" + model
        set_hidden_param(model_response, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, "ollama_chat/")
        prompt_eval_count: Final = response_fields.get("prompt_eval_count")
        prompt_tokens: Final = (
            prompt_eval_count
            if prompt_eval_count is not None
            else litellm.token_counter(messages=without_input_audio(messages))
        )
        completion_tokens: Final = response_fields.get(
            "eval_count",
            litellm.token_counter(text=response_json["message"]["content"]),
        )
        setattr(
            model_response,
            "usage",
            litellm.Usage(
                **_KeywordFields(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=sum_of(prompt_tokens, completion_tokens),
                    prompt_tokens_details=cached_prompt_tokens_details(
                        response_fields.get("prompt_eval_cached_count"), prompt_eval_count
                    ),
                )
            ),
        )
        return model_response

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | Headers
    ) -> BaseLLMException:
        return OllamaError(status_code=status_code, message=error_message, headers=headers)

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ):
        return OllamaChatCompletionResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        api_key: Final = target.api_key or litellm.ollama_key or os.environ.get("OLLAMA_API_KEY") or litellm.api_key
        return replace(
            target,
            api_base=litellm.api_base
            or target.api_base
            or get_secret_str("OLLAMA_API_BASE")
            or "http://localhost:11434",
            api_key=api_key,
            headers=with_bearer_authorization(target.headers, api_key),
        )


def _done_chunk_usage(chunk: Mapping[str, object]) -> ChatCompletionUsageBlock | None:
    prompt_eval_count: Final = chunk.get("prompt_eval_count")
    eval_count: Final = chunk.get("eval_count")
    if chunk.get("done") is not True or not isinstance(prompt_eval_count, int) or not isinstance(eval_count, int):
        return None
    return done_chunk_usage(chunk, prompt_eval_count, eval_count)


def _raise_error_sent_in_chunk(chunk: Mapping[str, object]) -> None:
    error: Final = chunk.get("error")
    if error is not None:
        raise OllamaError(
            message=str(error),
            status_code=500,
            headers={"Content-Type": "application/json"},
        )


class OllamaChatCompletionResponseIterator(BaseModelResponseIterator):
    started_reasoning_content: bool = False
    finished_reasoning_content: bool = False
    seen_tool_calls: bool = False
    _next_tool_call_index: int = 0

    def _is_function_call_complete(self, function_args: str | dict[str, object]) -> bool:
        if isinstance(function_args, dict):
            return True
        try:
            json.loads(function_args)
            return True
        except Exception:
            return False

    def chunk_parser(self, chunk: dict) -> ModelResponseStream:
        _raise_error_sent_in_chunk(cast("Mapping[str, object]", chunk))  # cast-ok: a decoded JSON object
        try:
            """
            Expected chunk format:
            {
                "model": "llama3.1",
                "created_at": "2025-05-24T02:12:05.859654Z",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "function": {
                            "name": "get_latest_album_ratings",
                            "arguments": {
                                "artist_name": "Taylor Swift"
                            }
                        }
                    }]
                },
                "done_reason": "stop",
                "done": true,
                ...
            }

            Need to:
            - convert 'message' to 'delta'
            - return finish_reason when done is true
            - return usage when done is true

            """
            from litellm.types.utils import Delta, StreamingChoices

            # process tool calls - if complete function arg - add id to tool call
            tool_calls: Final = chunk["message"].get("tool_calls")
            if tool_calls is not None:
                self.seen_tool_calls = True
                for tool_call in tool_calls:
                    tool_call["index"] = self._next_tool_call_index
                    self._next_tool_call_index += 1
                    function_args = tool_call.get("function").get("arguments")
                    if function_args is not None and len(function_args) > 0:
                        is_function_call_complete = self._is_function_call_complete(function_args)
                        if is_function_call_complete:
                            tool_call["id"] = str(uuid.uuid4())

            # PROCESS REASONING CONTENT
            reasoning_content: str | None = None
            content: str | None = None
            if chunk["message"].get("thinking"):
                reasoning_content = chunk["message"].get("thinking")
                self.started_reasoning_content = True
            if chunk["message"].get("content"):
                if self.started_reasoning_content and not self.finished_reasoning_content:
                    self.finished_reasoning_content = True

                message_content = chunk["message"].get("content")
                if "<think>" in message_content:
                    message_content = message_content.replace("<think>", "")

                    self.started_reasoning_content = True

                if "</think>" in message_content and self.started_reasoning_content:
                    message_content = message_content.replace("</think>", "")
                    self.finished_reasoning_content = True

                if self.started_reasoning_content and not self.finished_reasoning_content:
                    reasoning_content = message_content
                else:
                    content = message_content

            delta: Final = Delta(
                content=content,
                reasoning_content=reasoning_content,
                tool_calls=tool_calls,
            )

            if chunk["done"] is True:
                finish_reason = chunk.get("done_reason") or "stop"
                # Override finish_reason when tool_calls appeared in any chunk
                # Fixes: https://github.com/BerriAI/litellm/issues/18922
                # Fixes: https://github.com/BerriAI/litellm/issues/34692
                if self.seen_tool_calls:
                    finish_reason = "tool_calls"
                choices = [
                    StreamingChoices(
                        delta=delta,
                        finish_reason=finish_reason,
                    )
                ]
            else:
                choices = [
                    StreamingChoices(
                        delta=delta,
                    )
                ]

            return ModelResponseStream(
                id=str(uuid.uuid4()),
                object="chat.completion.chunk",
                created=int(time.time()),  # ollama created_at is in UTC
                usage=_done_chunk_usage(chunk),
                model=chunk["model"],
                choices=choices,
            )
        except KeyError as e:
            raise OllamaError(
                message=f"KeyError: {e}, Got unexpected response from Ollama: {chunk}",
                status_code=400,
                headers={"Content-Type": "application/json"},
            )
        except Exception as e:
            raise e
