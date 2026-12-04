import json
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Final, cast

from httpx._models import Headers, Response
from pydantic import BaseModel, TypeAdapter

import litellm
from litellm._uuid import uuid
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.litellm_core_utils.core_helpers import map_finish_reason
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    convert_content_list_to_str,
    extract_images_from_message,
    extract_reasoning_content,
    parse_tool_call_arguments,
    salvage_concatenated_tool_arguments,
    tool_reference_parts_as_text_in_tool_messages,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    concatenated_argument_object_count,
    split_tool_use_ids_of_message,
    split_tool_use_ids_per_message,
)
from litellm.litellm_core_utils.tool_fields import tool_params_without_hosted_mcp
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException
from litellm.types.llms.ollama import (
    OllamaChatCompletionMessage,
    OllamaToolCall,
    OllamaToolCallFunction,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantToolCall,
    ChatCompletionUsageBlock,
)
from litellm.types.utils import ModelResponse, ModelResponseStream

from ..common_utils import OllamaError

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_REQUEST_PARAMS: Final = TypeAdapter(dict[str, object])
_TOOL_CALL_ARGUMENTS: Final = TypeAdapter(dict[str, object])


def _salvaged_tool_call_functions(
    name: str, raw_arguments: object, tool_id: str | None, split_ids: Mapping[str, tuple[str, ...]]
) -> tuple[OllamaToolCallFunction, ...]:
    if not isinstance(raw_arguments, str):
        return ()
    objects: Final = salvage_concatenated_tool_arguments(raw_arguments)
    extra_ids: Final = split_ids.get(tool_id, ()) if isinstance(tool_id, str) and tool_id else ()
    if len(objects) > 1 + len(extra_ids):
        return ()
    return tuple(OllamaToolCallFunction(name=name, arguments=call_arguments) for call_arguments in objects)


def _to_ollama_tool_call_functions(
    model: str, tool_call: ChatCompletionAssistantToolCall, split_ids: Mapping[str, tuple[str, ...]]
) -> tuple[OllamaToolCallFunction, ...]:
    function: Final = tool_call["function"]
    name: Final = function.get("name") or ""
    raw_arguments: Final[object] = function.get("arguments")
    tool_id: Final = tool_call.get("id")
    try:
        parsed: Final[object] = (
            parse_tool_call_arguments(raw_arguments, tool_name=name, context="Ollama chat request")
            if isinstance(raw_arguments, str) or raw_arguments is None
            else raw_arguments
        )
        arguments: Final = _TOOL_CALL_ARGUMENTS.validate_python({} if parsed is None else parsed)
    except ValueError:
        salvaged: Final = _salvaged_tool_call_functions(name, raw_arguments, tool_id, split_ids)
        if not salvaged:
            raise litellm.BadRequestError(
                message=f"OllamaException - arguments of assistant tool call {tool_id!r} are not a JSON object",
                model=model,
                llm_provider="ollama_chat",
            ) from None
        return salvaged
    return (OllamaToolCallFunction(name=name, arguments=arguments),)


def _tool_result_copies(
    message: OllamaChatCompletionMessage, split_ids: Mapping[str, tuple[str, ...]]
) -> tuple[OllamaChatCompletionMessage, ...]:
    tool_call_id: Final = message.get("tool_call_id")
    if not isinstance(tool_call_id, str):
        return ()
    return tuple({**message, "tool_call_id": split_id} for split_id in split_ids.get(tool_call_id, ()))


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
        stop: list | None = None,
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

    def get_supported_openai_params(self, model: str):
        return [
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "top_p",
            "temperature",
            "seed",
            "frequency_penalty",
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
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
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
            if param == "frequency_penalty":
                optional_params["repeat_penalty"] = value
            if param == "stop":
                optional_params["stop"] = value
            if param == "response_format" and isinstance(value, dict) and value.get("type") == "json_object":
                optional_params["format"] = "json"
            if param == "response_format" and isinstance(value, dict) and value.get("type") == "json_schema":
                if value.get("json_schema") and value["json_schema"].get("schema"):
                    optional_params["format"] = value["json_schema"]["schema"]
            if param == "reasoning_effort" and value is not None:
                if model.startswith("gpt-oss"):
                    optional_params["think"] = value
                else:
                    optional_params["think"] = value in {"low", "medium", "high"}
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
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        if api_key is not None and "Authorization" not in headers:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: bool | None = None,
    ) -> str:
        """
        OPTIONAL

        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        clean_api_base: Final = (api_base or "http://localhost:11434").rstrip("/")
        if clean_api_base.endswith("/api/chat"):
            return clean_api_base
        return f"{clean_api_base}/api/chat"

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        stream: Final = optional_params.pop("stream", False)
        format: Final = optional_params.pop("format", None)
        keep_alive: Final = optional_params.pop("keep_alive", None)
        think: Final = optional_params.pop("think", None)
        function_name: Final = optional_params.pop("function_name", None)
        litellm_params["function_name"] = function_name
        tools: Final = optional_params.pop("tools", None)

        split_ids_by_message: Final = split_tool_use_ids_per_message(
            messages, concatenated_argument_object_count, str, "_"
        )
        new_messages: Final = []
        for message_index, m in enumerate(tool_reference_parts_as_text_in_tool_messages(messages)):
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
                            OllamaToolCall(function=function)
                            for function in _to_ollama_tool_call_functions(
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

            new_messages.extend(
                (
                    ollama_message,
                    *_tool_result_copies(
                        ollama_message, split_tool_use_ids_of_message(split_ids_by_message, message_index)
                    ),
                )
            )

        # Load Config
        config: Final = self.get_config()
        for k, v in config.items():
            if k not in optional_params:
                optional_params[k] = v

        data: Final = {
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
        request_data: dict,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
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

        ## RESPONSE OBJECT
        _done_reason: Final = map_finish_reason(response_json.get("done_reason") or "stop")
        model_response.choices[0].finish_reason = _done_reason
        response_json_message: Final = response_json.get("message")
        if response_json_message is not None:
            if "thinking" in response_json_message:
                # remap 'thinking' to 'reasoning_content'
                response_json_message["reasoning_content"] = response_json_message["thinking"]
                del response_json_message["thinking"]
            elif response_json_message.get("content") is not None:
                # parse reasoning content from content
                from litellm.litellm_core_utils.prompt_templates.common_utils import (
                    parse_content_for_reasoning,
                )

                reasoning_content, content = parse_content_for_reasoning(response_json_message["content"])
                response_json_message["reasoning_content"] = reasoning_content
                response_json_message["content"] = content

        if (
            request_data.get("format", "") == "json"
            and litellm_params.get("function_name") is not None
            and response_json_message is not None
        ):
            function_call: Final = json.loads(response_json_message["content"])
            message: Final = litellm.Message(
                content=None,
                tool_calls=[
                    {
                        "id": f"call_{uuid.uuid4()}",
                        "function": {
                            "name": function_call.get("name", litellm_params.get("function_name")),
                            "arguments": json.dumps(function_call.get("arguments", function_call)),
                        },
                        "type": "function",
                    }
                ],
                reasoning_content=response_json_message.get("reasoning_content"),
            )
            model_response.choices[0].message = message
            model_response.choices[0].finish_reason = "tool_calls"
        else:
            _message: Final = litellm.Message(**response_json_message)
            model_response.choices[0].message = _message
            # Set finish_reason to "tool_calls" when tool_calls are present
            # Fixes: https://github.com/BerriAI/litellm/issues/18922
            if _message.tool_calls:
                model_response.choices[0].finish_reason = "tool_calls"
        model_response.created = int(time.time())
        model_response.model = "ollama_chat/" + model
        prompt_tokens = response_json.get("prompt_eval_count", litellm.token_counter(messages=messages))
        completion_tokens: Final = response_json.get(
            "eval_count",
            litellm.token_counter(text=response_json["message"]["content"]),
        )
        setattr(
            model_response,
            "usage",
            litellm.Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )
        return model_response

    def get_error_class(self, error_message: str, status_code: int, headers: dict | Headers) -> BaseLLMException:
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


def _done_chunk_usage(chunk: Mapping[str, object]) -> ChatCompletionUsageBlock | None:
    prompt_eval_count: Final = chunk.get("prompt_eval_count")
    eval_count: Final = chunk.get("eval_count")
    if chunk.get("done") is not True or not isinstance(prompt_eval_count, int) or not isinstance(eval_count, int):
        return None
    return ChatCompletionUsageBlock(
        prompt_tokens=prompt_eval_count,
        completion_tokens=eval_count,
        total_tokens=prompt_eval_count + eval_count,
    )


class OllamaChatCompletionResponseIterator(BaseModelResponseIterator):
    started_reasoning_content: bool = False
    finished_reasoning_content: bool = False
    seen_tool_calls: bool = False
    _next_tool_call_index: int = 0

    def _is_function_call_complete(self, function_args: str | dict) -> bool:
        if isinstance(function_args, dict):
            return True
        try:
            json.loads(function_args)
            return True
        except Exception:
            return False

    def chunk_parser(self, chunk: dict) -> ModelResponseStream:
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
