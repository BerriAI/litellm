import json
import re
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

from httpx._models import Headers, Response
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import LITELLM_MODEL_PREFIX_HIDDEN_PARAM
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    get_str_from_messages,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    PROMPTED_REPLY_KEY,
    convert_to_ollama_image,
    ollama_pt,
    render_custom_prompt_template,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    async_inline_remote_media,
    inline_remote_image_urls,
)
from litellm.litellm_core_utils.reasoning_effort_utils import OPAQUE_VALUE
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException, ChatCallTarget
from litellm.llms.ollama.common_utils import with_bearer_authorization
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionUsageBlock,
)
from litellm.types.utils import (
    Delta,
    GenericStreamingChunk,
    ModelResponse,
    ModelResponseStream,
    ProviderField,
    StreamingChoices,
    generate_id,
)

from ..common_utils import (
    OllamaError,
    OllamaModelInfo,
    cached_prompt_tokens_details,
    convert_image,
    done_chunk_usage,
    ollama_think,
    reject_input_audio,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class _OllamaGenerateReasoning(LiteLLMBaseModel):
    """The two `/api/generate` fields a reply's reasoning can arrive in."""

    model_config = ConfigDict(extra="ignore")

    # Absent and explicitly null are distinct here: Ollama omits `response` where it sends
    # no text, and sends null where the reply carries none, which stay "" and None downstream.
    response: str | None = ""
    thinking: str | None = None

    @classmethod
    def from_response(cls, response_json: object) -> "_OllamaGenerateReasoning":
        try:
            return cls.model_validate(response_json)
        except ValidationError:
            return cls()

    def split(self) -> tuple[str | None, str | None]:
        """Reasoning reaches `/api/generate` either in the top-level `thinking` field or
        inline in `<think>` tags, never both. The field wins, matching `ollama_chat`."""
        from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
            parse_content_for_reasoning,
        )

        if self.thinking:
            return self.thinking, self.response
        if self.response is None:
            return None, None
        return parse_content_for_reasoning(self.response)


@with_config(ConfigDict(extra="allow", strict=True))
class _OllamaGenerateMessage(TypedDict):
    content: ReadOnly[NotRequired[str]]


@with_config(ConfigDict(extra="allow", strict=True))
class _OllamaGenerateResponse(TypedDict):
    message: ReadOnly[NotRequired[_OllamaGenerateMessage]]
    prompt_eval_count: ReadOnly[NotRequired[int]]
    eval_count: ReadOnly[NotRequired[int]]


_OLLAMA_GENERATE_RESPONSE: Final = TypeAdapter(_OllamaGenerateResponse)
_JSON_VALUE: Final = TypeAdapter(object)
_PROMPTED_ANSWER: Final = re.compile(
    rf"""\s*\{{\s*"{PROMPTED_REPLY_KEY}"\s*:\s*"((?:[^"\\]|\\u[0-9a-fA-F]{{4}}|\\[^u])*)"""
    r"""(?:"\s*(?:\}\s*)?|\\(?:u[0-9a-fA-F]{0,3})?)?"""
)
_JSON_OBJECT_START: Final = re.compile(r"(?:```(?:json)?\s*)?\{")
_JSON_OBJECT_PARTIAL_START: Final = re.compile(r"`{0,3}|```(?:j|js|jso|json)?\s*")


def _strip_json_code_fence(text: str) -> str:
    stripped: Final = text.strip()
    if not stripped.startswith("```"):
        return text
    return stripped.removeprefix("```").removeprefix("json").removesuffix("```").strip()


def _prompted_answer(reply: str | None) -> str | None:
    answer: Final = _PROMPTED_ANSWER.fullmatch(_strip_json_code_fence(reply or ""))
    if answer is None:
        return None
    try:
        text: Final[object] = json.loads(f'"{answer.group(1)}"', strict=False)
    except json.JSONDecodeError:
        return None
    return text.encode("utf-8", "ignore").decode("utf-8") if isinstance(text, str) else None


class OllamaConfig(BaseConfig):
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
    num_gpu: int | None = None
    num_thread: int | None = None
    repeat_last_n: int | None = None
    repeat_penalty: float | None = None
    temperature: float | None = None
    seed: int | None = None
    stop: list | None = None  # stop is a list based on this - https://github.com/ollama/ollama/pull/442
    tfs_z: float | None = None
    num_predict: int | None = None
    top_k: int | None = None
    top_p: float | None = None
    system: str | None = None
    template: str | None = None

    def __init__(
        self,
        mirostat: int | None = None,
        mirostat_eta: float | None = None,
        mirostat_tau: float | None = None,
        num_ctx: int | None = None,
        num_gqa: int | None = None,
        num_gpu: int | None = None,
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
    def get_config(cls):
        return super().get_config()

    def get_required_params(self) -> list[ProviderField]:
        """For a given provider, return it's required fields with a description"""
        return [
            ProviderField(
                field_name="base_url",
                field_type="string",
                field_description="Your Ollama API Base",
                field_value="http://10.10.11.249:11434",
            )
        ]

    def get_supported_openai_params(self, model: str):
        return [
            "max_tokens",
            "stream",
            "top_p",
            "temperature",
            "seed",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "response_format",
            "max_completion_tokens",
            "reasoning_effort",
        ]

    def hosted_mcp_tool_handling(self, model: str) -> HostedMcpToolHandling:
        return "drops"

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        for param, value in non_default_params.items():
            if param == "max_tokens" or param == "max_completion_tokens":
                optional_params["num_predict"] = value
            elif param == "stream":
                optional_params["stream"] = value
            elif param == "temperature":
                optional_params["temperature"] = value
            elif param == "seed":
                optional_params["seed"] = value
            elif param == "top_p":
                optional_params["top_p"] = value
            elif param in {"frequency_penalty", "presence_penalty"}:
                optional_params[param] = value
            elif param == "stop":
                optional_params["stop"] = value
            elif param == "reasoning_effort" and value is not None:
                optional_params["think"] = ollama_think(model, OPAQUE_VALUE.validate_python(value))
            elif param == "response_format" and isinstance(value, dict):
                if value["type"] == "json_object":
                    optional_params["format"] = "json"
                elif value["type"] == "json_schema":
                    optional_params["format"] = value["json_schema"]["schema"]

        return optional_params

    def _supports_function_calling(self, ollama_model_info: Mapping[str, object]) -> bool:
        """
        Check if the 'template' field in the ollama_model_info contains a 'tools' or 'function' key.
        """
        _template: Final[str] = str(ollama_model_info.get("template", "") or "")
        return "tools" in _template.lower()

    def _get_max_tokens(self, ollama_model_info: dict) -> int | None:
        _model_info: Final[dict] = ollama_model_info.get("model_info", {})

        for k, v in _model_info.items():
            if "context_length" in k:
                return v
        return None

    @staticmethod
    def get_api_key() -> str | None:
        """Get API key from environment variables or litellm configuration"""
        import os

        import litellm
        from litellm.secret_managers.main import get_secret_str

        return os.environ.get("OLLAMA_API_KEY") or litellm.api_key or get_secret_str("OLLAMA_API_KEY")

    def get_model_info(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, object] | None:
        """
        curl http://localhost:11434/api/show -d '{
          "name": "mistral"
        }'
        """
        return OllamaModelInfo().get_model_info(model=model, api_base=api_base, api_key=api_key)

    def get_error_class(self, error_message: str, status_code: int, headers: dict | Headers) -> BaseLLMException:
        return OllamaError(status_code=status_code, message=error_message, headers=headers)

    def transform_response(
        self,
        model: str,
        raw_response: Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        response_json: Final = _OLLAMA_GENERATE_RESPONSE.validate_python(raw_response.json())
        ## RESPONSE OBJECT
        model_response.choices[0].finish_reason = "stop"
        reasoning_content, content = _OllamaGenerateReasoning.from_response(response_json).split()
        answer: Final = _prompted_answer(content) if json_mode else None
        if answer is None and request_data.get("format", "") == "json":
            # Check if response field exists and is not empty before parsing JSON
            response_text = response_json.get("response", "")
            thinking: Final = _OllamaGenerateReasoning.from_response(response_json).thinking or None

            if not response_text or not response_text.strip():
                # Handle empty response gracefully - set empty content
                message = litellm.Message(content="", reasoning_content=thinking)
                model_response.choices[0].message = message
                model_response.choices[0].finish_reason = "stop"
            else:
                try:
                    response_content: Final = _JSON_VALUE.validate_python(
                        json.loads(_strip_json_code_fence(response_text))
                    )

                    # Check if this is a function call format with name/arguments structure
                    if (
                        isinstance(response_content, dict)
                        and "name" in response_content
                        and "arguments" in response_content
                    ):
                        # Handle as function call (original behavior)
                        function_call: Final = response_content
                        message = litellm.Message(
                            content=None,
                            reasoning_content=thinking,
                            tool_calls=[
                                {
                                    "id": f"call_{uuid.uuid4()}",
                                    "function": {
                                        "name": function_call["name"],
                                        "arguments": json.dumps(function_call["arguments"]),
                                    },
                                    "type": "function",
                                }
                            ],
                        )
                        model_response.choices[0].message = message
                        model_response.choices[0].finish_reason = "tool_calls"
                    else:
                        # Handle as regular JSON (new behavior)
                        message = litellm.Message(
                            content=json.dumps(response_content),
                            reasoning_content=thinking,
                        )
                        model_response.choices[0].message = message
                        model_response.choices[0].finish_reason = "stop"
                except json.JSONDecodeError:
                    # If JSON parsing fails, treat as regular text response
                    message = litellm.Message(content=content, reasoning_content=reasoning_content)
                    model_response.choices[0].message = message
                    model_response.choices[0].finish_reason = "stop"
        else:
            model_response.choices[0].message.content = content if answer is None else answer
            model_response.choices[0].message.reasoning_content = reasoning_content
        model_response.created = int(time.time())
        model_response.model = "ollama/" + model
        set_hidden_param(model_response, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, "ollama/")
        _prompt: Final = request_data.get("prompt", "")
        tokenizer: Final = encoding if encoding is not None else litellm.encoding
        prompt_tokens: Final = response_json.get(
            "prompt_eval_count",
            len(tokenizer.encode(_prompt, disallowed_special=())),
        )
        completion_tokens: Final = response_json.get(
            "eval_count", len((response_json.get("message") or {}).get("content", ""))
        )
        setattr(
            model_response,
            "usage",
            litellm.Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                prompt_tokens_details=cached_prompt_tokens_details(
                    response_json.get("prompt_eval_cached_count"), response_json.get("prompt_eval_count")
                ),
            ),
        )
        return model_response

    @property
    def uses_async_transform_request(self) -> bool:
        return True

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: BaseConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseConfig signature
        litellm_params: dict[str, object],  # mutable-ok: BaseConfig signature
        headers: dict[str, object],  # mutable-ok: BaseConfig signature
    ) -> dict[str, object]:  # mutable-ok: BaseConfig signature
        return self.transform_request(
            model=model,
            messages=await async_inline_remote_media(messages, should_inline=inline_remote_image_urls),
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: Mapping[str, object],
    ) -> dict:
        reject_input_audio("ollama", messages, litellm_params)
        custom_prompt_dict: Final = litellm_params.get("custom_prompt_dict") or litellm.custom_prompt_dict

        text_completion_request: Final = litellm_params.get("text_completion")
        if model in custom_prompt_dict:
            # check if the model has a registered custom prompt
            model_prompt_details: Final = custom_prompt_dict[model]
            ollama_prompt = render_custom_prompt_template(
                template=model_prompt_details, messages=messages, model=model, llm_provider="ollama"
            )
        elif text_completion_request:  # handle `/completions` requests
            ollama_prompt = get_str_from_messages(messages=messages)
        else:  # handle `/chat/completions` requests
            modified_prompt: Final = ollama_pt(model=model, messages=messages)
            if isinstance(modified_prompt, dict):
                ollama_prompt, images = (
                    modified_prompt["prompt"],
                    modified_prompt["images"],
                )
                optional_params["images"] = images
            else:
                ollama_prompt = modified_prompt
        stream: Final = optional_params.pop("stream", False)
        format: Final = optional_params.pop("format", None)
        images = optional_params.pop("images", None)
        think: Final = optional_params.pop("think", None)
        data: Final = {
            "model": model,
            "prompt": ollama_prompt,
            "options": optional_params,
            "stream": stream,
        }

        if format is not None:
            data["format"] = format
        if images is not None:
            data["images"] = [convert_image(convert_to_ollama_image(image)) for image in images]
        if think is not None:
            data["think"] = think

        return data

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
        return ensure_api_route(api_base or "http://localhost:11434", "api/generate")

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> "OllamaTextCompletionResponseIterator":
        return OllamaTextCompletionResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def get_model_response_iterator_for_request(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None,
        optional_params: Mapping[str, object],
        logging_obj: LiteLLMLoggingObj | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> "OllamaTextCompletionResponseIterator":
        return self.get_model_response_iterator(
            streaming_response=streaming_response, sync_stream=sync_stream, json_mode=json_mode
        )

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_base=litellm.api_base
            or target.api_base
            or get_secret_str("OLLAMA_API_BASE")
            or "http://localhost:11434",
            headers=with_bearer_authorization(target.headers, target.api_key),
        )


class OllamaTextCompletionResponseIterator(BaseModelResponseIterator):
    def __init__(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> None:
        super().__init__(streaming_response, sync_stream, json_mode)
        self.response_id: Final[str] = generate_id()
        self.started_reasoning_content: bool = False
        self.finished_reasoning_content: bool = False
        self.streamed_content: bool = False
        self.held_content: str = ""
        self.holding_json_object: bool = False

    def _hold_json_object_start(self, content: str) -> str | None:
        if self.streamed_content:
            return content
        self.held_content += content
        if self.holding_json_object:
            return None
        candidate: Final = self.held_content.lstrip()
        if _JSON_OBJECT_START.match(candidate):
            self.holding_json_object = True
            return None
        if _JSON_OBJECT_PARTIAL_START.fullmatch(candidate):
            return None
        self.streamed_content = True
        released: Final = self.held_content
        self.held_content = ""
        return released

    def _flush_held_content(self, usage: ChatCompletionUsageBlock | None) -> GenericStreamingChunk:
        held: Final = self.held_content
        self.held_content = ""
        answer: Final = _prompted_answer(held) if self.json_mode else None
        if answer is not None:
            return GenericStreamingChunk(text=answer, is_finished=True, finish_reason="stop", usage=usage)
        try:
            parsed: Final = _JSON_VALUE.validate_python(json.loads(_strip_json_code_fence(held)))
        except json.JSONDecodeError:
            return GenericStreamingChunk(text=held, is_finished=True, finish_reason="stop", usage=usage)
        if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
            return GenericStreamingChunk(
                text="",
                tool_use=ChatCompletionToolCallChunk(
                    id=f"call_{uuid.uuid4()}",
                    type="function",
                    function=ChatCompletionToolCallFunctionChunk(
                        name=parsed["name"], arguments=json.dumps(parsed["arguments"])
                    ),
                    index=0,
                ),
                is_finished=True,
                finish_reason="tool_calls",
                usage=usage,
            )
        return GenericStreamingChunk(text=held, is_finished=True, finish_reason="stop", usage=usage)

    def _handle_string_chunk(self, str_line: str) -> GenericStreamingChunk | ModelResponseStream:
        return self.chunk_parser(json.loads(str_line))

    def chunk_parser(self, chunk: dict) -> GenericStreamingChunk | ModelResponseStream:
        try:
            if "error" in chunk:
                raise Exception(f"Ollama Error - {chunk}")

            text = ""
            is_finished = False
            finish_reason = None
            if chunk["done"] is True:
                text = ""
                is_finished = True
                finish_reason = "stop"
                prompt_eval_count: Final[int | None] = chunk.get("prompt_eval_count", None)
                eval_count: Final[int | None] = chunk.get("eval_count", None)

                usage: ChatCompletionUsageBlock | None = None
                if prompt_eval_count is not None and eval_count is not None:
                    usage = done_chunk_usage(chunk, prompt_eval_count, eval_count)
                if self.held_content:
                    return self._flush_held_content(usage)
                return GenericStreamingChunk(
                    text=text,
                    is_finished=is_finished,
                    finish_reason=finish_reason,
                    usage=usage,
                )
            elif chunk["response"]:
                text = chunk["response"]
                reasoning_content: str | None = None
                content: str | None = None
                if text is not None:
                    if "<think>" in text:
                        text = text.replace("<think>", "")
                        self.started_reasoning_content = True
                    elif "</think>" in text:
                        text = text.replace("</think>", "")
                        self.finished_reasoning_content = True

                    if self.started_reasoning_content and not self.finished_reasoning_content:
                        reasoning_content = text
                    else:
                        content = self._hold_json_object_start(text)

                return ModelResponseStream(
                    id=self.response_id,
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(reasoning_content=reasoning_content, content=content),
                        )
                    ],
                    finish_reason=finish_reason,
                    usage=None,
                )
                # return GenericStreamingChunk(
                #     text=text,
                #     is_finished=is_finished,
                #     finish_reason="stop",
                #     usage=None,
                # )
            elif "thinking" in chunk and not chunk["response"]:
                # Return reasoning content as ModelResponseStream so UIs can render it
                thinking_content: Final = chunk.get("thinking") or ""
                return ModelResponseStream(
                    id=self.response_id,
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(reasoning_content=thinking_content),
                        )
                    ],
                )
            else:
                # In this case, 'thinking' is not present in the chunk, chunk["done"] is false,
                # and chunk["response"] is falsy (None or empty string),
                # but Ollama is just starting to stream, so it should be processed as a normal dict
                return ModelResponseStream(
                    id=self.response_id,
                    choices=[
                        StreamingChoices(
                            index=0,
                            delta=Delta(reasoning_content=""),
                        )
                    ],
                )
                # raise Exception(f"Unable to parse ollama chunk - {chunk}")
        except Exception as e:
            verbose_proxy_logger.error("Unable to parse ollama chunk - %s", chunk)
            raise e
