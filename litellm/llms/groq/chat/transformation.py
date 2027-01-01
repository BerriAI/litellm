"""
Translate from OpenAI's `/v1/chat/completions` to Groq's `/v1/chat/completions`
"""

from collections.abc import AsyncIterator, Coroutine, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Final, Literal, cast, overload

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.prompt_templates.common_utils import strip_litellm_internal_message_fields
from litellm.llms.base_llm.chat.transformation import ChatCallTarget, with_class_defaults
from litellm.llms.openai.chat.gpt_transformation import (
    OpenAIChatCompletionStreamingHandler,
)
from litellm.llms.openai.common_utils import OpenAIError
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
)
from litellm.types.utils import ModelResponse, ModelResponseStream, ServerToolUse

from ...openai_like.chat.transformation import OpenAILikeChatConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

GROQ_COMPOUND_MODELS: Final = frozenset({"compound", "compound-mini"})
_OPENAI_PARAMS_GROQ_REJECTS: Final = frozenset(
    {
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "modalities",
        "audio",
        "prediction",
        "top_logprobs",
    }
)


def _groq_refuses_value(param: str, value: object) -> bool:
    match param:
        case "logprobs" | "store" | "logit_bias":
            return bool(value)
        case "n":
            return isinstance(value, int | float) and value > 1
        case _:
            return False


class GroqExecutedToolIdentity(LiteLLMBaseModel):
    name: str | None = None
    type: str | None = None


_EXECUTED_TOOLS_ADAPTER: Final = TypeAdapter(tuple[GroqExecutedToolIdentity, ...])
_REQUEST_PARAMS: Final = TypeAdapter(dict[str, object])
_ATTRIBUTE_VALUE: Final = TypeAdapter(object)


class GroqChatConfig(OpenAILikeChatConfig):
    frequency_penalty: int | None = None
    function_call: str | dict | None = None
    functions: list | None = None
    logit_bias: dict | None = None
    max_tokens: int | None = None
    n: int | None = None
    presence_penalty: int | None = None
    stop: str | list | None = None
    temperature: int | None = None
    top_p: int | None = None
    response_format: dict | None = None
    tools: list | None = None
    tool_choice: str | dict | None = None
    reasoning_format: str | None = None

    def __init__(
        self,
        frequency_penalty: int | None = None,
        function_call: str | Mapping[str, object] | None = None,
        functions: Sequence[object] | None = None,
        logit_bias: Mapping[str, object] | None = None,
        max_tokens: int | None = None,
        n: int | None = None,
        presence_penalty: int | None = None,
        stop: str | Sequence[object] | None = None,
        temperature: int | None = None,
        top_p: int | None = None,
        response_format: Mapping[str, object] | None = None,
        tools: Sequence[object] | None = None,
        tool_choice: str | Mapping[str, object] | None = None,
        reasoning_format: str | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @property
    def custom_llm_provider(self) -> str | None:
        return "groq"

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> "GroqChatCompletionStreamingHandler":
        return GroqChatCompletionStreamingHandler(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def get_supported_openai_params(self, model: str) -> list[str]:
        base_params: Final = [
            param for param in super().get_supported_openai_params(model) if param not in _OPENAI_PARAMS_GROQ_REJECTS
        ]
        try:
            base_params.remove("max_retries")
        except ValueError:
            pass

        if not (
            self._is_compound_model(model)
            or litellm.supports_web_search(model=model, custom_llm_provider=self.custom_llm_provider)
        ):
            base_params.remove("web_search_options")

        try:
            if litellm.supports_reasoning(model=model, custom_llm_provider=self.custom_llm_provider):
                base_params.append("reasoning_format")
                if self._model_supports_reasoning_effort(model):
                    base_params.append("reasoning_effort")
        except Exception as e:
            verbose_logger.debug("Error checking if model supports reasoning: %s", e)

        return base_params

    @classmethod
    def _model_supports_reasoning_effort(cls, model: str) -> bool:
        """
        Check if the model accepts reasoning_effort on Groq.
        Consults the model catalog and returns False only if supports_reasoning_effort is explicitly False.
        """
        try:
            from litellm.utils import get_model_info

            model_info = get_model_info(model=model, custom_llm_provider="groq")
            if (supports_effort := model_info.get("supports_reasoning_effort")) is not None:
                return bool(supports_effort)
        except Exception:
            pass
        return True

    @staticmethod
    def _is_compound_model(model: str) -> bool:
        return model.removeprefix("groq/") in GROQ_COMPOUND_MODELS

    @overload
    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: Literal[True]
    ) -> Coroutine[object, object, list[AllMessageValues]]: ...

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]: ...

    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: bool = False
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:
        transformed_messages: Final = list(messages)
        for idx, message in enumerate(transformed_messages):
            """
            1. Don't pass 'null' function_call assistant message to groq - https://github.com/BerriAI/litellm/issues/5839
            """
            if isinstance(message, BaseModel):
                _message = message.model_dump()
            else:
                _message = message
            assistant_message = _message.get("role") == "assistant"
            if assistant_message:
                new_message = ChatCompletionAssistantMessage(role="assistant")
                for k, v in _message.items():
                    if v is not None:
                        new_message[k] = v
                transformed_messages[idx] = strip_litellm_internal_message_fields(new_message)

        if is_async:
            return super()._transform_messages(messages=transformed_messages, model=model, is_async=True)
        else:
            return super()._transform_messages(messages=transformed_messages, model=model, is_async=False)

    def transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: mirrors override contract
        model: str,
        is_async: bool = False,
    ) -> (
        list[AllMessageValues]  # mutable-ok: mirrors override contract
        | Coroutine[object, object, list[AllMessageValues]]
    ):
        return self._transform_messages(messages, model, is_async)

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        # groq is openai compatible, we just need to set this to custom_openai and have the api_base be https://api.groq.com/openai/v1
        api_base = api_base or get_secret_str("GROQ_API_BASE") or "https://api.groq.com/openai/v1"
        dynamic_api_key: Final = api_key or get_secret_str("GROQ_API_KEY")
        return api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def _should_fake_stream(self, optional_params: Mapping[str, object]) -> bool:
        """
        Groq doesn't support 'response_format' while streaming
        """
        if optional_params.get("response_format") is not None:
            return True

        return False

    def _create_json_tool_call_for_response_format(
        self,
        json_schema: dict[str, object],
    ) -> ChatCompletionToolParam:
        """
        Handles creating a tool call for getting responses in JSON format.

        Args:
            json_schema (Optional[dict]): The JSON schema the response should be in

        Returns:
            AnthropicMessagesTool: The tool call to send to Anthropic API to get responses in JSON format
        """
        return ChatCompletionToolParam(
            type="function",
            function=ChatCompletionToolParamFunctionChunk(
                name="json_tool_call",
                parameters=json_schema,
            ),
        )

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool = False,
        replace_max_completion_tokens_with_max_tokens: bool = False,  # groq supports max_completion_tokens
    ) -> dict:
        request_params: Final = _REQUEST_PARAMS.validate_python(non_default_params)
        refused_params: Final = (
            tuple(param for param, value in request_params.items() if _groq_refuses_value(param, value))
            if drop_params is True or litellm.drop_params is True
            else ()
        )
        if refused_params:
            verbose_logger.warning(
                "Dropping %s for groq model=%s (drop_params=True) because Groq refuses those values",
                [f"{param}={request_params[param]!r}" for param in refused_params],
                model,
            )
        _response_format: Final = non_default_params.get("response_format")
        if self._should_fake_stream(non_default_params):
            optional_params["fake_stream"] = True
        if _response_format is not None and isinstance(_response_format, dict):
            json_schema: dict | None = None
            if "response_schema" in _response_format:
                json_schema = _response_format["response_schema"]
            elif "json_schema" in _response_format:
                json_schema = _response_format["json_schema"]["schema"]
            """
            When using tools in this way: - https://docs.anthropic.com/en/docs/build-with-claude/tool-use#json-mode
            - You usually want to provide a single tool
            - You should set tool_choice (see Forcing tool use) to instruct the model to explicitly use that tool
            - Remember that the model will pass the input to the tool, so the name of the tool and description should be from the model's perspective.

            Note: This workaround is only for models that don't support native json_schema.
            Models like gpt-oss-120b, llama-4, kimi-k2 support native json_schema and should
            pass response_format directly to Groq.
            See: https://console.groq.com/docs/structured-outputs#supported-models
            """
            if json_schema is not None:
                # Check if model supports native response_schema
                if not litellm.supports_response_schema(model=model, custom_llm_provider="groq"):
                    # Check if user is also passing tools - this combination won't work
                    # See: https://console.groq.com/docs/structured-outputs
                    # "Streaming and tool use are not currently supported with Structured Outputs"
                    if "tools" in non_default_params:
                        raise litellm.BadRequestError(
                            message=f"Groq model '{model}' does not support native structured outputs. "
                            "LiteLLM uses a tool-calling workaround for structured outputs on this model, "
                            "which is incompatible with user-provided tools. "
                            "Either use a model that supports native structured outputs "
                            "(e.g., gpt-oss-120b, llama-4, kimi-k2), or remove the tools parameter. "
                            "See: https://console.groq.com/docs/structured-outputs#supported-models",
                            model=model,
                            llm_provider="groq",
                        )
                    # Use workaround only for models without native support
                    _tool_choice: Final = {
                        "type": "function",
                        "function": {"name": "json_tool_call"},
                    }
                    _tool: Final = self._create_json_tool_call_for_response_format(
                        json_schema=json_schema,
                    )
                    optional_params["tools"] = [_tool]
                    optional_params["tool_choice"] = _tool_choice
                    optional_params["json_mode"] = True
                    non_default_params.pop(
                        "response_format", None
                    )  # only remove if it's a json_schema - handled via using groq's tool calling params.
                # else: model supports native json_schema, let response_format pass through
        reasoning_format: Final = non_default_params.pop("reasoning_format", None)
        if reasoning_format is not None:
            optional_params["reasoning_format"] = reasoning_format

        if not self._model_supports_reasoning_effort(model) and "reasoning_effort" in non_default_params:
            if drop_params or litellm.drop_params:
                verbose_logger.warning(
                    f"Dropping reasoning_effort={non_default_params['reasoning_effort']} for model={model} because Groq does not support reasoning_effort on this model."
                )
                non_default_params.pop("reasoning_effort", None)
            else:
                raise litellm.UnsupportedParamsError(
                    message=f"reasoning_effort is not supported for {model} on Groq. To drop unsupported params set `litellm.drop_params = True`",
                    status_code=400,
                )

        web_search_options: Final = non_default_params.pop("web_search_options", None)
        accepted_params: Final = {
            param: value
            for param, value in request_params.items()
            if param in non_default_params and param not in refused_params
        }
        optional_params = super().map_openai_params(accepted_params, optional_params, model, drop_params)
        if web_search_options is None:
            return optional_params

        if web_search_options:
            verbose_logger.info(
                "Groq web search enabled; ignoring unsupported web_search_options fields: %s",
                sorted(web_search_options),
            )
        if self._is_compound_model(model):
            return optional_params
        if not any(tool.get("type") == "browser_search" for tool in optional_params.get("tools") or ()):
            optional_params = self._add_tools_to_optional_params(
                optional_params=optional_params,
                tools=[{"type": "browser_search"}],
            )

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
        model_response = super().transform_response(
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

        original_service_tier: Final = _ATTRIBUTE_VALUE.validate_python(getattr(model_response, "service_tier", None))
        mapped_service_tier: Final[Literal["auto", "default", "flex"]] = self._map_groq_service_tier(
            original_service_tier=original_service_tier
        )
        setattr(model_response, "service_tier", mapped_service_tier)
        self._add_web_search_usage(model_response=model_response)
        return model_response

    def _add_web_search_usage(self, model_response: ModelResponse) -> None:
        usage: Final = getattr(model_response, "usage", None)
        if usage is None:
            return
        actions: Final = self._executed_tool_actions(model_response)
        searches: Final = actions.count("browser.search") + actions.count("browser_search")
        opens: Final = actions.count("browser.open")
        if searches == 0 and opens == 0:
            return
        usage.server_tool_use = ServerToolUse(web_search_requests=searches, browser_open_requests=opens)

    @staticmethod
    def _executed_tool_actions(model_response: ModelResponse) -> tuple[str | None, ...]:
        try:
            return tuple(
                identity.name or identity.type
                for choice in model_response.choices
                for identity in _EXECUTED_TOOLS_ADAPTER.validate_python(
                    getattr(getattr(choice, "message", None), "executed_tools", None) or ()
                )
            )
        except ValidationError as e:
            verbose_logger.info("Groq executed_tools entries did not match the expected shape; not billed: %s", e)
            return ()

    def _map_groq_service_tier(self, original_service_tier: object) -> Literal["auto", "default", "flex"]:
        """
        Ensure groq service tier is OpenAI compatible.
        """
        if original_service_tier is None:
            return "auto"
        if original_service_tier not in ["auto", "default", "flex"]:
            return "auto"

        return cast(Literal["auto", "default", "flex"], original_service_tier)

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_base=target.api_base
            or litellm.api_base
            or get_secret_str("GROQ_API_BASE")
            or "https://api.groq.com/openai/v1",
            api_key=target.api_key or litellm.api_key or litellm.groq_key or get_secret_str("GROQ_API_KEY"),
            headers=target.headers or litellm.headers,
            optional_params=with_class_defaults(target.optional_params, type(self).get_config()),
        )


class GroqChatCompletionStreamingHandler(OpenAIChatCompletionStreamingHandler):
    def chunk_parser(self, chunk: dict) -> ModelResponseStream:
        error: Final = chunk.get("error")
        if error:
            raise OpenAIError(status_code=error.get("code"), message=error.get("message"), body=error)

        # Map Groq's 'reasoning' field to LiteLLM's 'reasoning_content' field
        # Groq returns delta.reasoning, but LiteLLM expects delta.reasoning_content
        choices: Final = chunk.get("choices", [])
        for choice in choices:
            delta = choice.get("delta", {})
            if "reasoning" in delta:
                delta["reasoning_content"] = delta.pop("reasoning")

        return super().chunk_parser(chunk)
