"""
Translate from OpenAI's `/v1/chat/completions` to SAP Generative AI Hub's Orchestration Service`v2/completion`
"""

import os
import types
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, Final, Union

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import require_get
from litellm.litellm_core_utils.prompt_templates.common_utils import message_with_file_parts_as_image_urls
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

from ...openai.chat.gpt_transformation import OpenAIGPTConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

from ..credentials import AICoreDeploymentList, get_token_creator
from .handler import (
    AsyncSAPStreamIterator,
    GenAIHubOrchestrationError,
    SAPStreamIterator,
)
from .models import (
    ChatCompletionTool,
    ChatMessage,
    OrchestrationRequest,
    ResponseFormat,
    ResponseFormatJSONSchema,
    SAPAssistantMessage,
    SAPMessage,
    SAPToolChatMessage,
    SAPUserMessage,
)
from .reasoning import normalize_reasoning_blocks

_DECODED_JSON: Final = TypeAdapter(object)


# Keys routed outside SAP orchestration `model.params` (prompt, stream, fallbacks, etc.)
_SAP_MODEL_PARAMS_EXCLUDED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "tools",
        "tool_choice",
        "stream_options",
        "fallback_sap_modules",
        "placeholder_values",
        "model_version",
    }
)


class _OrchestrationConfiguration(BaseModel):
    """The fields discovery reads from an AI Core /lm/configurations/{id} response"""

    model_config = ConfigDict(frozen=True, extra="ignore")
    executable_id: str = Field(default="", alias="executableId")
    name: str = ""


def validate_dict(
    data: Mapping[str, object], model: type[BaseModel]
) -> dict[str, object]:  # mutable-ok: pydantic validation boundary; both input and output are untyped wire dicts
    return model(**data).model_dump(by_alias=True, exclude_unset=True)


def _fold_message_cache_control(
    message: Mapping[str, object],
) -> Mapping[str, object]:
    """Move a message-level cache_control marker onto the content block.

    litellm's cache_control_injection_points hook attaches cache_control to the
    message dict itself when content is a plain string.  The SAP message models
    have no such top-level field, so it would be silently dropped.  When content
    is a string, promote it to a one-element list so the marker survives.
    When content is already a non-empty list whose last element is a
        dict, propagate the marker onto that element — it marks the cache
    breakpoint for the whole block.  In all other cases (empty list, None,
    unrecognized type) the marker is silently dropped.
    """
    cache_control = message.get("cache_control")
    if cache_control is None:
        return message
    base = {k: v for k, v in message.items() if k != "cache_control"}
    content = message.get("content")
    if isinstance(content, str):
        base["content"] = [{"type": "text", "text": content, "cache_control": cache_control}]
        return base
    if isinstance(content, list) and content and isinstance(content[-1], dict):
        base["content"] = [
            *content[:-1],
            {**content[-1], "cache_control": cache_control},
        ]
        return base
    return base


def _message_role_mapping(role: str) -> type[ChatMessage]:
    return {
        "user": SAPUserMessage,
        "assistant": SAPAssistantMessage,
        "tool": SAPToolChatMessage,
    }.get(role, SAPMessage)


def _messages_to_sap_template(messages: list[AllMessageValues]) -> list[dict[str, object]]:
    template: Final[list[dict[str, object]]] = []
    for message in messages:
        folded_message = _fold_message_cache_control(message_with_file_parts_as_image_urls(message))
        message_role_class = _message_role_mapping(str(folded_message["role"]))
        validated_message = validate_dict(folded_message, message_role_class)
        template.append(validated_message)
    return template


class GenAIHubOrchestrationConfig(OpenAIGPTConfig):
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
    model_version: str = "latest"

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
    ) -> None:
        locals_: Final[Mapping[str, object]] = types.MappingProxyType(locals().copy())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)
        self.token_creator = None
        self._base_url = None
        self._resource_group = None
        self._request_authorization: str | None = None

    def run_env_setup(self, service_key: str | None = None) -> None:
        try:
            self.token_creator, self._base_url, self._resource_group = get_token_creator(service_key)
        except ValueError as err:
            raise GenAIHubOrchestrationError(status_code=400, message=err.args[0])

    @property
    def headers(self) -> dict[str, str]:
        if self.token_creator is None:
            self.run_env_setup()
        access_token = self.token_creator()  # pyright: ignore[reportOptionalCall]  # run_env_setup set it or raised
        return {
            "Authorization": access_token,
            "AI-Resource-Group": self.resource_group,
            "Content-Type": "application/json",
            "AI-Client-Type": "LiteLLM",
        }

    @property
    def base_url(self) -> str:
        if self._base_url is None:
            self.run_env_setup()
        return self._base_url

    @property
    def resource_group(self) -> str:
        if self._resource_group is None:
            self.run_env_setup()
        return self._resource_group

    def _invalidate_rejected_token(self, authorization: str | None) -> None:
        if self.token_creator is not None and authorization is not None:
            self.token_creator.invalidate(authorization)

    def _get_with_current_token(self, path: str) -> httpx.Response:
        request_headers: Final = self.headers
        response: Final = litellm.module_level_client.get(join_api_base(self.base_url, path), headers=request_headers)
        if response.status_code == 401:
            self._invalidate_rejected_token(request_headers["Authorization"])
        return response

    def _get_from_ai_core(self, path: str) -> httpx.Response:
        first_try: Final = self._get_with_current_token(path)
        response: Final = self._get_with_current_token(path) if first_try.status_code == 401 else first_try
        if response.status_code == 401:
            raise GenAIHubOrchestrationError(status_code=401, message=response.text)
        return response

    def _is_orchestration_configuration(self, configuration_id: str) -> bool:
        configuration: Final = _DECODED_JSON.validate_python(
            self._get_from_ai_core(f"lm/configurations/{configuration_id}").json()
        )
        return require_get(configuration).get("executableId") == "orchestration"

    @cached_property
    def deployment_url(self) -> str:
        deployments: Final[AICoreDeploymentList] = self._get_from_ai_core("lm/deployments").json()
        valid: Final[list[tuple[str, str]]] = [
            (dep["deploymentUrl"], dep["createdAt"])
            for dep in deployments.get("resources", [])
            if dep.get("scenarioId") == "orchestration" and self._is_orchestration_configuration(dep["configurationId"])
        ]
        if not valid:
            raise GenAIHubOrchestrationError(
                status_code=400,
                message=(
                    "No orchestration deployment found for this SAP AI Core resource group. Create one, or set "
                    "AICORE_ORCHESTRATION_DEPLOYMENT_URL, or pass deployment_url in optional_params, to skip "
                    "discovery."
                ),
            )
        # newest first
        ranked: Final = sorted(valid, key=lambda dep: dep[1], reverse=True)
        if len(ranked) > 1:
            litellm.verbose_logger.warning(
                "SAP: %d orchestration deployments found; using newest (url=%r). Others ignored: %r.",
                len(ranked),
                ranked[0][0],
                [url for url, _ in ranked[1:]],
            )
        return ranked[0][0]

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, str] | httpx.Headers
    ) -> BaseLLMException:
        if status_code == 401:
            self._invalidate_rejected_token(self._request_authorization)
        return super().get_error_class(error_message, status_code, headers)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str):
        params: Final = [
            "frequency_penalty",
            "logit_bias",
            "logprobs",
            "top_logprobs",
            "max_tokens",
            "max_completion_tokens",
            "prediction",
            "n",
            "presence_penalty",
            "seed",
            "stop",
            "stream",
            "stream_options",
            "temperature",
            "top_p",
            "tools",
            "tool_choice",
            "function_call",
            "functions",
            "extra_headers",
            "parallel_tool_calls",
            "reasoning_effort",
            "response_format",
            "thinking",
            "timeout",
        ]
        # Remove response_format for providers that don't support it on SAP GenAI Hub
        if (
            model.startswith("amazon")
            or model.startswith("cohere")
            or model.startswith("alephalpha")
            or model == "gpt-4"
        ):
            params.remove("response_format")
        if model.startswith("gemini") or model.startswith("amazon"):
            params.remove("tool_choice")
        return params

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        if api_key:
            self.run_env_setup(api_key)
        return self.headers

    def sign_request(
        self,
        headers: Mapping[str, object],
        optional_params: Mapping[str, object],
        request_data: Mapping[str, object],
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict[str, object], bytes | None]:  # mutable-ok: BaseConfig.sign_request returns a dict
        authorization: Final = self.headers["Authorization"]
        self._request_authorization = authorization
        return {**headers, "Authorization": authorization}, None

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ):
        # get_config() can leak the `deployment_url` cached_property object into optional_params; only a str is an override
        override: Final = optional_params.get("deployment_url")
        explicit_url: Final = override if isinstance(override, str) else None
        deployment_url: Final = (
            explicit_url or os.environ.get("AICORE_ORCHESTRATION_DEPLOYMENT_URL") or self.deployment_url
        )
        return join_api_base(deployment_url, "v2/completion")

    def _build_prompt_module(
        self,
        model_name: str,
        template_messages: Sequence[object],
        params: dict,
    ) -> dict[str, object]:
        # Filter strict for GPT models only - SAP AI Core doesn't accept it as a model param
        # LangChain agents pass strict=true at top level, which fails for GPT models
        # Anthropic models accept strict, so preserve it for them
        if model_name.startswith("gpt") and "strict" in params:
            params.pop("strict")

        model_version: Final = params.pop("model_version", "latest")

        tools_ = params.pop("tools", [])
        tools_ = [validate_dict(tool, ChatCompletionTool) for tool in tools_]
        tools: Final = {"tools": tools_} if tools_ else {}

        response_format = params.pop("response_format", {})
        resp_type: Final = response_format.get("type", None)
        if resp_type:
            if resp_type == "json_schema":
                response_format = validate_dict(response_format, ResponseFormatJSONSchema)
            else:
                response_format = validate_dict(response_format, ResponseFormat)
            response_format = {"response_format": response_format}
        else:
            response_format = {}

        placeholder_defaults = params.pop("placeholder_defaults", {})
        placeholder_defaults = {"defaults": placeholder_defaults} if placeholder_defaults else {}

        optional_modules: Final[dict[str, object]] = {}
        optional_modules_lst: Final = ["grounding", "masking", "filtering", "translation"]
        for module in optional_modules_lst:
            if params.get(module, None) is not None:
                optional_modules[module] = params.pop(module)

        return {
            "prompt_templating": {
                "prompt": {
                    "template": template_messages,
                    **placeholder_defaults,
                    **tools,
                    **response_format,
                },
                "model": {
                    "name": model_name,
                    "params": params,
                    "version": model_version,
                },
            },
            **optional_modules,
        }

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        optional_params = dict(optional_params)
        optional_params.pop("deployment_url", None)

        template: Final = _messages_to_sap_template(messages)

        placeholder_values: Final = optional_params.pop("placeholder_values", None)
        fallback_modules: Final = optional_params.pop("fallback_sap_modules", [])

        optional_params.pop("stream", None)
        stream_config: Final[dict[str, object]] = {}
        if "stream_options" in optional_params:
            stream_options: Final = optional_params.pop("stream_options", {})
            if "chunk_size" in stream_options:
                stream_config["chunk_size"] = stream_options["chunk_size"]
            if "delimiters" in stream_options:
                stream_config["delimiters"] = stream_options["delimiters"]

        optional_params.pop("tool_choice", None)

        modules: Final = [
            self._build_prompt_module(
                model_name=model,
                template_messages=template,
                params=dict(optional_params),
            )
        ]

        for modules_dict in fallback_modules:
            modules_dict = dict(modules_dict)
            fallback_model = modules_dict.pop("model", None)
            if fallback_model is None:
                raise ValueError("Each entry in `fallback_sap_modules` must include a 'model' key.")
            fallback_model = fallback_model.removeprefix("sap/")
            fallback_template = modules_dict.pop("messages", [])

            modules.append(
                self._build_prompt_module(
                    model_name=fallback_model,
                    template_messages=fallback_template,
                    params=modules_dict,
                )
            )

        config_payload: Final[dict[str, object]] = {
            "modules": modules if len(modules) > 1 else modules[0],
        }
        if stream_config:
            config_payload["stream"] = stream_config

        request_body: Final[dict[str, object]] = {"config": config_payload}
        if placeholder_values is not None:
            request_body["placeholder_values"] = placeholder_values

        body: Final = validate_dict(request_body, OrchestrationRequest)

        return body

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        logging_obj.post_call(
            input=messages,
            api_key=api_key,
            original_response=raw_response.text,
            additional_args={"complete_input_dict": request_data},
        )
        response = ModelResponse.model_validate(
            normalize_reasoning_blocks(_DECODED_JSON.validate_python(raw_response.json()["final_result"]), "message")
        )

        # Strip markdown code blocks if JSON response_format was used with Anthropic models
        # SAP GenAI Hub with Anthropic models sometimes wraps JSON in ```json ... ```
        # based on prompt phrasing. GPT/Gemini models don't exhibit this behavior,
        # so we gate the stripping to avoid accidentally modifying valid responses.
        response_format: Final = optional_params.get("response_format", {})
        if response_format.get("type") in ("json_object", "json_schema"):
            if model.startswith("anthropic"):
                response = self._strip_markdown_json(response)

        return response

    def _strip_markdown_json(self, response: ModelResponse) -> ModelResponse:
        """Strip markdown code block wrapper from JSON content if present.

        SAP GenAI Hub with Anthropic models sometimes returns JSON wrapped in
        markdown code blocks (```json ... ```) depending on prompt phrasing.
        This method strips that wrapper to ensure consistent JSON output.
        """
        import re

        for choice in response.choices or []:
            if choice.message and choice.message.content:
                content = choice.message.content.strip()
                # Match ```json ... ``` or ``` ... ```
                match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", content, re.DOTALL)
                if match:
                    choice.message.content = match.group(1).strip()

        return response

    def get_model_response_iterator(
        self,
        streaming_response: Union[Iterator[str], AsyncIterator[str], "ModelResponse"],
        sync_stream: bool,
        json_mode: bool | None = False,
    ):
        if sync_stream:
            return SAPStreamIterator(response=streaming_response)  # pyright: ignore[reportArgumentType]  # streaming_response type matches at runtime
        else:
            return AsyncSAPStreamIterator(response=streaming_response)  # pyright: ignore[reportArgumentType]  # streaming_response type matches at runtime
