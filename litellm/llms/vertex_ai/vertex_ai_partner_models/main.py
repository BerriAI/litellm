# What is this?
## API Handler for calling Vertex AI Partner Models
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm import LlmProviders
from litellm.litellm_core_utils.prompt_templates.common_utils import messages_with_file_parts_as_image_urls
from litellm.llms.vertex_ai.request_labels import (
    VERTEX_LABELS_HEADER,
    vertex_partner_labels_header,
    vertex_request_label_fields,
)
from litellm.types.llms.vertex_ai import VertexPartnerProvider
from litellm.utils import ModelResponse

from ...custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from ...custom_httpx.llm_http_handler import BaseLLMHTTPHandler, LiteLLMLoggingObj
from ..vertex_llm_base import VertexBase

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

base_llm_http_handler = BaseLLMHTTPHandler()
_PARAMS: Final = TypeAdapter(Mapping[str, object])


def _mapping(source: object) -> Mapping[str, object]:
    return _PARAMS.validate_python(source) if isinstance(source, Mapping) else {}


def _caller_labels(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    extra_body_labels: Final = _mapping(optional_params.get("extra_body")).get("labels")
    return {**_mapping(optional_params.get("labels")), **_mapping(extra_body_labels)}


class VertexAIError(Exception):
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        self.request = httpx.Request(method="POST", url=" https://cloud.google.com/vertex-ai/")
        self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(self.message)  # Call the base class constructor with the parameters it needs


class PartnerModelPrefixes(str, Enum):
    META_PREFIX = "meta/"
    DEEPSEEK_PREFIX = "deepseek-ai"
    MISTRAL_PREFIX = "mistral"
    CODERESTAL_PREFIX = "codestral"
    JAMBA_PREFIX = "jamba"
    CLAUDE_PREFIX = "claude"
    QWEN_PREFIX = "qwen"
    GPT_OSS_PREFIX = "openai/gpt-oss-"
    MINIMAX_PREFIX = "minimaxai/"
    MOONSHOT_PREFIX = "moonshotai/"
    ZAI_PREFIX = "zai-org/"
    GEMMA_MAAS_PREFIX = "google/gemma-"


class VertexAIPartnerModels(VertexBase):
    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def is_vertex_partner_model(model: str):
        """
        Check if the model string is a Vertex AI Partner Model
        Only use this once you have confirmed that custom_llm_provider is vertex_ai

        Returns:
            bool: True if the model string is a Vertex AI Partner Model, False otherwise
        """
        if (
            model.startswith(PartnerModelPrefixes.META_PREFIX)
            or model.startswith(PartnerModelPrefixes.DEEPSEEK_PREFIX)
            or model.startswith(PartnerModelPrefixes.MISTRAL_PREFIX)
            or model.startswith(PartnerModelPrefixes.CODERESTAL_PREFIX)
            or model.startswith(PartnerModelPrefixes.JAMBA_PREFIX)
            or model.startswith(PartnerModelPrefixes.CLAUDE_PREFIX)
            or model.startswith(PartnerModelPrefixes.QWEN_PREFIX)
            or model.startswith(PartnerModelPrefixes.GPT_OSS_PREFIX)
            or model.startswith(PartnerModelPrefixes.MINIMAX_PREFIX)
            or model.startswith(PartnerModelPrefixes.MOONSHOT_PREFIX)
            or model.startswith(PartnerModelPrefixes.ZAI_PREFIX)
            or model.startswith(PartnerModelPrefixes.GEMMA_MAAS_PREFIX)
        ):
            return True
        return False

    @staticmethod
    def should_use_openai_handler(model: str):
        OPENAI_LIKE_VERTEX_PROVIDERS: Final = [
            "llama",
            PartnerModelPrefixes.DEEPSEEK_PREFIX,
            PartnerModelPrefixes.QWEN_PREFIX,
            PartnerModelPrefixes.GPT_OSS_PREFIX,
            PartnerModelPrefixes.MINIMAX_PREFIX,
            PartnerModelPrefixes.MOONSHOT_PREFIX,
            PartnerModelPrefixes.ZAI_PREFIX,
            PartnerModelPrefixes.GEMMA_MAAS_PREFIX,
        ]
        if any(provider in model for provider in OPENAI_LIKE_VERTEX_PROVIDERS):
            return True
        return False

    @staticmethod
    def chat_calls_openai_like_handler(model: str) -> bool:
        """A chat call to ``model`` goes out through the OpenAI-like chat handler, as an AI21 or Mistral model's does."""
        return (
            not VertexAIPartnerModels.should_use_openai_handler(model)
            and PartnerModelPrefixes.CLAUDE_PREFIX not in model
            and any(
                prefix in model
                for prefix in (
                    PartnerModelPrefixes.MISTRAL_PREFIX,
                    PartnerModelPrefixes.CODERESTAL_PREFIX,
                    PartnerModelPrefixes.JAMBA_PREFIX,
                )
            )
        )

    def completion(
        self,
        model: str,
        messages: list,
        model_response: ModelResponse,
        print_verbose: Callable[..., object],
        encoding: "Tokenizer | None",
        logging_obj: LiteLLMLoggingObj,
        api_base: str | None,
        optional_params: dict,
        custom_prompt_dict: dict,
        headers: dict[str, object] | None,
        timeout: float | httpx.Timeout,
        litellm_params: dict[str, object],
        vertex_project=None,
        vertex_location=None,
        vertex_credentials=None,
        logger_fn: object = None,
        acompletion: bool = False,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
    ):
        try:
            from litellm.llms.anthropic.chat import AnthropicChatCompletion
            from litellm.llms.codestral.completion.handler import (
                CodestralTextCompletion,
            )
            from litellm.llms.openai_like.chat.handler import OpenAILikeChatHandler
        except Exception as e:
            raise VertexAIError(
                status_code=400,
                message=f"Failed to import a partner model handler. Got error: {e}",
            )

        try:
            access_token, project_id = self._ensure_access_token(
                credentials=vertex_credentials,
                project_id=vertex_project,
                custom_llm_provider="vertex_ai",
            )

            openai_like_chat_completions: Final = OpenAILikeChatHandler()
            codestral_fim_completions: Final = CodestralTextCompletion()
            anthropic_chat_completions: Final = AnthropicChatCompletion()

            ## CONSTRUCT API BASE
            stream: Final[bool] = optional_params.get("stream", False) or False

            optional_params["stream"] = stream

            if self.should_use_openai_handler(model):
                partner = VertexPartnerProvider.llama
            elif "mistral" in model or "codestral" in model:
                partner = VertexPartnerProvider.mistralai
            elif "jamba" in model:
                partner = VertexPartnerProvider.ai21
            elif "claude" in model:
                partner = VertexPartnerProvider.claude
            else:
                raise ValueError(f"Unknown partner model: {model}")

            api_base = self.get_complete_vertex_url(
                custom_api_base=api_base,
                vertex_location=vertex_location,
                vertex_project=vertex_project,
                project_id=project_id,
                partner=partner,
                stream=stream,
                model=model,
            )

            label_fields: Final = vertex_request_label_fields() if partner == VertexPartnerProvider.mistralai else ()
            params: Final = _PARAMS.validate_python(optional_params)
            labels_header: Final = (
                vertex_partner_labels_header(
                    label_fields,
                    _caller_labels(params),
                    _PARAMS.validate_python(headers or {}),
                    _PARAMS.validate_python(litellm_params),
                )
                if label_fields
                else None
            )
            if label_fields and "labels" in optional_params:
                del optional_params["labels"]  # rebind-ok: labels travel in the X-Vertex-AI-Labels header, not the body
            extra_body: Final = _mapping(params.get("extra_body"))
            if label_fields and "labels" in extra_body:
                optional_params["extra_body"] = {  # rebind-ok: a copy, so a shared deployment extra_body stays intact
                    key: value for key, value in extra_body.items() if key != "labels"
                }
            vertex_labels_headers: Final = {} if labels_header is None else {VERTEX_LABELS_HEADER: labels_header}

            if "codestral" in model or "mistral" in model:
                model = model.split("@")[0]

            if "codestral" in model and litellm_params.get("text_completion") is True:
                optional_params["model"] = model
                text_completion_model_response: Final = litellm.TextCompletionResponse(stream=stream)
                return codestral_fim_completions.completion(
                    model=model,
                    messages=messages,
                    api_base=api_base,
                    api_key=access_token,
                    custom_prompt_dict=custom_prompt_dict,
                    model_response=text_completion_model_response,
                    print_verbose=print_verbose,
                    logging_obj=logging_obj,
                    optional_params=optional_params,
                    acompletion=acompletion,
                    litellm_params=litellm_params,
                    logger_fn=logger_fn,
                    timeout=timeout,
                    encoding=encoding,
                    headers=vertex_labels_headers,
                )
            elif "claude" in model:
                # Build a new dict so we never mutate the shared deployment extra_headers object.
                headers = {
                    **(headers or {}),
                    "Authorization": f"Bearer {access_token}",
                }

                optional_params.update(
                    {
                        "anthropic_version": "vertex-2023-10-16",
                        "is_vertex_request": True,
                    }
                )

                return anthropic_chat_completions.completion(
                    model=model,
                    messages=messages,
                    api_base=api_base,
                    acompletion=acompletion,
                    custom_prompt_dict=litellm.custom_prompt_dict,
                    model_response=model_response,
                    print_verbose=print_verbose,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    logger_fn=logger_fn,
                    encoding=encoding,  # for calculating input/output tokens
                    api_key=access_token,
                    logging_obj=logging_obj,
                    headers=headers,
                    timeout=timeout,
                    client=client,
                    custom_llm_provider=LlmProviders.VERTEX_AI.value,
                )
            elif self.should_use_openai_handler(model):
                return base_llm_http_handler.completion(
                    model=model,
                    stream=stream,
                    messages=list(messages_with_file_parts_as_image_urls(messages)),
                    acompletion=acompletion,
                    api_base=api_base,
                    model_response=model_response,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    custom_llm_provider="vertex_ai",
                    timeout=timeout,
                    headers=headers,
                    encoding=encoding,
                    api_key=access_token,
                    logging_obj=logging_obj,  # model call logging done inside the class as we make need to modify I/O to fit aleph alpha's requirements
                    client=client,
                )
            return openai_like_chat_completions.completion(
                model=model,
                messages=messages,
                api_base=api_base,
                api_key=access_token,
                custom_prompt_dict=custom_prompt_dict,
                model_response=model_response,
                print_verbose=print_verbose,
                logging_obj=logging_obj,
                optional_params=optional_params,
                acompletion=acompletion,
                litellm_params=litellm_params,
                logger_fn=logger_fn,
                client=client,
                timeout=timeout,
                encoding=encoding,
                custom_llm_provider="vertex_ai",
                custom_endpoint=True,
                headers={"Content-Type": "application/json", **vertex_labels_headers}
                if vertex_labels_headers
                else None,
            )

        except Exception as e:
            if hasattr(e, "status_code"):
                raise e
            raise VertexAIError(status_code=500, message=str(e))

    async def count_tokens(
        self,
        model: str,
        messages: Sequence[Mapping[str, object]],
        litellm_params: Mapping[str, object],
        vertex_project: object = None,
        vertex_location: object = None,
        vertex_credentials: object = None,
        system: object | None = None,
        tools: Sequence[Mapping[str, object]] | None = None,
        count_options: Mapping[str, object] = MappingProxyType({}),
        context_management: object = None,
    ):
        """
        Count tokens for Vertex AI partner models (Anthropic Claude, Mistral, etc.)

        Args:
            model: The model name (e.g., "claude-3-5-sonnet-20241022")
            messages: List of messages in Anthropic Messages API format
            litellm_params: LiteLLM parameters dict
            vertex_project: Optional Google Cloud project ID
            vertex_location: Optional Vertex AI location
            vertex_credentials: Optional Vertex AI credentials

        Returns:
            Dict containing token count information
        """
        # Note: we intentionally do not import `vertexai` (the Gemini SDK shipped
        # by `google-cloud-aiplatform`) on this path. Partner models such as
        # Claude on Vertex use the Anthropic Messages API protocol directly via
        # `:rawPredict`, and `VertexAIPartnerModelsTokenCounter` reaches that
        # endpoint with an authenticated httpx client — it never touches the
        # Gemini SDK. Requiring `google-cloud-aiplatform>=1.38` here turned a
        # SDK-free Anthropic-protocol call into a hard dependency on the Gemini
        # SDK (see #28084), breaking `/v1/messages/count_tokens` for Claude-on-
        # Vertex on any LiteLLM install without that extra. Stay SDK-free.
        try:
            from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import (
                VertexAIPartnerModelsTokenCounter,
            )

            # Prepare request data in Anthropic Messages API format
            request_data: Final = {
                "model": model,
                "messages": messages,
                **MappingProxyType(
                    {
                        key: value
                        for key, value in (
                            ("system", system),
                            ("tools", tools),
                            ("context_management", context_management),
                        )
                        if value is not None
                    }
                ),
                **count_options,
            }

            # Prepare litellm_params with credentials
            _litellm_params: Final = {
                **litellm_params,
                **{
                    key: value
                    for key, value in (
                        ("vertex_project", vertex_project),
                        ("vertex_location", vertex_location),
                        ("vertex_credentials", vertex_credentials),
                    )
                    if value
                },
            }

            # Call the token counter
            token_counter: Final = VertexAIPartnerModelsTokenCounter()
            result: Final = await token_counter.handle_count_tokens_request(
                model=model,
                request_data=request_data,
                litellm_params=_litellm_params,
            )

            return result

        except Exception as e:
            if hasattr(e, "status_code"):
                raise e
            raise VertexAIError(status_code=500, message=str(e))
