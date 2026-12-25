from collections.abc import Mapping
from functools import lru_cache
from itertools import chain
from typing import ClassVar, Final, get_args

from openai.types.chat.completion_create_params import (
    CompletionCreateParamsNonStreaming,
    CompletionCreateParamsStreaming,
)
from openai.types.completion_create_params import (
    CompletionCreateParamsNonStreaming as TextCompletionCreateParamsNonStreaming,
)
from openai.types.completion_create_params import (
    CompletionCreateParamsStreaming as TextCompletionCreateParamsStreaming,
)
from openai.types.embedding_create_params import EmbeddingCreateParams
from openai.types.image_edit_params import ImageEditParamsNonStreaming, ImageEditParamsStreaming
from openai.types.image_generate_params import ImageGenerateParamsNonStreaming, ImageGenerateParamsStreaming
from openai.types.responses.response_create_params import (
    ResponseCreateParamsNonStreaming,
    ResponseCreateParamsStreaming,
)
from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.secret_redaction import REDACTED
from litellm.types.images.main import IMAGE_CONFIG_FIELDS
from litellm.types.llms.anthropic import AnthropicMessagesRequest
from litellm.types.llms.openai import OpenAIAudioTranscriptionOptionalParams, ResponsesAPIOptionalRequestParams
from litellm.types.rerank import RerankRequest


def peek_reasoning_summary_aliases(optional_params: Mapping[str, object]) -> object | None:
    """Read AI-SDK-style reasoning summary from optional_params or nested extra_body.

    Uses key membership (not ``or`` chains) so falsy values like ``""`` are not skipped.
    """
    if "reasoningSummary" in optional_params:
        return optional_params["reasoningSummary"]
    if "reasoning_summary" in optional_params:
        return optional_params["reasoning_summary"]
    extra_body: Final = optional_params.get("extra_body")
    if isinstance(extra_body, dict):
        if "reasoningSummary" in extra_body:
            return extra_body["reasoningSummary"]
        if "reasoning_summary" in extra_body:
            return extra_body["reasoning_summary"]
    return None


_OPTIONAL_BOOL: Final = TypeAdapter[bool | None](bool | None)


def embeds_thought_signature_in_tool_call_id(litellm_params: Mapping[str, object]) -> bool:
    try:
        return _OPTIONAL_BOOL.validate_python(litellm_params.get("thought_signature_in_tool_call_id")) is not False
    except ValidationError:
        return True


_PARAMS_WITH_CREDENTIAL_ENTRIES: Final = frozenset({"tools", "mcp_servers"})
_ENTRY_CREDENTIAL_KEYS: Final = frozenset({"authorization", "authorization_token", "headers"})


_IMAGE_UPLOAD_PARAMS: Final = frozenset({"image", "mask", "markup"})
_GEMINI_IMAGE_PARAMS: Final = frozenset(
    {*IMAGE_CONFIG_FIELDS, "imageSize", "image_size", "aspectRatio", "aspect_ratio"}
)

_CREDENTIAL_ENTRY: Final = TypeAdapter[dict[str, object]](dict[str, object])
_CREDENTIAL_ENTRIES: Final = TypeAdapter[list[object]](list[object])


def _redact_entry_credentials(entry: object) -> object:
    try:
        fields: Final = _CREDENTIAL_ENTRY.validate_python(entry)
    except ValidationError:
        return entry
    return {key: REDACTED if key in _ENTRY_CREDENTIAL_KEYS else value for key, value in fields.items()}


def _without_entry_credentials(value: object) -> object:
    try:
        entries: Final = _CREDENTIAL_ENTRIES.validate_python(value)
    except ValidationError:
        return value
    return [_redact_entry_credentials(entry) for entry in entries]


class ModelParamHelper:
    # Cached at class level — deterministic set built from static OpenAI type annotations
    relevant_logging_args: ClassVar[frozenset[str]] = frozenset()

    @staticmethod
    def get_standard_logging_model_parameters(
        model_parameters: Mapping[str, object],
    ) -> dict[str, object]:
        supported_model_parameters: Final = ModelParamHelper.relevant_logging_args
        return {
            key: _without_entry_credentials(value) if key in _PARAMS_WITH_CREDENTIAL_ENTRIES else value
            for key, value in model_parameters.items()
            if key in supported_model_parameters or ModelParamHelper.is_image_config_form_field(key)
        }

    @staticmethod
    def is_image_config_form_field(param: str) -> bool:
        """
        Whether the param is an image config entry sent as a multipart form field, like `imageConfig[imageSize]`
        """
        field, bracket, _ = param.partition("[")
        return bool(bracket) and field in IMAGE_CONFIG_FIELDS

    @staticmethod
    def get_exclude_params_for_model_parameters() -> set[str]:
        return set(["messages", "prompt", "input", "system"])

    @staticmethod
    def get_relevant_args_to_use_for_logging() -> set[str]:
        """
        Gets all relevant llm api params besides the ones with prompt content
        """
        all_openai_llm_api_params: Final = ModelParamHelper.get_all_llm_api_params()
        # Exclude parameters that contain prompt content
        combined_kwargs: Final = all_openai_llm_api_params.difference(
            set(ModelParamHelper.get_exclude_params_for_model_parameters())
        )
        return combined_kwargs

    _get_relevant_args_to_use_for_logging = get_relevant_args_to_use_for_logging

    @staticmethod
    @lru_cache(maxsize=1)
    def get_all_llm_api_params() -> set[str]:
        """
        Gets the supported kwargs for each call type and combines them.

        The result is derived from static type annotations and fixed sets, so it
        is constant for the process lifetime. It is computed once and cached
        because it is rebuilt on every request through both the cache-key path
        (``Cache.get_cache_key``) and the spend-logging path
        (``_get_relevant_args_to_use_for_logging``). Callers treat the result as
        read-only.
        """
        chat_completion_kwargs: Final = ModelParamHelper._get_litellm_supported_chat_completion_kwargs()
        text_completion_kwargs: Final = ModelParamHelper._get_litellm_supported_text_completion_kwargs()
        embedding_kwargs: Final = ModelParamHelper._get_litellm_supported_embedding_kwargs()
        transcription_kwargs: Final = ModelParamHelper._get_litellm_supported_transcription_kwargs()
        rerank_kwargs: Final = ModelParamHelper._get_litellm_supported_rerank_kwargs()
        image_kwargs: Final = ModelParamHelper._get_litellm_supported_image_kwargs()
        responses_api_kwargs: Final = ModelParamHelper._get_litellm_supported_responses_api_kwargs()
        anthropic_messages_kwargs: Final = ModelParamHelper._get_litellm_supported_anthropic_messages_kwargs()
        exclude_kwargs: Final = ModelParamHelper._get_exclude_kwargs()

        combined_kwargs = chat_completion_kwargs.union(
            text_completion_kwargs,
            embedding_kwargs,
            transcription_kwargs,
            rerank_kwargs,
            image_kwargs,
            responses_api_kwargs,
            anthropic_messages_kwargs,
        )
        combined_kwargs = combined_kwargs.difference(exclude_kwargs)
        return combined_kwargs

    @staticmethod
    @lru_cache(maxsize=1)
    def get_image_only_llm_api_params() -> frozenset[str]:
        """
        Gets the image generation and image edit params that no other call type accepts
        """
        return ModelParamHelper._get_litellm_supported_image_kwargs().difference(
            ModelParamHelper._get_litellm_supported_chat_completion_kwargs(),
            ModelParamHelper._get_litellm_supported_text_completion_kwargs(),
            ModelParamHelper._get_litellm_supported_embedding_kwargs(),
            ModelParamHelper._get_litellm_supported_transcription_kwargs(),
            ModelParamHelper._get_litellm_supported_rerank_kwargs(),
            ModelParamHelper._get_litellm_supported_responses_api_kwargs(),
            ModelParamHelper._get_litellm_supported_anthropic_messages_kwargs(),
        )

    _get_all_llm_api_params = get_all_llm_api_params

    @staticmethod
    def get_litellm_provider_specific_params_for_chat_params() -> set[str]:
        return set(["thinking"])

    @staticmethod
    def _get_litellm_supported_chat_completion_kwargs() -> set[str]:
        """
        Get the litellm supported chat completion kwargs

        This follows the OpenAI API Spec
        """
        non_streaming_params: set[str] = set(getattr(CompletionCreateParamsNonStreaming, "__annotations__", {}).keys())
        streaming_params: Final[set[str]] = set(getattr(CompletionCreateParamsStreaming, "__annotations__", {}).keys())
        litellm_provider_specific_params: Final[set[str]] = (
            ModelParamHelper.get_litellm_provider_specific_params_for_chat_params()
        )
        all_chat_completion_kwargs: Final[set[str]] = non_streaming_params.union(streaming_params).union(
            litellm_provider_specific_params
        )
        return all_chat_completion_kwargs

    @staticmethod
    def _get_litellm_supported_text_completion_kwargs() -> set[str]:
        """
        Get the litellm supported text completion kwargs

        This follows the OpenAI API Spec
        """
        all_text_completion_kwargs: Final = set(
            getattr(TextCompletionCreateParamsNonStreaming, "__annotations__", {}).keys()
        ).union(set(getattr(TextCompletionCreateParamsStreaming, "__annotations__", {}).keys()))
        return all_text_completion_kwargs

    @staticmethod
    def _get_litellm_supported_rerank_kwargs() -> set[str]:
        """
        Get the litellm supported rerank kwargs
        """
        return set(RerankRequest.model_fields.keys())

    @staticmethod
    def _get_litellm_supported_image_kwargs() -> frozenset[str]:
        """
        Get the litellm supported image generation and image edit kwargs, without the uploaded files
        """
        openai_image_kwargs: Final = frozenset(
            chain.from_iterable(
                params.__annotations__
                for params in (
                    ImageGenerateParamsNonStreaming,
                    ImageGenerateParamsStreaming,
                    ImageEditParamsNonStreaming,
                    ImageEditParamsStreaming,
                )
            )
        )
        return (openai_image_kwargs | _GEMINI_IMAGE_PARAMS) - _IMAGE_UPLOAD_PARAMS

    @staticmethod
    def _get_litellm_supported_embedding_kwargs() -> set[str]:
        """
        Get the litellm supported embedding kwargs

        This follows the OpenAI API Spec
        """
        return set(getattr(EmbeddingCreateParams, "__annotations__", {}).keys())

    @staticmethod
    def _get_litellm_supported_transcription_kwargs() -> set[str]:
        """
        Get the litellm supported transcription kwargs

        This follows the OpenAI API Spec
        """
        litellm_transcription_kwargs: Final = set(get_args(OpenAIAudioTranscriptionOptionalParams))
        try:
            from openai.types.audio.transcription_create_params import (
                TranscriptionCreateParamsNonStreaming,
                TranscriptionCreateParamsStreaming,
            )

            non_streaming_kwargs = set(getattr(TranscriptionCreateParamsNonStreaming, "__annotations__", {}).keys())
            streaming_kwargs: Final = set(getattr(TranscriptionCreateParamsStreaming, "__annotations__", {}).keys())

            all_transcription_kwargs: Final = non_streaming_kwargs.union(streaming_kwargs, litellm_transcription_kwargs)
            return all_transcription_kwargs
        except Exception as e:
            verbose_logger.debug("Error getting transcription kwargs %s", str(e))
            return litellm_transcription_kwargs

    @staticmethod
    def _get_litellm_supported_responses_api_kwargs() -> set[str]:
        """
        Get the litellm supported responses API kwargs

        This follows the OpenAI API Spec, plus the request fields litellm forwards that the installed
        OpenAI SDK does not declare yet
        """
        non_streaming_params: set[str] = set(getattr(ResponseCreateParamsNonStreaming, "__annotations__", {}).keys())
        streaming_params: Final[set[str]] = set(getattr(ResponseCreateParamsStreaming, "__annotations__", {}).keys())
        return non_streaming_params.union(streaming_params, ResponsesAPIOptionalRequestParams.__annotations__)

    @staticmethod
    def _get_litellm_supported_anthropic_messages_kwargs() -> frozenset[str]:
        """
        Get the litellm supported Anthropic /v1/messages kwargs
        """
        return frozenset(AnthropicMessagesRequest.__annotations__.keys())

    @staticmethod
    def _get_exclude_kwargs() -> set[str]:
        """
        Get the kwargs to exclude from the cache key
        """
        return set(["metadata", "litellm_metadata"])


ModelParamHelper.relevant_logging_args = frozenset(ModelParamHelper.get_relevant_args_to_use_for_logging())
ModelParamHelper._relevant_logging_args = ModelParamHelper.relevant_logging_args
