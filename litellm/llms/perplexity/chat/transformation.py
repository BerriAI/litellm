"""
Translate from OpenAI's `/v1/chat/completions` to Perplexity's `/v1/chat/completions`
"""

from collections.abc import Coroutine, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, overload

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import iter_items
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    fill_empty_content_on_reasoning_only_assistant_messages,
)
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.llms.perplexity.responses.transformation import is_perplexity_agent_api_model
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAnnotation,
    ChatCompletionAnnotationURLCitation,
    ChatCompletionAssistantMessage,
    ChatCompletionTextObject,
)
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage
from litellm.utils import (
    ModelInfoLookupMiss,
    declared_value_factory,
    is_explicitly_disabled_factory,
    lookup_catalog_model_info,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

_PERPLEXITY_ATTRIBUTION_HEADERS: Final[Mapping[str, str]] = MappingProxyType({"X-Pplx-Integration": "litellm"})
_JSON_OBJECT: Final = TypeAdapter(dict[str, object], config=ConfigDict(strict=True, hide_input_in_errors=True))
_BASE_PARAMS: Final = (
    "frequency_penalty",
    "max_tokens",
    "max_completion_tokens",
    "presence_penalty",
    "response_format",
    "stream",
    "temperature",
    "top_p",
    "max_retries",
    "extra_headers",
)
_TOOL_PARAMS: Final = ("tools", "tool_choice", "parallel_tool_calls")


def _capability_model(model: str) -> str:
    """The capability helpers strip one `perplexity/` before their lookup, which also eats the start of Perplexity's
    own ids (`perplexity/glm-5.3`). When routing matched the row only under `perplexity/<model>`, hand the helpers
    that id so their strip lands back on the one routing resolved."""
    qualified: Final = f"perplexity/{model}"
    routed: Final = lookup_catalog_model_info(model, "perplexity")
    if isinstance(routed, ModelInfoLookupMiss):
        return model
    return qualified if routed.get("key") == qualified else model


def _accepts_tools(model: str, provider: str | None, is_agent_api_model: bool) -> bool:
    """Every Agent API model takes function tools, so a `mode: responses` row that leaves the flag unset, or an
    Agent API id with no declared mode, defaults to yes. An explicit `supports_function_calling: false` still
    wins, and Sonar chat rows stay off."""
    if litellm.supports_function_calling(model, provider):
        return True
    mode: Final = declared_value_factory(model, provider, "mode")
    return (mode == "responses" or (is_agent_api_model and mode is None)) and not is_explicitly_disabled_factory(
        model, provider, "supports_function_calling"
    )


def _with_empty_content_as_text_part(message: AllMessageValues) -> AllMessageValues:
    """Perplexity rejects an assistant message whose content is "" but accepts one empty text part"""
    if message["role"] != "assistant" or message.get("content") != "":
        return message
    text_part: Final[ChatCompletionTextObject] = {"type": "text", "text": ""}
    accepted: Final[ChatCompletionAssistantMessage] = {**message, "content": [text_part]}
    return accepted


class _StreamedSearchSources(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    citations: tuple[str, ...] | None = None
    search_results: tuple[Mapping[str, object], ...] | None = None


def _streamed_search_sources(chunk: object) -> _StreamedSearchSources:
    try:
        return _StreamedSearchSources.model_validate(chunk)
    except ValidationError:
        return _StreamedSearchSources()


class PerplexityChatConfig(OpenAIGPTConfig):
    @property
    def custom_llm_provider(self) -> str | None:
        return "perplexity"

    def get_attribution_headers(self) -> Mapping[str, str]:
        return _PERPLEXITY_ATTRIBUTION_HEADERS

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        api_base = api_base or get_secret_str("PERPLEXITY_API_BASE") or "https://api.perplexity.ai"
        dynamic_api_key = api_key or get_secret_str("PERPLEXITYAI_API_KEY") or get_secret_str("PERPLEXITY_API_KEY")
        return api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: overrides the parent signature
        model: str,
        is_async: Literal[True],
    ) -> Coroutine[object, object, list[AllMessageValues]]: ...  # mutable-ok: overrides the parent signature

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: overrides the parent signature
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]: ...  # mutable-ok: overrides the parent signature

    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: overrides the parent signature
        model: str,
        is_async: bool = False,
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:  # mutable-ok: parent signature
        accepted_messages: Final = [
            _with_empty_content_as_text_part(message)
            for message in fill_empty_content_on_reasoning_only_assistant_messages(messages)
        ]
        if is_async:
            return super()._transform_messages(accepted_messages, model, is_async=True)
        return super()._transform_messages(accepted_messages, model, is_async=False)

    def get_supported_openai_params(self, model: str) -> list[str]:
        """Ref: https://docs.perplexity.ai/api-reference/chat-completions"""
        provider: Final = self.custom_llm_provider
        capability_model: Final = _capability_model(model)
        return [
            *_BASE_PARAMS,
            *(("reasoning_effort",) if litellm.supports_reasoning(capability_model, provider) else ()),
            *(("web_search_options",) if litellm.supports_web_search(capability_model, provider) else ()),
            *(_TOOL_PARAMS if _accepts_tools(capability_model, provider, is_perplexity_agent_api_model(model)) else ()),
        ]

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
        # Call the parent transform_response first to handle the standard transformation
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

        # Extract and enhance usage with Perplexity-specific fields
        try:
            raw_response_json: Final = _JSON_OBJECT.validate_python(raw_response.json())
            self._enhance_usage_with_perplexity_fields(model_response, raw_response_json)
            self._add_citations_as_annotations(model_response, raw_response_json)
        except Exception as e:
            verbose_logger.debug("Error extracting Perplexity-specific usage fields: %s", e)

        return model_response

    def apply_assembled_streaming_response_metadata(self, response: ModelResponse, chunks: Sequence[object]) -> None:
        sources: Final = tuple(map(_streamed_search_sources, reversed(chunks)))
        citations: Final = next((source.citations for source in sources if source.citations), ())
        search_results: Final = next((source.search_results for source in sources if source.search_results), ())
        fields: Final = (
            ("citations", list(citations)),
            ("search_results", [dict(result) for result in search_results]),
        )
        for field_name, value in fields:
            if value:
                setattr(response, field_name, value)

    def _enhance_usage_with_perplexity_fields(self, model_response: ModelResponse, raw_response_json: dict) -> None:
        """
        Extract citation tokens and search queries from Perplexity API response
        and add them to the usage object using standard LiteLLM fields.
        """
        if not hasattr(model_response, "usage") or model_response.usage is None:
            # Create a usage object if it doesn't exist (when usage was None)
            model_response.usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

        usage: Final = model_response.usage

        # Extract citation tokens count
        citations: Final = raw_response_json.get("citations", [])
        citation_tokens = 0
        if citations:
            # Count total characters in citations as a proxy for citation tokens
            # This is an estimation - in practice, you might want to use proper tokenization
            total_citation_chars: Final = sum(len(str(citation)) for citation in citations if citation)
            # Rough estimation: ~4 characters per token (OpenAI's general rule)
            if total_citation_chars > 0:
                citation_tokens = max(1, total_citation_chars // 4)

        # Extract search queries count from usage or response metadata
        # Perplexity might include this in the usage object or as separate metadata
        perplexity_usage: Final = raw_response_json.get("usage", {})

        # Try to extract search queries from usage field first, then root level
        num_search_queries = perplexity_usage.get("num_search_queries")
        if num_search_queries is None:
            num_search_queries = raw_response_json.get("num_search_queries")
        if num_search_queries is None:
            num_search_queries = perplexity_usage.get("search_queries")
        if num_search_queries is None:
            num_search_queries = raw_response_json.get("search_queries")

        # Create or update prompt_tokens_details to include web search requests and citation tokens
        if citation_tokens > 0 or (num_search_queries is not None and num_search_queries > 0):
            if usage.prompt_tokens_details is None:
                usage.prompt_tokens_details = PromptTokensDetailsWrapper()

            # Store citation tokens count for cost calculation
            if citation_tokens > 0:
                setattr(usage, "citation_tokens", citation_tokens)

            # Store search queries count in the standard web_search_requests field
            if num_search_queries is not None and num_search_queries > 0:
                usage.prompt_tokens_details.web_search_requests = num_search_queries

    def _add_citations_as_annotations(
        self, model_response: ModelResponse, raw_response_json: Mapping[str, object]
    ) -> None:
        """
        Extract citations and search_results from Perplexity API response
        and add them as ChatCompletionAnnotation objects to the message.
        """
        if not model_response.choices:
            return

        # Get the first choice (assuming single response)
        choice: Final = model_response.choices[0]
        if not hasattr(choice, "message") or choice.message is None:
            return

        message: Final = choice.message
        annotations: Final[list[ChatCompletionAnnotation]] = []

        # Extract citations from the response
        citations: Final = raw_response_json.get("citations", [])
        search_results: Final = raw_response_json.get("search_results", [])

        # Create a mapping of URLs to search result titles
        url_to_title: Final = {}
        for result in iter_items(search_results):
            if isinstance(result, dict) and "url" in result and "title" in result:
                url_to_title[result["url"]] = result["title"]

        # Get the message content to find citation positions
        content: Final = getattr(message, "content", "")
        if not content:
            return

        # Find all citation markers like [1], [2], [3], [4] in the text
        import re

        citation_pattern: Final = r"\[(\d+)\]"
        citation_matches: Final = list(re.finditer(citation_pattern, content))

        # Create a mapping of citation numbers to URLs
        citation_number_to_url: Final[dict[int, str]] = {}
        for i, citation in enumerate(iter_items(citations)):
            if isinstance(citation, str):
                citation_number_to_url[i + 1] = citation  # 1-indexed

        # Create annotations for each citation match found in the text
        for match in citation_matches:
            citation_number = int(match.group(1))
            if citation_number in citation_number_to_url:
                url = citation_number_to_url[citation_number]
                title = url_to_title.get(url, "")

                # Create the URL citation annotation with actual text positions
                url_citation: ChatCompletionAnnotationURLCitation = {
                    "url": url,
                    "title": title,
                    "start_index": match.start(),
                    "end_index": match.end(),
                }

                annotation: ChatCompletionAnnotation = {
                    "type": "url_citation",
                    "url_citation": url_citation,
                }

                annotations.append(annotation)

        # Add annotations to the message if we have any
        if annotations:
            if not hasattr(message, "annotations") or message.annotations is None:
                message.annotations = []
            message.annotations.extend(annotations)

        # Also add the raw citations and search_results as attributes for backward compatibility
        if citations:
            setattr(model_response, "citations", citations)
        if search_results:
            setattr(model_response, "search_results", search_results)
