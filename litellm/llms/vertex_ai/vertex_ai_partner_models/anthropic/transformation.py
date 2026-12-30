# What is this?
## Handler file for calling claude-3 on vertex ai
import base64
import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.anthropic_beta_headers_manager import get_header_only_betas
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.hidden_params import get_or_create_hidden_params
from litellm.litellm_core_utils.prompt_templates.image_handling import RemoteMedia, inline_remote_image_urls
from litellm.litellm_core_utils.tool_fields import drop_policy
from litellm.llms.base_llm.chat.transformation import LiteLLMLoggingObj
from litellm.llms.vertex_ai.request_labels import (
    VERTEX_LABELS_HEADER,
    is_vertex_labels_header,
    string_labels,
    vertex_partner_labels_header,
    vertex_partner_metadata_labels,
    vertex_request_label_fields,
)
from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

from ....anthropic.chat.transformation import AnthropicConfig
from ....anthropic.common_utils import AnthropicError, requires_native_compaction_beta
from .output_params_utils import sanitize_vertex_anthropic_output_params

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

_NON_DEFAULT_PARAMS: Final = TypeAdapter(Mapping[str, object])


def _vertex_labels_header(labels: Mapping[str, str], header_names: Mapping[str, object]) -> str | None:
    if not labels or any(map(is_vertex_labels_header, header_names)):
        return None
    return base64.b64encode(json.dumps(dict(labels)).encode()).decode()


_BETA_VALUE: Final[TypeAdapter[str | tuple[str, ...] | None]] = TypeAdapter(str | tuple[str, ...] | None)

_REQUEST_MESSAGES: Final = TypeAdapter(Sequence[object])


def _beta_names(value: object) -> frozenset[str] | None:
    try:
        parsed: Final = _BETA_VALUE.validate_python(value)
    except ValidationError:
        return None
    names: Final = parsed.split(",") if isinstance(parsed, str) else parsed or ()
    return frozenset(name.strip() for name in names if name.strip())


def _client_betas(value: object, field: str, drop_params: bool) -> frozenset[str]:
    names: Final = _beta_names(value)
    if names is not None:
        return names
    if drop_params:
        return frozenset()
    raise AnthropicError(
        status_code=400,
        message=f"{field} must be a string or a list of strings, got {type(value).__name__}",
    )


class VertexAIError(Exception):
    def __init__(self, status_code: int, message: object):
        self.status_code = status_code
        self.message = message
        self.request = httpx.Request(method="POST", url=" https://cloud.google.com/vertex-ai/")
        self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(self.message)  # Call the base class constructor with the parameters it needs


_FIELDS_VERTEX_CACHES_AFTER_THE_PREFIX: Final = ("messages", "resumption")


def _with_messages_last(
    data: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: the base transform returns a dict
    """Google-managed Vertex misses the prompt cache unless ``messages`` follows the other fields and ``resumption``
    follows ``messages``."""
    return {
        **{key: value for key, value in data.items() if key not in _FIELDS_VERTEX_CACHES_AFTER_THE_PREFIX},
        **{key: data[key] for key in _FIELDS_VERTEX_CACHES_AFTER_THE_PREFIX if key in data},
    }


class VertexAIAnthropicConfig(AnthropicConfig):
    """
    Reference:https://docs.anthropic.com/claude/reference/messages_post

    Note that the API for Claude on Vertex differs from the Anthropic API documentation in the following ways:

    - `model` is not a valid parameter. The model is instead specified in the Google Cloud endpoint URL.
    - `anthropic_version` is a required parameter and must be set to "vertex-2023-10-16".

    The class `VertexAIAnthropicConfig` provides configuration for the VertexAI's Anthropic API interface. Below are the parameters:

    - `max_tokens` Required (integer) max tokens,
    - `anthropic_version` Required (string) version of anthropic for bedrock - e.g. "bedrock-2023-05-31"
    - `system` Optional (string) the system prompt, conversion from openai format to this is handled in factory.py
    - `temperature` Optional (float) The amount of randomness injected into the response
    - `top_p` Optional (float) Use nucleus sampling.
    - `top_k` Optional (int) Only sample from the top K options for each subsequent token
    - `stop_sequences` Optional (List[str]) Custom text sequences that cause the model to stop generating

    Note: Please make sure to modify the default parameters as required for your use case.
    """

    @property
    def custom_llm_provider(self) -> str | None:
        return "vertex_ai"

    def should_strip_billing_metadata(self) -> bool:
        """Vertex AI hashes Claude Code's billing block into the cached prompt prefix, so a new
        conversation would rewrite the cache instead of reading it."""
        return True

    def inlines_remote_media(self, media: RemoteMedia) -> bool:
        return inline_remote_image_urls(media)

    def _add_context_management_beta_headers(self, beta_set: set[str], context_management: dict) -> None:
        """
        Add context_management beta headers to the beta_set.

        - If any edit has type "compact_20260112", add compact-2026-01-12 header
        - For all other edits, add context-management-2025-06-27 header

        Args:
            beta_set: Set of beta headers to modify in-place
            context_management: The context_management dict from optional_params
        """
        from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES

        edits: Final = context_management.get("edits", [])
        has_compact = False
        has_other = False

        for edit in edits:
            edit_type = edit.get("type", "")
            if edit_type == "compact_20260112":
                has_compact = True
            else:
                has_other = True

        # Add compact header if any compact edits exist
        if has_compact:
            beta_set.add(ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value)

        # Add context management header if any other edits exist
        if has_other:
            beta_set.add(ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value)

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict:
        params: Final = _NON_DEFAULT_PARAMS.validate_python(optional_params)
        outbound_headers: Final = _NON_DEFAULT_PARAMS.validate_python(headers)
        typed_litellm_params: Final = _NON_DEFAULT_PARAMS.validate_python(litellm_params)
        explicit_labels: Final = dict(string_labels(params.get("labels")))
        allowed_fields: Final = vertex_request_label_fields()
        metadata_labels: Final[Mapping[str, str]] = (
            {}
            if explicit_labels or "labels" in drop_policy(typed_litellm_params).additional_drop_params
            else vertex_partner_metadata_labels(typed_litellm_params, allowed_fields)
        )
        labels_header, replaced_headers = (
            (
                vertex_partner_labels_header(
                    allowed_fields, explicit_labels, outbound_headers, typed_litellm_params, metadata_labels
                ),
                tuple(filter(is_vertex_labels_header, outbound_headers)),
            )
            if allowed_fields
            else (_vertex_labels_header(explicit_labels, outbound_headers), ())
        )
        if "labels" in params:
            del optional_params["labels"]  # rebind-ok: labels travel in the X-Vertex-AI-Labels header, not the body
        for name in replaced_headers:
            del headers[name]  # rebind-ok: the resolved identity labels replace a caller-set labels header
        if labels_header is not None:
            headers[VERTEX_LABELS_HEADER] = labels_header  # rebind-ok: outbound headers are returned by mutation
        data: Final = super().transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        data.pop("model", None)  # vertex anthropic doesn't accept 'model' parameter

        sanitize_vertex_anthropic_output_params(
            data,
            model,
            accepts_effort="output_config" in data and self.effort_accepted_after_transform(model, litellm_params),
        )

        tools: Final = optional_params.get("tools")
        tool_search_used: Final = self.is_tool_search_used(tools)
        auto_betas: Final = self.get_anthropic_beta_list(
            model=model,
            optional_params=optional_params,
            computer_tool_used=self.is_computer_tool_used(tools),
            prompt_caching_set=self.is_cache_control_set(messages),
            file_id_used=self.is_file_id_used(messages),
            mcp_server_used=self.is_mcp_server_used(optional_params.get("mcp_servers")),
            custom_llm_provider="vertex_ai",
            thinking=optional_params.get("thinking"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # optional_params is the base config's bare dict
        )

        beta_set: Final = set(auto_betas)
        if tool_search_used:
            beta_set.add("tool-search-tool-2025-10-19")  # Vertex requires this header for tool search

        # Add context_management beta headers (compact and/or context-management)
        context_management: Final = optional_params.get("context_management")
        if context_management:
            self._add_context_management_beta_headers(beta_set, context_management)

        request_params: Final = _NON_DEFAULT_PARAMS.validate_python(optional_params)
        compaction_betas: Final = (
            frozenset({ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_09_04.value})
            if requires_native_compaction_beta(
                "vertex_ai", request_params, _REQUEST_MESSAGES.validate_python(data["messages"])
            )
            else frozenset[str]()
        )
        drop_params: Final = drops_unsupported_params(litellm_params.get("drop_params"))
        extra_headers: Final = _NON_DEFAULT_PARAMS.validate_python(request_params.get("extra_headers") or {})
        data.pop("extra_headers", None)
        injected_betas: Final = frozenset(beta_set) | _client_betas(
            extra_headers.get("anthropic-beta"), "The anthropic-beta header", drop_params
        )
        client_body_betas: Final = _client_betas(
            _NON_DEFAULT_PARAMS.validate_python(data).get("anthropic_beta"), "anthropic_beta", drop_params
        )

        requested_betas: Final = injected_betas | client_body_betas
        header_only_betas: Final = get_header_only_betas("vertex_ai") if requested_betas else frozenset[str]()
        body_betas: Final = requested_betas - header_only_betas
        if body_betas:
            data["anthropic_beta"] = sorted(body_betas)
        elif "anthropic_beta" in data:
            del data["anthropic_beta"]
        header_betas: Final = (
            injected_betas
            | compaction_betas
            | (client_body_betas & header_only_betas)
            | _client_betas(
                _NON_DEFAULT_PARAMS.validate_python(headers).get("anthropic-beta"),
                "The anthropic-beta header",
                drop_params,
            )
        )
        if header_betas:
            headers["anthropic-beta"] = ",".join(sorted(header_betas))

        return _with_messages_last(data)  # pyright: ignore[reportUnknownArgumentType]  # data is the base transform's bare dict

    def uses_native_structured_output(self, model: str) -> bool:
        from litellm.llms.anthropic.common_utils import AnthropicModelInfo

        return (
            AnthropicModelInfo._get_provider_resolved_capability(
                model, "supports_native_structured_output", "vertex_ai"
            )
            is True
        )

    def forwards_strict_tools(self, model: str) -> bool:
        return self.uses_native_structured_output(model)

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict:
        from litellm.llms.anthropic.common_utils import AnthropicModelInfo

        mapped_params: Final = super().map_openai_params(
            non_default_params={
                **non_default_params,
                **self._tools_param_with_openai_tool_search_mapped(
                    _NON_DEFAULT_PARAMS.validate_python(non_default_params), model, drop_params
                ),
            },
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
        )

        AnthropicModelInfo.translate_legacy_thinking_for_adaptive_model(
            model=model, optional_params=mapped_params, custom_llm_provider="vertex_ai", drop_params=drop_params
        )

        return mapped_params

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
        response: Final = super().transform_response(
            model,
            raw_response,
            model_response,
            logging_obj,
            request_data,
            messages,
            optional_params,
            litellm_params,
            encoding,
            api_key,
            json_mode,
        )
        response.model = model
        get_or_create_hidden_params(response)["custom_llm_provider"] = self.custom_llm_provider

        return response

    @classmethod
    def is_supported_model(cls, model: str, custom_llm_provider: str) -> bool:
        """
        Check if the model is supported by the VertexAI Anthropic API.
        """
        if custom_llm_provider != "vertex_ai" and custom_llm_provider != "vertex_ai_beta":
            return False
        if "claude" in model.lower() or model in litellm.vertex_anthropic_models:
            return True
        return False
