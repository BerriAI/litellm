"""
Azure Anthropic transformation config - extends AnthropicConfig with Azure authentication
"""

from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.chat.transformation import AnthropicConfig, admitted_extra_body, request_extra_body
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.azure.common_utils import BaseAzureLLM
from litellm.types.llms.openai import AllMessageValues
from litellm.types.generic_litellm_params import GenericLiteLLMParams

_PARAMS_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def azure_anthropic_messages_url(api_base: str) -> str:
    base: Final = api_base.rstrip("/")
    if base.endswith("/v1/messages"):
        return base
    path_start: Final = base.find("/", base.find("://") + len("://")) if "://" in base else 0
    anthropic_start: Final = base.find("/anthropic", path_start) if path_start >= 0 else -1
    anthropic_root: Final = base[:anthropic_start] if anthropic_start >= 0 else base
    return join_api_base(anthropic_root, "anthropic/v1/messages")


def _promote_extra_body_to_optional_params(
    optional_params: dict[str, object], drop_params: object
) -> AnthropicError | None:
    """Promote anthropic-native passthrough keys out of ``extra_body``.

    ``azure_ai`` is an OpenAI-compatible provider, so non-OpenAI kwargs like
    ``output_config`` get auto-routed into ``extra_body`` by
    ``add_provider_specific_params_to_optional_params``. For the Azure→Anthropic
    route those keys must reach the request body and be validated, so promote
    them. The caller's values overwrite mapped top-level duplicates, matching
    the native ``anthropic`` provider, and like it never replace the model,
    messages, system prompt, tools, or stream flag litellm builds, or raise its max_tokens.
    A ``system`` kwarg lands in ``extra_body`` the same way, so it is promoted as the
    request field the native provider takes, which a system message still replaces.
    """
    params: Final = _PARAMS_ADAPTER.validate_python(optional_params)
    extra_body: Final = request_extra_body(params.get("extra_body"))
    if isinstance(extra_body, AnthropicError):
        return extra_body
    if not extra_body:
        return None
    admitted: Final = admitted_extra_body(
        {key: value for key, value in extra_body.items() if key != "system"},
        params,
        drops_unsupported_params(drop_params),
    )
    if isinstance(admitted, AnthropicError):
        return admitted
    optional_params.update({**{key: value for key, value in extra_body.items() if key == "system"}, **admitted})
    optional_params.pop("extra_body", None)
    return None


class AzureAnthropicConfig(AnthropicConfig):
    """
    Azure Anthropic configuration that extends AnthropicConfig.
    The only difference is authentication - Azure uses api-key header or Azure AD token
    instead of x-api-key header.
    """

    @property
    def custom_llm_provider(self) -> str | None:
        return "azure_ai"

    def should_strip_billing_metadata(self) -> bool:
        return True

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict | GenericLiteLLMParams,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        """
        Validate environment and set up Azure authentication headers.
        Azure supports:
        1. API key via 'api-key' header
        2. Azure AD token via 'Authorization: Bearer <token>' header
        """
        # Convert dict to GenericLiteLLMParams if needed
        if isinstance(litellm_params, dict):
            # Ensure api_key is included if provided
            if api_key and not litellm_params.get("api_key"):
                litellm_params = {**litellm_params, "api_key": api_key}
            litellm_params_obj = GenericLiteLLMParams(**litellm_params)
        else:
            litellm_params_obj = litellm_params or GenericLiteLLMParams()
            # Set api_key if provided and not already set
            if api_key and not litellm_params_obj.api_key:
                litellm_params_obj.api_key = api_key

        promotion_error: Final = _promote_extra_body_to_optional_params(optional_params, litellm_params_obj.drop_params)
        if promotion_error is not None:
            raise promotion_error

        # Use Azure authentication logic
        headers = BaseAzureLLM.base_validate_azure_environment(
            headers=headers, litellm_params=litellm_params_obj, prefer_deployment_entra=True
        )

        # Get tools and other anthropic-specific setup
        tools: Final = optional_params.get("tools")
        prompt_caching_set: Final = self.is_cache_control_set(messages=messages)
        computer_tool_used: Final = self.is_computer_tool_used(tools=tools)
        mcp_server_used: Final = self.is_mcp_server_used(mcp_servers=optional_params.get("mcp_servers"))
        pdf_used: Final = self.is_pdf_used(messages=messages)
        file_id_used: Final = self.is_file_id_used(messages=messages)
        user_anthropic_beta_headers: Final = self._get_user_anthropic_beta_headers(
            anthropic_beta_header=headers.get("anthropic-beta")
        )

        # Get anthropic headers (but we'll replace x-api-key with Azure auth)
        anthropic_headers: Final[dict[str, str]] = self.get_anthropic_headers(
            computer_tool_used=computer_tool_used,
            prompt_caching_set=prompt_caching_set,
            pdf_used=pdf_used,
            api_key=api_key or "",  # Azure auth is already in headers
            file_id_used=file_id_used,
            is_vertex_request=optional_params.get("is_vertex_request", False) is True,
            user_anthropic_beta_headers=user_anthropic_beta_headers,
            mcp_server_used=mcp_server_used,
            thinking=optional_params.get("thinking"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # optional_params is the base config's bare dict
        )
        # Merge headers - Azure auth (api-key or Authorization) takes precedence
        merged_beta_header: Final = {k: v for k, v in anthropic_headers.items() if k == "anthropic-beta"}
        headers = {**anthropic_headers, **headers, **merged_beta_header}

        # Ensure anthropic-version header is set
        if "anthropic-version" not in headers:
            headers["anthropic-version"] = "2023-06-01"

        return headers

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        """
        Transform request using parent AnthropicConfig, then remove unsupported params.
        Azure Anthropic doesn't support extra_body, max_retries, or stream_options parameters.
        """
        promotion_error: Final = _promote_extra_body_to_optional_params(
            optional_params, _PARAMS_ADAPTER.validate_python(litellm_params).get("drop_params")
        )
        if promotion_error is not None:
            raise promotion_error

        data: Final[dict[str, object]] = super().transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

        # Remove unsupported parameters for Azure AI Anthropic
        data.pop("extra_body", None)
        data.pop("max_retries", None)
        data.pop("stream_options", None)

        return data
