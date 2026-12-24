from collections.abc import Sequence
from typing import Final

import litellm
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.common_utils import normalize_cache_control_in_anthropic_payload
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.openai_like.json_loader import SimpleProviderConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

DEFAULT_ANTHROPIC_API_VERSION: Final = "2023-06-01"


class OpenAILikeAnthropicMessagesConfig(AnthropicMessagesConfig):
    """
    Forwards Anthropic /v1/messages requests to an OpenAI-compatible server that
    also natively exposes the Anthropic Messages API, with no translation.

    Opted into per deployment via ``model_info.supported_endpoints`` containing
    ``"/v1/messages"``. The inbound Anthropic payload (system, cache_control,
    thinking, tools, ...) is forwarded essentially unchanged to
    ``{api_base}/v1/messages``, so Anthropic-only features that the
    Anthropic->OpenAI translation would otherwise drop are preserved. The one
    exception is ``cache_control``, whose Anthropic-only extensions (``ttl``)
    are stripped unless the deployment opts in with
    ``model_info.cache_control_ttl: true``. Response parsing and streaming are
    inherited from the native Anthropic config.
    """

    def __init__(self, cache_control_ttl: bool = False, *, thinking_capabilities: frozenset[str] = frozenset()) -> None:
        super().__init__()
        self._cache_control_ttl: Final = cache_control_ttl
        self._thinking_capabilities: Final = thinking_capabilities

    @property
    def _deployment_thinking_capabilities(self) -> frozenset[str]:
        return self._thinking_capabilities

    def is_native_messages_route(self) -> bool:
        return False

    def supports_message_threads(self) -> bool:
        return False

    def hoists_wrapped_defer_loading(self, model: str) -> bool:
        return False

    def validate_anthropic_messages_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: Sequence[object],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, str], str | None]:
        present: Final = {key.lower() for key in headers}
        needs_auth: Final = bool(api_key) and "authorization" not in present and "x-api-key" not in present
        defaults: Final[dict[str, str]] = {
            **({"authorization": f"Bearer {api_key}"} if needs_auth else {}),
            **({"anthropic-version": DEFAULT_ANTHROPIC_API_VERSION} if "anthropic-version" not in present else {}),
            **({"content-type": "application/json"} if "content-type" not in present else {}),
        }
        combined: Final = {**headers, **defaults}
        normalized: Final = {
            ("anthropic-beta" if key.lower() == "anthropic-beta" else key): value for key, value in combined.items()
        }
        merged: Final = self._update_headers_with_anthropic_beta(
            headers=normalized,
            optional_params=optional_params,
            messages=messages,
            beta_map_provider=LlmProviders.OPENAI_LIKE.value,
            drop_params=litellm_params.get("drop_params") is True,  # pyright: ignore[reportUnknownMemberType]  # the litellm params arrive as a bare dict
        )
        return merged, api_base

    def should_filter_anthropic_beta_headers(self) -> bool:
        return False

    def supports_cache_control_ttl(self) -> bool:
        return self._cache_control_ttl

    def transform_anthropic_messages_request(
        self,
        model: str,
        messages: list[dict[str, object]],  # mutable-ok: matches dict-typed base signature
        anthropic_messages_optional_request_params: dict[str, object],  # mutable-ok: matches dict-typed base signature
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],  # mutable-ok: matches dict-typed base signature
    ) -> dict[str, object]:  # mutable-ok: matches dict-typed base signature
        """
        Anthropic ignores prompt-caching hints it cannot honor, but strict
        non-Anthropic implementations of the Messages API 400 the whole request
        on Anthropic-only ``cache_control`` extensions (``cache_control.ttl: 1h
        is not supported``), so unless the provider declares ttl support the
        hints are reduced to their portable ``{"type": ...}`` core.

        The deployment speaks the Messages API natively, so caller-supplied
        ``thinking``/``output_config``/``temperature`` are forwarded verbatim:
        the base capability checks resolve the provider as "anthropic" and
        would otherwise strip modern fields (e.g. adaptive thinking) from a
        model the cost map does not know (see #40890). Pop them before the
        base transform so no drop warning fires, restore afterwards.
        """
        params: Final[dict[str, object]] = anthropic_messages_optional_request_params  # mutable-ok: popped below
        stashed: Final[dict[str, object]] = {}  # mutable-ok: filled key-by-key, then restored onto the request
        for _key in ("thinking", "output_config", "temperature"):
            if _key in params:
                stashed[_key] = params.pop(_key)
        request: Final[dict[str, object]] = super().transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the shared base returns a bare dict  # mutable-ok: stash restored into it before returning
            model=model,
            messages=messages,
            anthropic_messages_optional_request_params=params,
            litellm_params=litellm_params,
            headers=headers,
        )
        if self.supports_cache_control_ttl():
            request.update(stashed)
            return request
        normalized: Final = normalize_cache_control_in_anthropic_payload(request)
        normalized.update(stashed)
        return normalized

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        if not api_base:
            raise ValueError("api_base is required to forward Anthropic /v1/messages to a native endpoint")
        base = api_base.rstrip("/")
        if base.endswith("/v1/messages"):
            return base
        base = base.removesuffix("/v1")
        return join_api_base(base, "v1/messages")


class JSONProviderAnthropicMessagesConfig(OpenAILikeAnthropicMessagesConfig):
    """
    Provider-level native Anthropic Messages passthrough for JSON-configured
    OpenAI-compatible providers whose ``supported_endpoints`` in providers.json
    includes ``"/v1/messages"``. Resolves the api key and api base from the
    provider's configured env vars, then forwards the Anthropic payload
    untranslated like ``OpenAILikeAnthropicMessagesConfig``.
    """

    def __init__(self, provider: SimpleProviderConfig):
        super().__init__(cache_control_ttl=bool(provider.constraints.get("cache_control_ttl")))
        self._provider = provider

    @property
    def custom_llm_provider(self) -> str | None:
        return self._provider.slug

    def should_strip_billing_metadata(self) -> bool:
        return True

    def supports_safeguards(self) -> bool:
        return False

    def _resolve_api_key(self, api_key: str | None) -> str | None:
        return api_key or self._provider.api_key_from(get_secret_str) or litellm.api_key

    def _resolve_api_base(self, api_base: str | None, model: str) -> str:
        env_api_base: Final = get_secret_str(self._provider.api_base_env) if self._provider.api_base_env else None
        return api_base or env_api_base or self._provider.default_base_url(model)

    def validate_anthropic_messages_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: Sequence[object],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, str], str | None]:
        return super().validate_anthropic_messages_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=self._resolve_api_key(api_key),
            api_base=api_base,
        )

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        return super().get_complete_url(
            api_base=self._resolve_api_base(api_base, model),
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
            stream=stream,
        )
