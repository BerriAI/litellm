"""
Base Search transformation configuration.
"""

import builtins
from typing import TYPE_CHECKING, Any, Final, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import ConfigDict, PrivateAttr

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base import LiteLLMPydanticObjectBase

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


_PERPLEXITY_UNIFIED_PARAMS: Final[frozenset[str]] = frozenset(
    (
        "max_results",
        "search_domain_filter",
        "country",
        "max_tokens_per_page",
    )
)


def _search_host(url: str) -> str:
    return urlsplit(url).netloc.lower()


def _is_trusted_search_api_base(
    caller_api_base: str,
    default_api_base: str | None,
    base_env_var: str | None,
) -> bool:
    candidate: Final = _search_host(caller_api_base)
    if not candidate:
        return False
    trusted: Final = {
        _search_host(base)
        for base in (
            default_api_base,
            get_secret_str(base_env_var) if base_env_var else None,
        )
        if base
    }
    return candidate in trusted


class SearchResult(LiteLLMPydanticObjectBase):
    """Single search result."""

    title: str
    url: str
    snippet: str
    date: str | None = None
    last_updated: str | None = None

    model_config = {"extra": "allow"}


class SearchResponse(LiteLLMPydanticObjectBase):
    """
    Standard Search response format.
    Standardized to Perplexity Search format - other providers should transform to this format.
    """

    results: list[SearchResult]
    object: str = "search"

    model_config = {"extra": "allow"}

    # Define private attributes using PrivateAttr
    _hidden_params: dict[str, builtins.object] = PrivateAttr(default_factory=dict)

    @property
    def hidden_params(self) -> dict[str, builtins.object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, builtins.object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params


class FetchResponse(LiteLLMPydanticObjectBase):  # frozen-ok: logging assigns hidden params after init
    """One page fetched from a provider tool, in the DeepSeek Fetch shape."""

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    title: str
    content: str
    url: str
    object: str = "fetch"

    _hidden_params: dict[str, builtins.object] = PrivateAttr(default_factory=dict)  # mutable-ok: metadata bag

    @property
    def hidden_params(self) -> dict[str, builtins.object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, builtins.object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params


def to_fetch_response(response: SearchResponse) -> FetchResponse:
    """The single page a fetch-shaped search response carried, with an empty page left unbilled."""
    result: Final = response.results[0] if response.results else None
    content: Final = "" if result is None else result.snippet
    title: Final = "" if result is None else result.title
    url: Final = "" if result is None else result.url
    fetched: Final = FetchResponse(title=title, content=content, url=url)
    fetched.hidden_params = {**response.hidden_params, **({} if content.strip() else {"response_cost": 0.0})}
    return fetched


class BaseSearchConfig:
    """
    Base configuration for Search transformations.
    Handles provider-agnostic Search operations.
    """

    def __init__(self) -> None:
        pass

    @staticmethod
    def ui_friendly_name() -> str:
        """
        UI-friendly name for the search provider.
        Override in provider-specific implementations.
        """
        return "Unknown Search Provider"

    def supports_rich_search_input(self) -> bool:
        """
        Whether this provider's search API accepts a natural-language
        objective plus multiple keyword queries in one request.

        Integrations that collect the richer shape (e.g. websearch
        interception) forward ``query`` as a list plus an ``objective``
        optional param to providers that return True; every other provider
        keeps receiving the single query string.
        """
        return False

    def forwarded_litellm_params(self) -> frozenset[str]:
        return frozenset()

    def dashboard_configurable(self) -> bool:
        return True

    def domain_filter_params(self) -> frozenset[str]:
        """
        Request params through which this provider restricts results by domain:
        the unified ``search_domain_filter`` plus any provider-native keys
        (e.g. ``include_domains``) that reach the request through pass-through.

        Integrations that add their own domain filter (e.g. websearch
        interception) leave a request alone when any of these is already set,
        so a filter configured on the search tool is never replaced.
        """
        return frozenset(("search_domain_filter",))

    def max_search_domain_filter_entries(self) -> int | None:
        """
        How many ``search_domain_filter`` entries this provider's request
        applies, or None when it takes the whole list.

        Providers whose API takes a single domain return 1, so callers with
        more domains than that know a forwarded filter would drop the rest.
        """
        return None

    def get_http_method(self) -> Literal["GET", "POST"]:
        """
        Get HTTP method for search requests.
        Override in provider-specific implementations if needed.

        Returns:
            HTTP method ('GET' or 'POST'). Default is 'POST'.
        """
        return "POST"

    @staticmethod
    def get_supported_perplexity_optional_params() -> frozenset[str]:
        """
        Get the set of Perplexity unified search parameters.
        These are the standard parameters that providers should transform from.

        Returns:
            Set of parameter names that are part of the unified spec
        """
        return _PERPLEXITY_UNIFIED_PARAMS

    def _assert_trusted_api_base_for_server_credential(
        self,
        caller_api_base: str | None,
        default_api_base: str | None,
        base_env_var: str | None,
        credential_name: str,
    ) -> None:
        """
        Block sending a server-managed credential to a caller-chosen host.

        A caller-supplied api_base is honored when constructing the request URL, so
        falling back to a server-configured secret while the caller controls the host
        leaks that secret. The provider default and the operator's own api_base
        override are the only trusted destinations for a server-managed credential.
        """
        if not caller_api_base:
            return
        if _is_trusted_search_api_base(caller_api_base, default_api_base, base_env_var):
            return
        raise ValueError(
            f"Refusing to send {credential_name} from the environment to the "
            f"caller-supplied api_base '{caller_api_base}'. Pass an explicit api_key "
            f"when overriding api_base for this search provider."
        )

    def resolve_server_api_key(
        self,
        *,
        caller_api_key: str | None,
        caller_api_base: str | None,
        key_env_vars: tuple[str, ...],
        base_env_var: str | None,
        default_api_base: str | None,
    ) -> str | None:
        """
        Resolve a single-secret search API key, falling back to a server-managed
        secret only when the request targets a trusted host.

        Returns the caller's key when provided, otherwise the first set
        server-managed secret (or None when none is set, for keyless providers).
        """
        if caller_api_key:
            return caller_api_key
        server_key: Final = next(
            (key for key in (get_secret_str(var) for var in key_env_vars) if key),
            None,
        )
        if server_key is None:
            return None
        self._assert_trusted_api_base_for_server_credential(
            caller_api_base, default_api_base, base_env_var, key_env_vars[0]
        )
        return server_key

    def validate_environment(
        self,
        headers: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        """
        Validate environment and return headers.
        Override in provider-specific implementations.
        """
        return headers

    def sign_request(
        self,
        headers: dict[str, str],  # mutable-ok: matches the request header dict every other hook on this base takes
        optional_params: dict[str, object],  # mutable-ok: matches every other hook on this base
        request_data: dict[str, object] | list[dict[str, object]],  # mutable-ok: transform_search_request's body
        api_base: str,
        api_key: str | None = None,
    ) -> tuple[dict[str, str], bytes | None]:  # mutable-ok: the handler passes these headers straight to httpx
        """
        OPTIONAL

        Sign the request. Providers like Bedrock AgentCore need to SigV4-sign
        the request before sending it to the API.

        For all other providers, this is a no-op and we just return the headers.

        Returns:
            Tuple of (headers, signed_json_body). When signed_json_body is not
            None, the handler MUST send it verbatim as the request body —
            re-serializing the payload would invalidate the signature.
        """
        return headers, None

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],
        data: dict[str, object] | list[dict] | None = None,
        **kwargs: object,
    ) -> str:
        """
        Get complete URL for Search endpoint.

        Args:
            api_base: Base URL for the API
            optional_params: Optional parameters for the request
            data: Transformed request body from transform_search_request().
                  Some providers (e.g., Google PSE) use GET requests and need
                  the request body to construct query parameters in the URL.
                  Can be a dict or list of dicts depending on provider.
            **kwargs: Additional keyword arguments

        Returns:
            Complete URL for the search endpoint

        Note:
            Override in provider-specific implementations.
        """
        raise NotImplementedError("get_complete_url must be implemented by provider")

    def transform_search_request(
        self,
        query: str | list[str],
        optional_params: dict[str, object],
        **kwargs: object,
    ) -> dict | list[dict]:
        """
        Transform Search request to provider-specific format.
        Override in provider-specific implementations.

        Args:
            query: Search query (string or list of strings)
            optional_params: Optional parameters for the request

        Returns:
            Dict with request data
        """
        raise NotImplementedError("transform_search_request must be implemented by provider")

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,
    ) -> SearchResponse:
        """
        Transform provider-specific Search response to standard format.
        Override in provider-specific implementations.
        """
        raise NotImplementedError("transform_search_response must be implemented by provider")

    def get_http_error_class(self, error: httpx.HTTPStatusError) -> Exception:
        return self.get_error_class(
            error_message=error.response.text,
            status_code=error.response.status_code,
            headers=dict(error.response.headers),
        )

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict,
    ) -> Exception:
        """Get appropriate error class for the provider."""
        return BaseLLMException(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )
