"""HTTP client for making requests to the LiteLLM proxy server."""

from collections.abc import Mapping
from enum import Enum
from typing import Final

import requests
from pydantic import TypeAdapter
from typing_extensions import TypedDict, Unpack

_DECODED_JSON: Final = TypeAdapter(object)


class _RequestOptions(TypedDict, total=False, extra_items=object):
    pass


class _Timeout(Enum):
    CLIENT_DEFAULT = "client_default"


class HTTPClient:
    """HTTP client for making requests to the LiteLLM proxy server."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: int = 30):
        """Initialize the HTTP client.

        Args:
            base_url: Base URL of the LiteLLM proxy server
            api_key: Optional API key for authentication
            timeout: Request timeout in seconds (default: 30)
        """
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    def request(
        self,
        method: str,
        uri: str,
        *,
        data: Mapping[str, object] | list | bytes | None = None,
        json: object = None,
        headers: dict[str, str] | None = None,
        timeout: float | tuple[float | None, float | None] | None | _Timeout = _Timeout.CLIENT_DEFAULT,
        **kwargs: Unpack[_RequestOptions],
    ) -> object:
        """Make an HTTP request to the LiteLLM proxy server.

        This method is used to make generic requests to the LiteLLM proxy
        server, when there is not a specific client or method for the request.

        Args:
            method: HTTP method (GET, POST, PUT, DELETE, etc.)
            uri: URI path (will be appended to base_url) (e.g., "/credentials")
            data: (optional) Dictionary, list of tuples, bytes, or file-like
                object to send in the body of the request.
            json: (optional) A JSON serializable Python object to send in the body
                of the request.
            headers: (optional) Dictionary of HTTP headers to send with the request.
            timeout: (optional) Timeout in seconds for this request only, instead of
                the client's timeout. None waits without a limit.
            **kwargs: Additional keyword arguments to pass to the request.

        Returns:
            Parsed JSON response from the server, or None for an empty successful response

        Raises:
            requests.exceptions.RequestException: If the request fails
            ValueError: If the response is not valid JSON

        Example:
            >>> client.http.request("POST", "/health/test_connection", json={
                "litellm_params": {
                    "model": "gpt-4",
                    "custom_llm_provider": "azure_ai",
                    "litellm_credential_name": None,
                    "api_key": "6xxxxxxx",
                    "api_base": "https://litellm8397336933.openai.azure.com/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21",
                },
                "mode": "chat",
            })
            {'status': 'error',
             'result': {'model': 'gpt-4',
             'custom_llm_provider': 'azure_ai',
             'litellm_credential_name': None,
             ...
        """
        # Build complete URL
        url: Final = f"{self._base_url}/{uri.lstrip('/')}"

        # Prepare headers
        request_headers: Final[dict[str, str]] = {}
        if headers:
            request_headers.update(headers)
        if self._api_key:
            request_headers["Authorization"] = f"Bearer {self._api_key}"

        response: Final = requests.request(
            method=method,
            url=url,
            data=data,
            json=json,
            headers=request_headers,
            timeout=self._timeout if timeout is _Timeout.CLIENT_DEFAULT else timeout,
            **kwargs,
        )

        # Raise for HTTP errors
        response.raise_for_status()

        if 200 <= response.status_code < 300 and not response.content:
            return None

        # Parse and return JSON response
        return _DECODED_JSON.validate_python(response.json())
