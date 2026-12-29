from collections.abc import Mapping
from typing import Final

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import ProxyException

CASE_HEADER: Final = "x-response-headers-case"


class ResponseHeadersProbe(CustomLogger):
    """Answers the response headers hook with the headers of the case the caller names in a request header."""

    def __init__(self, headers_by_case: Mapping[str, Mapping[str, object]]) -> None:
        super().__init__()
        self.headers_by_case: Final = headers_by_case

    async def async_pre_call_hook(
        self, user_api_key_dict: object, cache: object, data: Mapping[str, object], call_type: str
    ) -> None:
        request: Final = data.get("proxy_server_request")
        headers: Final = request.get("headers") if isinstance(request, Mapping) else None
        if isinstance(headers, Mapping) and headers.get(CASE_HEADER) == "rejected":
            raise ProxyException(message="rejected by the probe", type="invalid_request_error", param=None, code=400)

    async def async_post_call_response_headers_hook(
        self,
        data: Mapping[str, object],
        user_api_key_dict: object,
        response: object,
        request_headers: Mapping[str, str] | None = None,
    ) -> Mapping[str, object] | None:
        return self.headers_by_case.get((request_headers or {}).get(CASE_HEADER, ""))


first: Final = ResponseHeadersProbe(
    {
        "respelled": {"Retry-After": "20"},
        "integer": {"x-callback-count": 5},
        "browser": {
            "Set-Cookie": "affinity=pod-1",
            "Access-Control-Allow-Origin": "https://app.example.test",
            "X-Frame-Options": "SAMEORIGIN",
        },
        "rejected": {
            "Set-Cookie": "affinity=pod-1",
            "Access-Control-Allow-Origin": "https://app.example.test",
            "Content-Type": "text/html",
            "x-trace-id": "kept",
        },
        "stream-owned": {"Cache-Control": "max-age=60", "x-accel-buffering": "yes"},
        "proxy-named": {"X-LiteLLM-Call-Id": "from-callback"},
        "cookie": {"Set-Cookie": "affinity=pod-1"},
        "two-cookies": {"Set-Cookie": "affinity=pod-1"},
    }
)
second: Final = ResponseHeadersProbe(
    {"respelled": {"retry-after": "60"}, "two-cookies": {"set-cookie": "experiment=b"}}
)
