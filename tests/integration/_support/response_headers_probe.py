from collections.abc import Mapping
from typing import Final

from litellm.integrations.custom_logger import CustomLogger

CASE_HEADER: Final = "x-response-headers-case"


class ResponseHeadersProbe(CustomLogger):
    """Answers the response headers hook with the headers registered for the case the caller names in a request header."""

    def __init__(self, headers_by_case: Mapping[str, Mapping[str, object]]) -> None:
        super().__init__()
        self.headers_by_case: Final = headers_by_case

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
        "stream-owned": {"Cache-Control": "max-age=60", "x-accel-buffering": "yes"},
        "proxy-named": {"X-LiteLLM-Call-Id": "from-callback"},
        "cookie": {"Set-Cookie": "affinity=pod-1"},
        "two-cookies": {"Set-Cookie": "affinity=pod-1"},
    }
)
second: Final = ResponseHeadersProbe(
    {"respelled": {"retry-after": "60"}, "two-cookies": {"set-cookie": "experiment=b"}}
)
