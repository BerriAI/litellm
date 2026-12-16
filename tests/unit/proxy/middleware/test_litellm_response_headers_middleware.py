from types import MappingProxyType
from typing import Final

import pytest
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from litellm.proxy.middleware.litellm_response_headers_middleware import LiteLLMResponseHeadersMiddleware


@pytest.mark.parametrize("include", [True, False])
@pytest.mark.parametrize("status_code", [200, 400])
@pytest.mark.parametrize("streaming", [True, False])
def test_header_opt_out_preserves_body_and_other_headers(include: bool, status_code: int, streaming: bool) -> None:
    app: Final = FastAPI()
    app.add_middleware(
        LiteLLMResponseHeadersMiddleware,
        include_litellm_headers=lambda: include,
        include_llm_provider_headers=lambda: True,
    )

    @app.get("/reply")
    def reply() -> Response:
        headers: Final = {"X-LiteLLM-Call-ID": "call", "x-litellm-priority": "1", "retry-after": "2"}
        if streaming:
            return StreamingResponse(iter([b"hello", b" world"]), headers=headers, status_code=status_code)
        return Response(b"hello world", headers=headers, status_code=status_code)

    with TestClient(app) as client:
        response: Final = client.get("/reply")
    assert response.status_code == status_code
    assert response.content == b"hello world"
    assert response.headers["retry-after"] == "2"
    actual: Final = {k: v for k, v in response.headers.items() if k.startswith("x-litellm-")}
    assert actual == ({"x-litellm-call-id": "call", "x-litellm-priority": "1"} if include else {})


@pytest.mark.parametrize("include_litellm", [True, False])
@pytest.mark.parametrize("include_provider", [True, False])
@pytest.mark.parametrize("status_code", [200, 429])
@pytest.mark.parametrize("streaming", [True, False])
def test_each_opt_out_drops_only_its_own_prefix(
    include_litellm: bool, include_provider: bool, status_code: int, streaming: bool
) -> None:
    app: Final = FastAPI()
    app.add_middleware(
        LiteLLMResponseHeadersMiddleware,
        include_litellm_headers=lambda: include_litellm,
        include_llm_provider_headers=lambda: include_provider,
    )

    @app.get("/reply")
    def reply() -> Response:
        headers: Final = {"x-litellm-call-id": "call", "llm_provider-x-upstream": "marker", "retry-after": "2"}
        if streaming:
            return StreamingResponse(iter([b"hello", b" world"]), headers=headers, status_code=status_code)
        return Response(b"hello world", headers=headers, status_code=status_code)

    with TestClient(app) as client:
        response: Final = client.get("/reply")
    assert response.status_code == status_code
    assert response.content == b"hello world"
    assert response.headers["retry-after"] == "2"
    assert ("x-litellm-call-id" in response.headers) is include_litellm
    assert ("llm_provider-x-upstream" in response.headers) is include_provider


_SENT_HEADERS: Final = MappingProxyType(
    {
        "X-LiteLLM-Call-ID": "call",
        "x-litellm-priority": "1",
        "llm_provider-retry-after": "7",
        "llm_provider-retry-after-ms": "7000",
        "llm_provider-server": "upstream",
        "retry-after": "7",
        "x-ratelimit-remaining-requests": "9",
    }
)


@pytest.mark.parametrize(
    ("include_litellm", "include_provider", "kept"),
    [
        (
            ("x-litellm-call-id",),
            True,
            {"x-litellm-call-id", "llm_provider-retry-after", "llm_provider-retry-after-ms", "llm_provider-server"},
        ),
        (
            True,
            ("LLM_Provider-Server",),
            {
                "x-litellm-call-id",
                "x-litellm-priority",
                "llm_provider-server",
                "llm_provider-retry-after",
                "llm_provider-retry-after-ms",
            },
        ),
        (
            ("x-litellm-call-id",),
            ("llm_provider-retry-after",),
            {"x-litellm-call-id", "llm_provider-retry-after", "llm_provider-retry-after-ms"},
        ),
        ((), (), {"llm_provider-retry-after", "llm_provider-retry-after-ms"}),
        ((), False, set()),
        (["x-litellm-call-id"], [], {"x-litellm-call-id", "llm_provider-retry-after", "llm_provider-retry-after-ms"}),
    ],
)
@pytest.mark.parametrize("status_code", [200, 429])
@pytest.mark.parametrize("streaming", [True, False])
def test_a_keep_list_keeps_only_the_named_headers_of_its_prefix(
    include_litellm: bool | tuple[str, ...] | list[str],
    include_provider: bool | tuple[str, ...] | list[str],
    kept: set[str],
    status_code: int,
    streaming: bool,
) -> None:
    app: Final = FastAPI()
    app.add_middleware(
        LiteLLMResponseHeadersMiddleware,
        include_litellm_headers=lambda: include_litellm,
        include_llm_provider_headers=lambda: include_provider,
    )

    @app.get("/reply")
    def reply() -> Response:
        if streaming:
            return StreamingResponse(iter([b"hello", b" world"]), headers=dict(_SENT_HEADERS), status_code=status_code)
        return Response(b"hello world", headers=dict(_SENT_HEADERS), status_code=status_code)

    with TestClient(app) as client:
        response: Final = client.get("/reply")
    assert response.status_code == status_code
    assert response.content == b"hello world"
    assert {name for name in response.headers if name.startswith(("x-litellm-", "llm_provider-"))} == kept
    assert response.headers["retry-after"] == "7"
    assert response.headers["x-ratelimit-remaining-requests"] == "9"
