from collections.abc import Mapping
from types import MappingProxyType
from typing import Final
from unittest.mock import MagicMock

import pytest
from fastapi import Request
from starlette.datastructures import Headers

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.litellm_pre_call_utils import (
    add_litellm_data_to_request,
    clean_headers,
    litellm_auth_header_name,
)

FORWARD_PROVIDER_AUTH_HEADERS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "forward_llm_provider_auth_headers": True,
        "forward_client_headers_to_llm_api": True,
    }
)


def _make_request_mock(path: str, headers: Mapping[str, str]) -> MagicMock:
    request_mock: Final = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = path
    request_mock.url.__str__.return_value = f"http://localhost{path}"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = headers
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    return request_mock


@pytest.mark.parametrize(
    ("headers", "litellm_key_header_name", "expected"),
    [
        ({"x-litellm-api-key": "sk-proxy", "authorization": "Bearer sk-other"}, None, "x-litellm-api-key"),
        ({"x-litellm-api-key": "", "x-goog-api-key": "sk-proxy"}, None, "x-goog-api-key"),
        ({"authorization": "Bearer sk-proxy", "x-goog-api-key": "AIza-caller"}, None, "authorization"),
        ({"authorization": "", "x-goog-api-key": "sk-proxy"}, None, "x-goog-api-key"),
        ({"api-key": "sk-proxy", "x-api-key": "sk-ant-caller"}, None, "api-key"),
        ({"x-api-key": "", "x-goog-api-key": "sk-proxy"}, None, "x-goog-api-key"),
        ({"x-api-key": "sk-proxy", "x-goog-api-key": "AIza-caller"}, None, "x-api-key"),
        ({"x-goog-api-key": "sk-proxy"}, None, "x-goog-api-key"),
        ({"X-Goog-Api-Key": "sk-proxy"}, None, "x-goog-api-key"),
        ({"ocp-apim-subscription-key": "sk-proxy"}, None, "ocp-apim-subscription-key"),
        ({"X-Custom-Key": "sk-proxy", "authorization": "Bearer sk-other"}, "x-custom-key", "x-custom-key"),
        ({"x-custom-key": "", "x-goog-api-key": "sk-proxy"}, "x-custom-key", "x-goog-api-key"),
        ({"authorization": "Bearer sk-proxy"}, "x-custom-key", "authorization"),
        ({"content-type": "application/json"}, None, "x-api-key"),
    ],
    ids=[
        "litellm-key-beats-authorization",
        "empty-litellm-key-skipped",
        "authorization-beats-goog",
        "empty-authorization-skipped",
        "azure-beats-anthropic",
        "empty-anthropic-skipped",
        "anthropic-beats-goog",
        "goog",
        "goog-mixed-case-dict",
        "azure-apim",
        "custom-header-mixed-case-dict",
        "empty-custom-header-skipped",
        "custom-header-absent",
        "no-auth-header",
    ],
)
def test_litellm_auth_header_name_follows_user_api_key_auth_precedence(
    headers: Mapping[str, str], litellm_key_header_name: str | None, expected: str
) -> None:
    assert litellm_auth_header_name(headers, litellm_key_header_name) == expected
    assert litellm_auth_header_name(Headers(headers), litellm_key_header_name) == expected


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (
            {"x-goog-api-key": "sk-proxy-virtual-key", "x-cost-center": "core-platform"},
            {"x-cost-center": "core-platform"},
        ),
        (
            {"X-Goog-Api-Key": "sk-proxy-virtual-key", "x-cost-center": "core-platform"},
            {"x-cost-center": "core-platform"},
        ),
        (
            {
                "authorization": "Bearer sk-proxy-virtual-key",
                "x-goog-api-key": "sk-proxy-virtual-key",
                "x-cost-center": "core-platform",
            },
            {"x-cost-center": "core-platform"},
        ),
        (
            {
                "x-litellm-api-key": "sk-proxy-virtual-key",
                "x-goog-api-key": "sk-proxy-virtual-key",
                "x-cost-center": "core-platform",
            },
            {"x-cost-center": "core-platform"},
        ),
        (
            {
                "x-api-key": "",
                "x-goog-api-key": "sk-proxy-virtual-key",
                "x-cost-center": "core-platform",
            },
            {"x-cost-center": "core-platform"},
        ),
        (
            {"x-litellm-api-key": "sk-proxy-virtual-key", "x-goog-api-key": "AIza-caller-key"},
            {"x-goog-api-key": "AIza-caller-key"},
        ),
        (
            {"authorization": "Bearer sk-proxy-virtual-key", "x-goog-api-key": "AIza-caller-key"},
            {"x-goog-api-key": "AIza-caller-key"},
        ),
        (
            {"api-key": "sk-proxy-virtual-key", "x-goog-api-key": "AIza-caller-key"},
            {"x-goog-api-key": "AIza-caller-key"},
        ),
    ],
    ids=[
        "goog-was-proxy-auth",
        "goog-mixed-case-was-proxy-auth",
        "duplicate-proxy-key-in-bearer-and-goog",
        "duplicate-proxy-key-in-litellm-and-goog",
        "empty-provider-header-and-goog-proxy-auth",
        "goog-beside-litellm-key",
        "goog-beside-bearer-proxy-key",
        "goog-beside-azure-proxy-key",
    ],
)
def test_clean_headers_byok_strips_only_the_header_used_for_proxy_auth(
    headers: Mapping[str, str], expected: Mapping[str, str]
) -> None:
    assert (
        clean_headers(
            headers,
            forward_llm_provider_auth_headers=True,
            authenticated_with_header=litellm_auth_header_name(headers),
        )
        == expected
    )
    incoming: Final = Headers(headers)
    assert (
        clean_headers(
            incoming,
            forward_llm_provider_auth_headers=True,
            authenticated_with_header=litellm_auth_header_name(incoming),
        )
        == expected
    )


def test_clean_headers_strips_authenticated_custom_header_without_litellm_key_name() -> None:
    cleaned: Final = clean_headers(
        {"X-Custom-Proxy-Key": "sk-proxy-virtual-key", "x-cost-center": "core-platform"},
        forward_llm_provider_auth_headers=True,
        authenticated_with_header="x-custom-proxy-key",
    )

    assert cleaned == {"x-cost-center": "core-platform"}


def test_clean_headers_byok_strips_custom_litellm_key_header_named_x_api_key() -> None:
    incoming: Final = Headers({"x-api-key": "sk-proxy-virtual-key", "authorization": "Bearer sk-ant-api03-caller"})

    result: Final = clean_headers(
        incoming,
        litellm_key_header_name="x-api-key",
        forward_llm_provider_auth_headers=True,
        authenticated_with_header=litellm_auth_header_name(incoming, "x-api-key"),
    )

    assert "x-api-key" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_headers", "general_settings", "expected_forwarded_auth"),
    [
        (
            {"x-goog-api-key": "sk-virtual-key", "x-cost-center": "core-platform"},
            FORWARD_PROVIDER_AUTH_HEADERS,
            {},
        ),
        (
            {"X-Goog-Api-Key": "sk-virtual-key", "x-cost-center": "core-platform"},
            FORWARD_PROVIDER_AUTH_HEADERS,
            {},
        ),
        (
            {
                "authorization": "Bearer sk-virtual-key",
                "x-goog-api-key": "sk-virtual-key",
                "x-cost-center": "core-platform",
            },
            FORWARD_PROVIDER_AUTH_HEADERS,
            {},
        ),
        (
            {
                "Authorization": "Bearer sk-virtual-key",
                "X-Goog-Api-Key": "sk-virtual-key",
                "x-cost-center": "core-platform",
            },
            FORWARD_PROVIDER_AUTH_HEADERS,
            {},
        ),
        (
            {
                "x-api-key": "",
                "x-goog-api-key": "sk-virtual-key",
                "x-cost-center": "core-platform",
            },
            FORWARD_PROVIDER_AUTH_HEADERS,
            {},
        ),
        (
            {
                "x-litellm-api-key": "Bearer sk-virtual-key",
                "x-goog-api-key": "AIza-caller-key",
                "x-cost-center": "core-platform",
            },
            FORWARD_PROVIDER_AUTH_HEADERS,
            {"x-goog-api-key": "AIza-caller-key"},
        ),
        (
            {"x-api-key": "sk-virtual-key", "authorization": "Bearer sk-other", "x-cost-center": "core-platform"},
            {**FORWARD_PROVIDER_AUTH_HEADERS, "litellm_key_header_name": "x-api-key"},
            {},
        ),
        (
            {
                "x-custom-proxy-key": "sk-virtual-key",
                "x-goog-api-key": "AIza-caller-key",
                "x-cost-center": "core-platform",
            },
            {**FORWARD_PROVIDER_AUTH_HEADERS, "litellm_key_header_name": "x-custom-proxy-key"},
            {"x-goog-api-key": "AIza-caller-key"},
        ),
    ],
    ids=[
        "goog-was-proxy-auth",
        "goog-mixed-case-was-proxy-auth",
        "duplicate-proxy-key-in-bearer-and-goog",
        "duplicate-proxy-key-mixed-case",
        "empty-higher-precedence-header",
        "goog-beside-litellm-key",
        "custom-litellm-key-header",
        "custom-litellm-key-header-preserves-goog-byok",
    ],
)
async def test_add_litellm_data_to_request_never_forwards_the_header_used_for_proxy_auth(
    request_headers: Mapping[str, str],
    general_settings: Mapping[str, object],
    expected_forwarded_auth: Mapping[str, str],
) -> None:
    request_mock: Final = _make_request_mock(
        "/v1/chat/completions", {"Content-Type": "application/json", **request_headers}
    )

    updated: Final = await add_litellm_data_to_request(
        data={"model": "gemini-2.0-flash", "messages": [{"role": "user", "content": "hello"}]},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings=dict(general_settings),
        version="test-version",
    )

    forwarded_auth: Final = {
        name: value
        for name, value in updated["headers"].items()
        if name.lower() in {"x-goog-api-key", "x-api-key", "x-litellm-api-key"}
    }
    assert forwarded_auth == expected_forwarded_auth
    assert updated["headers"]["x-cost-center"] == "core-platform"
    assert "sk-virtual-key" not in str(updated.get("api_key"))
