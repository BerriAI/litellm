import uuid
from collections.abc import Mapping
from typing import Final

import pytest

from litellm.constants import SESSION_ID_GENERATED_METADATA_KEY
from litellm.litellm_core_utils.get_llm_provider_logic import get_provider_affinity_header
from litellm.litellm_core_utils.provider_affinity import add_provider_affinity_header
from litellm.llms.opencode.common_utils import is_opencode_api_base


@pytest.mark.parametrize(
    "api_base",
    [
        "https://opencode.ai/zen/v1",
        "https://opencode.ai/zen/go/v1/",
        "https://opencode.ai/inference/v1",
        "https://opencode.ai/inference/us/v1",
        "https://opencode.ai/inference/openai/v1",
        "https://opencode.ai/inference/anthropic/v1",
        "https://opencode.ai/inference/google/v1beta",
        "https://opencode.ai/inference/go/openai/v1",
        "https://opencode.ai/inference/go/anthropic/v1",
        "https://opencode.ai/inference/go/google/v1beta",
        "https://opencode.ai/inference/us/openai/v1",
    ],
)
def test_opencode_defaults_affinity_header_to_the_callers_session(api_base: str) -> None:
    assert is_opencode_api_base(api_base)
    headers: Final = {"Authorization": "Bearer test-key"}
    params: Final = {"metadata": {"session_id": "conversation-123"}}
    assert add_provider_affinity_header(headers, params, get_provider_affinity_header(api_base)) == {
        **headers,
        "x-opencode-session": "conversation-123",
    }
    assert headers == {"Authorization": "Bearer test-key"}
    assert params == {"metadata": {"session_id": "conversation-123"}}


@pytest.mark.parametrize(
    "api_base",
    [
        None,
        "https://api.openai.com/v1",
        "https://opencode.ai.example/zen/go/v1",
        "https://opencode.ai@example.com/zen/go/v1",
        "https://example.com/opencode.ai/zen/go/v1",
        "https://example.com/v1?upstream=https://opencode.ai/zen/go/v1",
        "https://opencode.ai/console/v1",
        "https://opencode.ai/inference/custom/v1",
        "http://opencode.ai/zen/go/v1",
    ],
)
def test_other_destinations_do_not_receive_an_automatic_session_header(api_base: str | None) -> None:
    assert not is_opencode_api_base(api_base)
    headers: Final = {"Authorization": "Bearer test-key", "x-existing": "unchanged"}
    assert (
        add_provider_affinity_header(
            headers,
            {"litellm_session_id": "conversation-123"},
            get_provider_affinity_header(api_base),
        )
        == headers
    )


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"litellm_trace_id": "request-123"},
        {"metadata": {"trace_id": "request-123"}},
        {
            "litellm_session_id": "request-123",
            "litellm_metadata": {"session_id": "request-123", SESSION_ID_GENERATED_METADATA_KEY: True},
        },
    ],
)
def test_opencode_synthesizes_a_per_request_uuid_when_no_session_is_provided(params: Mapping[str, object]) -> None:
    first: Final = add_provider_affinity_header(
        {}, params, get_provider_affinity_header("https://opencode.ai/zen/go/v1")
    )
    second: Final = add_provider_affinity_header(
        {}, params, get_provider_affinity_header("https://opencode.ai/zen/go/v1")
    )
    assert set(first) == {"x-opencode-session"}
    assert set(second) == {"x-opencode-session"}
    assert uuid.UUID(str(first["x-opencode-session"]))
    assert uuid.UUID(str(second["x-opencode-session"]))
    assert first["x-opencode-session"] != second["x-opencode-session"]


@pytest.mark.parametrize(
    ("client_header", "expected"),
    [
        ({"x-opencode-session": "ses_client_own_B"}, "ses_client_own_B"),
        ({"X-OpenCode-Session": "ses_client_own_B"}, "ses_client_own_B"),
        ({"x-opencode-session": ""}, "conversation-123"),
        ({"x-opencode-session": "   "}, "conversation-123"),
        ({"x-opencode-session": "\t\n"}, "conversation-123"),
    ],
)
def test_opencode_client_session_header_takes_precedence_over_litellm_session(
    client_header: Mapping[str, str], expected: str
) -> None:
    assert add_provider_affinity_header(
        {},
        {
            "litellm_session_id": "conversation-123",
            "proxy_server_request": {"headers": client_header},
        },
        get_provider_affinity_header("https://opencode.ai/inference/go/openai/v1"),
    ) == {"x-opencode-session": expected}


def test_opencode_preserves_explicit_header_and_affinity_configuration() -> None:
    assert add_provider_affinity_header(
        {"X-OpenCode-Session": "explicit"},
        {"litellm_session_id": "conversation-123"},
        get_provider_affinity_header("https://opencode.ai/zen/go/v1"),
    ) == {"X-OpenCode-Session": "explicit"}
    assert add_provider_affinity_header(
        {},
        {"litellm_session_id": "conversation-123", "provider_affinity_header": "x-custom-session"},
        get_provider_affinity_header("https://opencode.ai/zen/go/v1"),
    ) == {"x-custom-session": "conversation-123"}
