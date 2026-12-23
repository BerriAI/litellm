from collections.abc import Callable
from typing import Final

import pytest

from litellm.constants import SESSION_ID_GENERATED_METADATA_KEY
from litellm.litellm_core_utils.provider_affinity import (
    add_provider_affinity_header,
    get_caller_session_id,
    get_sent_session_id,
    get_stable_session_id,
)


@pytest.mark.parametrize("resolve", [get_stable_session_id, get_caller_session_id])
@pytest.mark.parametrize(
    ("litellm_params", "expected"),
    [
        ({"litellm_session_id": "litellm-session"}, "litellm-session"),
        ({"session_id": "direct-session"}, "direct-session"),
        ({"metadata": {"session_id": "metadata-session"}}, "metadata-session"),
        ({"litellm_metadata": {"session_id": "litellm-metadata-session"}}, "litellm-metadata-session"),
    ],
)
def test_session_ids(litellm_params: dict[str, object], expected: str, resolve: Callable[[object], str | None]) -> None:
    assert resolve(litellm_params) == expected


def test_get_stable_session_id_does_not_use_trace_id():
    assert get_stable_session_id({"litellm_trace_id": "per-request-trace"}) is None
    assert (
        get_caller_session_id(
            {"litellm_session_id": "trace", "proxy_server_request": {"headers": {"x-litellm-trace-id": "trace"}}}
        )
        is None
    )


@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize(("session", "expected"), [("trace", None), ("conversation", "conversation")])
@pytest.mark.parametrize("own_request", [{"body": {"model": "classifier"}}, {"headers": {"langfuse_trace_id": "t"}}])
def test_a_sub_call_does_not_take_its_parents_trace_header_for_a_session(
    metadata_key: str, session: str, expected: str | None, own_request: dict[str, object]
) -> None:
    sub_call: Final = {
        "litellm_session_id": session,
        metadata_key: {"session_id": session, "headers": {"x-litellm-trace-id": "trace"}},
        "proxy_server_request": own_request,
    }
    assert get_caller_session_id(sub_call) == expected


@pytest.mark.parametrize("trace", [{}, {"X-LiteLLM-Trace-Id": "trace"}])
@pytest.mark.parametrize("carrier", ["metadata", "litellm_metadata", "proxy_server_request"])
@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        ({"X-LiteLLM-Session-Id": "session"}, "session"),
        ({"x-claude-code-session-id": "conversation"}, "conversation"),
        ({"X-Session-Id": "bare-session", "x-opencode-session-id": "conversation"}, "conversation"),
        ({"X-Session-Id": "bare-session"}, "bare-session"),
        ({"x-session-id": "not a session id"}, None),
        ({}, None),
    ],
)
def test_a_session_header_alone_counts_as_the_sent_session(
    carrier: str, trace: dict[str, str], sent: dict[str, str], expected: str | None
) -> None:
    request: Final = {"litellm_trace_id": "trace", carrier: {"headers": {**trace, **sent}}}
    assert get_sent_session_id(request) == expected


@pytest.mark.parametrize("resolve", [get_stable_session_id, get_caller_session_id])
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
def test_generated_sessions_are_ignored(metadata_key: str, resolve: Callable[[object], str | None]) -> None:
    assert (
        resolve(
            {
                "litellm_session_id": "generated-session",
                metadata_key: {
                    "session_id": "generated-session",
                    SESSION_ID_GENERATED_METADATA_KEY: True,
                },
            }
        )
        is None
    )


def test_get_stable_session_id_prefers_explicit_session_over_proxy_generated_session():
    assert (
        get_stable_session_id(
            {
                "session_id": "explicit-session",
                "litellm_session_id": "generated-session",
                "metadata": {
                    "session_id": "generated-session",
                    SESSION_ID_GENERATED_METADATA_KEY: True,
                },
            }
        )
        == "explicit-session"
    )


def test_add_provider_affinity_header_maps_session_id():
    headers = add_provider_affinity_header(
        headers={"Content-Type": "application/json"},
        litellm_params={
            "litellm_session_id": "session-123",
            "provider_affinity_header": "X-Conversation-Id",
        },
    )

    assert headers == {
        "Content-Type": "application/json",
        "X-Conversation-Id": "session-123",
    }


def test_add_provider_affinity_header_preserves_explicit_header_case_insensitively():
    headers = add_provider_affinity_header(
        headers={"x-conversation-id": "explicit-session"},
        litellm_params={
            "litellm_session_id": "session-123",
            "provider_affinity_header": "X-Conversation-Id",
        },
    )

    assert headers == {"x-conversation-id": "explicit-session"}


@pytest.mark.parametrize(
    "session_id", ["session\r", "session\n", "session\0", "session\x01", "session\x1f", "session\x7f"]
)
def test_add_provider_affinity_header_rejects_control_characters(session_id: str):
    with pytest.raises(ValueError, match="session_id cannot contain HTTP header control characters"):
        add_provider_affinity_header(
            headers={},
            litellm_params={
                "litellm_session_id": session_id,
                "provider_affinity_header": "X-Conversation-Id",
            },
        )


def test_add_provider_affinity_header_sends_a_session_id_with_a_tab():
    assert add_provider_affinity_header(
        headers={},
        litellm_params={"litellm_session_id": "left\tright", "provider_affinity_header": "X-Conversation-Id"},
    ) == {"X-Conversation-Id": "left\tright"}


@pytest.mark.parametrize("session_id", ["sess-\u00e9", "sess-\u4e2d"])
def test_add_provider_affinity_header_rejects_a_session_id_an_http_header_cannot_carry(session_id: str):
    with pytest.raises(ValueError, match="session_id must be ASCII to be sent as a provider affinity header"):
        add_provider_affinity_header(
            headers={},
            litellm_params={
                "litellm_session_id": session_id,
                "provider_affinity_header": "X-Conversation-Id",
            },
        )


def test_add_provider_affinity_header_does_nothing_without_config_or_session():
    assert add_provider_affinity_header({}, {"litellm_session_id": "session-123"}) == {}
    assert (
        add_provider_affinity_header(
            {},
            {"provider_affinity_header": "X-Conversation-Id"},
        )
        == {}
    )


def test_add_provider_affinity_header_leaves_a_provider_owned_header_to_the_provider():
    assert add_provider_affinity_header(
        headers={"x-trace": "t-1"},
        litellm_params={"litellm_session_id": "s-1", "provider_affinity_header": "Anthropic-Version"},
        provider_owned_headers=frozenset({"anthropic-version"}),
    ) == {"x-trace": "t-1"}
