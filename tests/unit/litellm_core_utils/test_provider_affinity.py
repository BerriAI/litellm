from collections.abc import Callable
from typing import Final

import pytest

from litellm.constants import (
    CALLER_SESSION_ID_METADATA_KEY,
    PREVIOUS_RESPONSE_IDS_METADATA_KEY,
    SESSION_ID_GENERATED_METADATA_KEY,
)
from litellm.litellm_core_utils.provider_affinity import (
    add_provider_affinity_header,
    get_caller_session_id,
    get_sent_session_id,
    get_stable_session_id,
)
from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers


@pytest.mark.parametrize("resolve", [get_stable_session_id, get_caller_session_id, get_sent_session_id])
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
def test_a_call_made_for_a_request_does_not_take_its_trace_id_header_as_the_session(
    metadata_key: str, session: str, expected: str | None
) -> None:
    child_call: Final = {"litellm_session_id": session, metadata_key: {"headers": {"X-LiteLLM-Trace-Id": "trace"}}}

    assert get_sent_session_id(child_call) == expected


CODEX: Final = {"User-Agent": "codex_cli_rs/0.180.0"}


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"X-LiteLLM-Session-Id": "s1", "x-claude-code-session-id": "vendor-session"}, "s1"),
        ({"x-session-id": "plain-session", "X-Claude-Code-Session-Id": "vendor-session"}, "vendor-session"),
        ({"x-session-id": "plain-session"}, "plain-session"),
        ({"x-litellm-trace-id": "trace-id-1", "x-session-id": "plain-session"}, "plain-session"),
        ({**CODEX, "session-id": "codex-session", "x-session-id": "plain-session"}, "codex-session"),
        ({**CODEX, "session_id": "codex-session", "x-claude-code-session-id": "vendor-session"}, "vendor-session"),
        ({**CODEX, "thread-id": "codex-thread"}, "codex-thread"),
        ({**CODEX, "conversation_id": "codex-chat"}, "codex-chat"),
        ({"User-Agent": "curl/8", "session-id": "other-session"}, None),
        ({"x-litellm-trace-id": "trace-id-1", "x-claude-code-session-id": "not an id"}, None),
        ({"x-litellm-trace-id": "trace-id-1"}, None),
    ],
    ids=[
        "litellm-first",
        "vendor-before-plain",
        "plain",
        "beside-a-trace-id",
        "codex-before-plain",
        "vendor-before-codex",
        "codex-thread",
        "codex-conversation",
        "session-id-from-another-client",
        "not-an-id",
        "trace-id-only",
    ],
)
def test_a_call_logged_with_only_a_trace_id_takes_its_session_from_the_request_headers(
    headers: dict[str, str], expected: str | None
) -> None:
    assert get_sent_session_id({"litellm_trace_id": "trace-id-1", "metadata": {"headers": headers}}) == expected
    proxy_headers: Final = {key: value for key, value in headers.items() if key != "x-litellm-trace-id"}
    assert get_chain_id_from_headers(proxy_headers) == expected


@pytest.mark.parametrize(
    ("previous_ids", "request_session", "preserved", "expected"),
    [
        (["resp-1"], None, "first-turn", None),
        (["resp-1"], "this-turn", "first-turn", "this-turn"),
        (["resp-1"], None, "this-turn", "this-turn"),
        ([], None, "first-turn", "first-turn"),
    ],
    ids=["no-session", "own-session", "own-session-beside-a-trace-id-header", "not-a-follow-up"],
)
def test_a_follow_up_does_not_take_the_session_of_the_first_turn(
    previous_ids: list[str], request_session: str | None, preserved: str, expected: str | None
) -> None:
    litellm_params: Final = {
        "litellm_session_id": request_session,
        "litellm_trace_id": "first-turn",
        "litellm_metadata": {
            CALLER_SESSION_ID_METADATA_KEY: preserved,
            PREVIOUS_RESPONSE_IDS_METADATA_KEY: previous_ids,
        },
    }

    assert get_sent_session_id(litellm_params) == expected
    assert get_caller_session_id(litellm_params) == preserved


@pytest.mark.parametrize("resolve", [get_stable_session_id, get_caller_session_id, get_sent_session_id])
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
    assert (
        add_provider_affinity_header(
            headers={"x-trace": "t-1"},
            litellm_params={"litellm_session_id": "s-1", "provider_affinity_header": "Anthropic-Version"},
            provider_owned_headers=frozenset({"anthropic-version"}),
        )
        == {"x-trace": "t-1"}
    )


def test_add_provider_affinity_header_keeps_a_blank_configured_header_as_the_caller_sent_it():
    headers = add_provider_affinity_header(
        {"x-session-affinity": ""},
        {"provider_affinity_header": "x-session-affinity", "litellm_session_id": "conversation-1"},
    )
    assert headers == {"x-session-affinity": ""}
