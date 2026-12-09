"""Tests for litellm/llms/a2a/common_utils.py."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest

from litellm.llms.a2a.common_utils import extract_text_from_a2a_response, resolve_a2a_hop_auth_header


class _RecordingEntraResolver:
    def __init__(self) -> None:
        self.calls: list[Mapping[str, object]] = []

    async def __call__(self, litellm_params: Mapping[str, object]) -> Mapping[str, str]:
        self.calls.append(litellm_params)
        return MappingProxyType({"Authorization": "Bearer minted-entra-token"})


_SERVICE_PRINCIPAL = MappingProxyType({"tenant_id": "tenant", "client_id": "client", "client_secret": "sp-secret"})


@pytest.mark.asyncio
async def test_entra_agent_gets_a_minted_bearer_for_the_a2a_hop():
    resolver = _RecordingEntraResolver()

    header = await resolve_a2a_hop_auth_header(_SERVICE_PRINCIPAL, None, resolver)

    assert header == {"Authorization": "Bearer minted-entra-token"}
    assert resolver.calls == [_SERVICE_PRINCIPAL]


@pytest.mark.asyncio
async def test_completion_bridge_agent_keeps_its_entra_credentials_for_the_model_provider():
    """A bridged agent's tenant_id/client_id/client_secret authenticate the model it bridges to, so the A2A hop
    must not spend them on a bearer of its own."""
    resolver = _RecordingEntraResolver()

    header = await resolve_a2a_hop_auth_header(_SERVICE_PRINCIPAL, "azure_ai", resolver)

    assert header is None
    assert resolver.calls == []


@pytest.mark.asyncio
async def test_agent_without_entra_credentials_gets_no_bearer():
    resolver = _RecordingEntraResolver()

    header = await resolve_a2a_hop_auth_header({"api_base": "https://agent.example.com"}, None, resolver)

    assert header is None
    assert resolver.calls == []


@pytest.mark.parametrize(
    ("api_key", "expected"),
    (
        ("secret", "Bearer secret"),
        ("Bearer secret", "Bearer Bearer secret"),
        ("os.environ/LITELLM_TEST_UNSET_A2A_HOP_KEY", None),
        ("", None),
        (None, None),
        (42, None),
    ),
)
async def test_plain_agent_key_is_used_verbatim_only_for_nonempty_strings(
    monkeypatch: pytest.MonkeyPatch, api_key: object, expected: str | None
) -> None:
    monkeypatch.delenv("LITELLM_TEST_UNSET_A2A_HOP_KEY", raising=False)
    header: Final = await resolve_a2a_hop_auth_header({"api_key": api_key}, None)
    assert header == ({"Authorization": expected} if expected is not None else None)


async def test_env_ref_agent_key_resolves_at_request_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_TEST_A2A_HOP_KEY", "resolved-secret-value")
    header: Final = await resolve_a2a_hop_auth_header({"api_key": "os.environ/LITELLM_TEST_A2A_HOP_KEY"}, None)
    assert header == {"Authorization": "Bearer resolved-secret-value"}


@pytest.mark.parametrize("bad_ref", ("os.environ/oidc/env_path/token", "os.environ/", "os.environ/123BAD"))
async def test_env_ref_rejects_non_variable_subpaths(bad_ref: str) -> None:
    with pytest.raises(ValueError, match="single valid environment variable"):
        await resolve_a2a_hop_auth_header({"api_key": bad_ref}, None)


async def test_env_ref_rejects_multiline_secret_without_echoing_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_TEST_MULTILINE_KEY", "super-secret-value\ninjected-header: 1")
    with pytest.raises(ValueError, match="invalid newline characters") as exc_info:
        await resolve_a2a_hop_auth_header({"api_key": "os.environ/LITELLM_TEST_MULTILINE_KEY"}, None)
    assert "super-secret-value" not in str(exc_info.value)


@pytest.mark.parametrize("provider", ("azure_ai", "databricks_agent"))
async def test_completion_bridge_api_key_is_not_used_for_a2a_hop(provider: str) -> None:
    assert await resolve_a2a_hop_auth_header({"api_key": "secret"}, provider) is None


async def test_entra_bearer_overrides_agent_key_and_passthrough() -> None:
    resolver: Final = _RecordingEntraResolver()
    params: Final = {**_SERVICE_PRINCIPAL, "api_key": "secret"}
    header: Final = await resolve_a2a_hop_auth_header(params, None, resolver, {"authorization": "Bearer forwarded"})
    assert header == {"Authorization": "Bearer minted-entra-token"}
    assert resolver.calls == [params]


@pytest.mark.parametrize("name", ("Authorization", "aUtHoRiZaTiOn"))
async def test_passthrough_authorization_takes_precedence_over_plain_agent_key(name: str) -> None:
    assert (
        await resolve_a2a_hop_auth_header({"api_key": "secret"}, None, agent_extra_headers={name: "Bearer forwarded"})
        is None
    )


def _v1_agent_message() -> dict[str, object]:
    return {"messageId": "m1", "role": "ROLE_AGENT", "parts": [{"text": "hello"}]}


@pytest.mark.parametrize(
    "result",
    [
        {"message": _v1_agent_message()},
        {
            "statusUpdate": {
                "taskId": "t1",
                "status": {"state": "TASK_STATE_WORKING", "message": _v1_agent_message()},
            }
        },
        {
            "artifactUpdate": {
                "taskId": "t1",
                "artifact": {"artifactId": "a1", "parts": [{"text": "hello"}]},
                "append": True,
            }
        },
        {
            "task": {
                "id": "t1",
                "status": {"state": "TASK_STATE_COMPLETED"},
                "artifacts": [{"parts": [{"text": "hello"}]}],
            }
        },
        {"id": "t1", "status": {"state": "TASK_STATE_COMPLETED"}, "artifacts": [{"parts": [{"text": "hello"}]}]},
    ],
    ids=["message", "statusUpdate", "artifactUpdate", "task", "bare-task"],
)
def test_v1_response_text_is_extracted(result: Mapping[str, object]):
    assert extract_text_from_a2a_response({"jsonrpc": "2.0", "id": "req-1", "result": result}) == "hello"


def test_parts_without_text_add_nothing_to_the_extracted_text():
    parts: Final = [
        {"data": {"text": "from a data part"}},
        {"url": "https://example.com/a.pdf", "mediaType": "application/pdf"},
        {"raw": "aGVsbG8="},
        {"kind": "data", "data": {"text": "from a 0.3 data part"}},
        {"text": "hello"},
    ]

    assert extract_text_from_a2a_response({"result": {"artifactUpdate": {"artifact": {"parts": parts}}}}) == "hello"
