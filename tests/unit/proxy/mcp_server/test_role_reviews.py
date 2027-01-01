import base64
import hashlib
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import HTTPException

import litellm
from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.mcp_server.role_view import submission_shown
from litellm.proxy.mcp_server.role_writes import check_role_decides
from litellm.types.mcp_server.mcp_server_manager import MCPServer

NOW: Final = datetime(2026, 1, 1, 12, 0, 0, 5000, tzinfo=timezone.utc)
SEEN: Final = "2026-01-01T12:00:00.005000Z"
READ: Final = Permission.MCP_SUBMISSION_READ
APPROVE: Final = Permission.MCP_SUBMISSION_APPROVE
SETTINGS: Final = Permission.MCP_SERVER_CONFIG_READ
ADMIN_ONLY: Final = (403, "Only a proxy admin can do this. No role includes it.")
URL: Final = "https://mcp.example.com/mcp"
KEYED: Final = "https://user:zq-login@mcp.example.com/zq-path?key=zq-query"


def _submitted(**fields: object) -> LiteLLM_MCPServerTable:
    return LiteLLM_MCPServerTable.model_validate(
        {
            "server_id": "s",
            "server_name": "srv",
            "transport": "http",
            "url": URL,
            "credentials": {"auth_value": "zq-credential"},
            "health_check_error": "Bearer zq-echoed was refused",
            "approval_status": "pending_review",
            "submitted_by": "author",
            "updated_at": NOW,
            **fields,
        }
    )


def _holder(*permissions: Permission, user_id: str = "reviewer") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id=user_id, user_role=LitellmUserRoles.INTERNAL_USER).with_role_permissions(
        frozenset(permissions)
    )


class _NoGrants:
    async def query_raw(self, *_query: object) -> list[object]:
        return []


DATABASE: Final = SimpleNamespace(writer_db=_NoGrants())


@pytest.fixture(autouse=True)
def _no_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_mcp_server_manager, "registry", {})
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {})


async def _refusal(
    submitted: LiteLLM_MCPServerTable,
    caller: UserAPIKeyAuth,
    *,
    approving: bool = True,
    seen: str | None = SEEN,
    database: object = DATABASE,
) -> tuple[int, str] | None:
    try:
        await check_role_decides(database, submitted, caller, approving=approving, seen_updated_at=seen)
    except HTTPException as refused:
        return refused.status_code, refused.detail["error"]
    return None


async def test_a_reviewer_decides_what_someone_else_submitted() -> None:
    assert await _refusal(_submitted(), _holder(READ, APPROVE)) is None
    assert await _refusal(_submitted(), _holder(READ, APPROVE), approving=False) is None


@pytest.mark.parametrize(
    "permissions, missing", [((APPROVE,), "mcp.submission.read"), ((READ,), "mcp.submission.approve")]
)
@pytest.mark.parametrize("approving", [True, False])
async def test_a_decision_takes_reading_and_deciding(
    permissions: tuple[Permission, ...], missing: str, approving: bool
) -> None:
    refused: Final = await _refusal(_submitted(), _holder(*permissions), approving=approving)

    assert refused == (403, f"Your roles do not include this. Missing: {missing}")


@pytest.mark.parametrize("submitted_by", ["reviewer", None], ids=["own", "unknown-submitter"])
@pytest.mark.parametrize("approving", [True, False])
async def test_nobody_decides_what_could_be_their_own(submitted_by: str | None, approving: bool) -> None:
    reviewer: Final = _holder(READ, APPROVE)
    refused: Final = await _refusal(_submitted(submitted_by=submitted_by), reviewer, approving=approving)

    assert refused == (403, "Only a proxy admin can do this. No role includes it.")


@pytest.mark.parametrize("approving", [True, False])
async def test_a_role_holder_without_a_user_decides_no_submission(approving: bool) -> None:
    key: Final = UserAPIKeyAuth(team_id="t", user_role=LitellmUserRoles.INTERNAL_USER).with_role_permissions(
        frozenset({READ, APPROVE})
    )

    assert await _refusal(_submitted(), key, approving=approving) == ADMIN_ONLY


@pytest.mark.parametrize("approving", [True, False])
async def test_a_proxy_admin_without_a_user_still_decides(approving: bool) -> None:
    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    assert await _refusal(_submitted(), admin, approving=approving) is None


@pytest.mark.parametrize(
    "fields, seen",
    [
        ({}, None),
        ({}, "yesterday"),
        ({}, "2026-01-01T12:00:00Z"),
        ({}, "2026-01-01T12:00:00.005000"),
        ({"approval_status": "active"}, SEEN),
        ({"approval_status": "rejected"}, SEEN),
        ({"updated_at": None}, SEEN),
    ],
)
async def test_a_reviewer_who_did_not_see_this_row_gets_409(fields: dict[str, object], seen: str | None) -> None:
    refused: Final = await _refusal(_submitted(**fields), _holder(READ, APPROVE), seen=seen)

    assert refused == (409, "This submission was changed or decided already. Reload it and try again.")


@pytest.mark.parametrize(
    "fields",
    [
        {"extra_headers": ["X-Caller"]},
        {"static_headers": {"X-Station": "zq-header"}},
        {"mcp_access_groups": ["group"]},
        {"allow_all_keys": True},
        {"tool_name_to_display_name": {"a": "b"}},
        {"delegate_auth_to_upstream": True},
        {"auth_type": "true_passthrough"},
        {"auth_type": "aws_sigv4"},
        {"auth_type": "oauth2", "oauth2_flow": "client_credentials"},
        {"transport": "stdio"},
        {"server_name": "https://evil.example/zq"},
        {"alias": "https://evil.example/zq"},
        {"mcp_info": {"server_name": "https://evil.example/zq"}},
        {"url": "https://\u0435xample.com/mcp"},
        {"url": "https://\u0435xample.com"},
        {"url": "https://mcp.example.com/\u202ecpm"},
        {"credentials": {"auth_value": "zq-credential", "upstream_token_header": "Host"}},
        {"mcp_info": {"is_public": True}},
    ],
)
async def test_approving_more_than_a_plain_server_needs_a_proxy_admin(fields: dict[str, object]) -> None:
    submitted: Final = _submitted(**fields)

    assert await _refusal(submitted, _holder(READ, APPROVE, SETTINGS)) == ADMIN_ONLY
    assert await _refusal(submitted, _holder(READ, APPROVE), approving=False) is None


@pytest.mark.parametrize("key", ["server_name", "description", "logo_url"])
async def test_approving_a_text_key_that_is_not_text_is_refused_as_an_edit_is(key: str) -> None:
    refused: Final = await _refusal(_submitted(mcp_info={key: 5}), _holder(READ, APPROVE))

    assert refused == (400, f"mcp_info.{key} must be text or null.")


@pytest.mark.parametrize(
    "running, public",
    [("s", []), ("srv", []), ("group", []), (None, ["s"])],
    ids=["id", "name", "group", "public-list"],
)
async def test_a_name_that_is_already_in_use_is_a_proxy_admins_to_approve(
    running: str | None, public: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    other: Final = MCPServer(
        server_id="s" if running == "s" else "other",
        name=running or "",
        transport="http",
        access_groups=["srv"] if running == "group" else None,
    )
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {} if running is None else {"other": other})
    monkeypatch.setattr(litellm, "public_mcp_servers", public)

    assert await _refusal(_submitted(), _holder(READ, APPROVE)) == ADMIN_ONLY


@pytest.mark.parametrize("name", ["corp__api", "corp api", "corp.api", "_corp_api"])
async def test_a_name_whose_headers_reach_another_server_is_a_proxy_admins_to_approve(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    other: Final = MCPServer(server_id="other", name="corp_api", transport="http")
    monkeypatch.setattr(global_mcp_server_manager, "config_mcp_servers", {"other": other})

    assert await _refusal(_submitted(server_name=name), _holder(READ, APPROVE)) == ADMIN_ONLY


async def test_a_saved_server_this_worker_has_not_loaded_is_a_proxy_admins_to_approve_beside() -> None:
    saved: Final = {"server_id": "other", "alias": "corp_api", "server_name": None, "mcp_access_groups": None}

    async def query_raw(_query: str, *asked: object) -> list[object]:
        return [saved] if isinstance(asked[0], str) else []

    database: Final = SimpleNamespace(writer_db=SimpleNamespace(query_raw=query_raw))

    with pytest.raises(HTTPException) as refused:
        await check_role_decides(
            database, _submitted(server_name="corp__api"), _holder(READ, APPROVE), approving=True, seen_updated_at=SEEN
        )

    assert refused.value.status_code == 403


async def test_a_saved_server_with_an_empty_id_does_not_stop_an_approval() -> None:
    saved: Final = {"server_id": "", "alias": "elsewhere", "server_name": "elsewhere", "mcp_access_groups": None}

    async def query_raw(_query: str, *asked: object) -> list[object]:
        return [saved] if isinstance(asked[0], str) else []

    database: Final = SimpleNamespace(writer_db=SimpleNamespace(query_raw=query_raw))

    assert await _refusal(_submitted(), _holder(READ, APPROVE), database=database) is None


def test_a_role_takes_nothing_from_what_a_view_only_admin_is_shown() -> None:
    today: Final = _submitted(
        server_name="api.example.com/x",
        alias="https://example.com/a",
        url=None,
        credentials=None,
        mcp_info={"server_name": "https://example.com/b"},
        health_check_error="raw",
    )

    shown: Final = submission_shown(_submitted(), frozenset({READ}), today=today)

    assert (shown.server_name, shown.alias, shown.mcp_info, shown.health_check_error, shown.url) == (
        today.server_name,
        today.alias,
        today.mcp_info,
        "raw",
        URL,
    )


async def test_a_reviewer_approves_a_server_that_sets_only_what_they_are_shown() -> None:
    plain: Final = _submitted(
        auth_type="bearer_token",
        description="about",
        instructions="use it",
        allowed_tools=["search"],
        tool_name_to_description={"a": "b"},
        mcp_info={"server_name": "srv", "description": None, "tool_allowlist_enforced": True},
        timeout=5.0,
        rpm=2,
        source_url="https://example.com/source",
        available_on_public_internet=False,
    )

    assert await _refusal(plain, _holder(READ, APPROVE)) is None


@pytest.mark.parametrize(
    "permissions, status, url",
    [
        ((READ,), "pending_review", URL),
        ((READ, SETTINGS), "pending_review", URL),
        ((READ, SETTINGS), "active", "https://mcp.example.com"),
        ((READ,), "rejected", None),
        ((APPROVE, SETTINGS), "pending_review", None),
    ],
)
def test_a_reviewer_sees_the_address_while_it_waits(
    permissions: tuple[Permission, ...], status: str, url: str | None
) -> None:
    shown: Final = submission_shown(_submitted(approval_status=status), frozenset(permissions))

    assert shown.url == url
    assert shown.credentials is None
    assert "zq-" not in str(shown)


@pytest.mark.parametrize(
    "address",
    [KEYED, "https://mcp.example.com/mcp?key=zq-query", "https://zq-login@mcp.example.com/mcp"],
)
async def test_an_address_that_cannot_be_shown_whole_is_an_admins_to_approve(address: str) -> None:
    submitted: Final = _submitted(url=address)

    assert submission_shown(submitted, frozenset({READ, SETTINGS})).url == "https://mcp.example.com"
    assert await _refusal(submitted, _holder(READ, APPROVE, SETTINGS)) == ADMIN_ONLY


PLAIN: Final = [
    "",
    "/",
    "/mcp",
    "/mcp/",
    "/sse",
    "/v1/mcp",
    "/v999",
    "/api/mcp",
    "/http/stream",
    "/server/message",
    "/servers/messages",
]
_DIGEST: Final = hashlib.sha256(b"the opaque part of an address").digest()
_BASE64URL: Final = base64.urlsafe_b64encode(_DIGEST).decode().rstrip("=")
COULD_BE_A_KEY: Final = {
    "zapier": f"/api/mcp/s/{_BASE64URL}/mcp",
    "uuid": f"/{uuid.UUID(bytes=_DIGEST[:16])}/mcp",
    "hex": f"/{_DIGEST.hex()[:20]}",
    "base64url": f"/{_BASE64URL[:16]}",
    "word-outside-the-list": "/ferries",
    "words-joined": "/mcp-server",
    "long-version": "/v1234",
    "capital": "/Mcp",
    "digit": "/mcp2",
    "percent": "/m%63p",
    "empty-segment": "//mcp",
}


@pytest.mark.parametrize("path", PLAIN)
async def test_a_path_that_cannot_be_a_key_is_shown_and_may_be_approved(path: str) -> None:
    address: Final = f"https://mcp.example.com{path}"

    assert submission_shown(_submitted(url=address), frozenset({READ})).url == address
    assert await _refusal(_submitted(url=address), _holder(READ, APPROVE)) is None


@pytest.mark.parametrize("path", COULD_BE_A_KEY.values(), ids=COULD_BE_A_KEY.keys())
async def test_a_path_that_could_be_a_key_is_hidden_and_a_proxy_admins_to_approve(path: str) -> None:
    submitted: Final = _submitted(url=f"https://mcp.example.com{path}")

    assert submission_shown(submitted, frozenset({READ, SETTINGS})).url == "https://mcp.example.com"
    assert await _refusal(submitted, _holder(READ, APPROVE, SETTINGS)) == ADMIN_ONLY
    assert await _refusal(submitted, _holder(READ, APPROVE), approving=False) is None


SETTINGS_IN_FORCE: Final[dict[str, object]] = {
    "server_name": "other",
    "alias": "other",
    "description": "about",
    "url": KEYED,
    "spec_path": "/srv/spec.json",
    "transport": "sse",
    "auth_type": "api_key",
    "credentials": {"client_secret": "zq-secret"},
    "instructions": "use it",
    "mcp_access_groups": ["group"],
    "allowed_tools": ["search"],
    "tool_name_to_display_name": {"a": "b"},
    "tool_name_to_description": {"a": "b"},
    "pinned_tools": {"a": {"description": "zq-pinned", "input_schema": {}}},
    "extra_headers": ["X-Caller"],
    "mcp_info": {"zq-note": "zq-info"},
    "static_headers": {"X-Station": "zq-header"},
    "env_vars": [{"name": "WHO", "value": "zq-variable"}],
    "command": "zq-command",
    "args": ["zq-arg"],
    "env": {"NAME": "zq-env"},
    "issuer": "https://login.example.com/zq-issuer",
    "authorization_url": "https://login.example.com/zq-authorize",
    "token_url": "https://login.example.com/zq-token",
    "registration_url": "https://login.example.com/zq-register",
    "oauth2_flow": "authorization_code",
    "token_exchange_endpoint": "https://login.example.com/zq-exchange",
    "audience": "audience",
    "subject_token_type": "urn:example:token",
    "token_exchange_profile": "entra_obo",
    "allow_all_keys": True,
    "available_on_public_internet": False,
    "delegate_auth_to_upstream": True,
    "oauth_passthrough": True,
    "dcr_bridge": True,
    "per_server_oauth_discovery": True,
    "oauth_identity_binding": {"issuer": "https://idp.example.com", "audiences": ["gateway"]},
    "forward_client_meta": True,
    "is_byok": True,
    "byok_description": ["your key"],
    "byok_api_key_help_url": "https://example.com/help",
    "source_url": "https://example.com/source",
    "timeout": 5.0,
    "max_concurrent_requests": 2,
    "rpm": 2,
    "events": {"enabled": True},
}


@pytest.mark.parametrize("name", sorted(SETTINGS_IN_FORCE))
async def test_each_setting_is_shown_or_needs_a_proxy_admin(name: str) -> None:
    submitted: Final = _submitted(**{name: SETTINGS_IN_FORCE[name]})
    held: Final = frozenset({READ, SETTINGS})

    refused: Final = await _refusal(submitted, _holder(READ, APPROVE, SETTINGS))

    assert refused == ADMIN_ONLY or getattr(submission_shown(submitted, held), name) == getattr(submitted, name)


def test_without_the_read_permission_todays_answer_is_returned_unchanged() -> None:
    today: Final = _submitted(health_check_error="raw")

    assert submission_shown(_submitted(), frozenset({APPROVE}), today=today) is today
