"""A role's save through the real route: validation, merge and the write all run, and only the database is faked."""

import asyncio
import json
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from functools import reduce
from typing import Final, TypeVar

import pytest
from fastapi import HTTPException
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_MCPServerTable, LitellmUserRoles, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management_endpoints import mcp_management_endpoints as endpoints
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.mcp_server.mcp_toolset import MCPToolset, NewMCPToolsetRequest

_Test = TypeVar("_Test", bound=Callable[..., None])
SALT: Final = "unit-test-salt"
NOW: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
_JSON_COLUMNS: Final = frozenset(
    {
        "credentials",
        "mcp_info",
        "env_vars",
        "static_headers",
        "tool_name_to_display_name",
        "tool_name_to_description",
        "events",
    }
)
WRITES: Final = frozenset(
    {
        Permission.MCP_SERVER_LIMITS_UPDATE,
        Permission.MCP_SERVER_METADATA_UPDATE,
        Permission.MCP_SERVER_CONNECTION_UPDATE,
    }
)
READS: Final = frozenset({Permission.MCP_SERVER_READ, Permission.MCP_SERVER_CONFIG_READ})


def _as_stored(data: Mapping[str, object]) -> dict[str, object]:
    """As Postgres keeps them: a JSON column written as text is read back decoded."""
    return {
        name: json.loads(value) if name in _JSON_COLUMNS and isinstance(value, str) else value
        for name, value in data.items()
    }


class _Row:
    def __init__(self, data: Mapping[str, object]) -> None:
        self.__dict__.update(data)

    def model_dump(self, **_: object) -> dict[str, object]:
        return dict(self.__dict__)


class _Servers:
    def __init__(self, row: dict[str, object]) -> None:
        self.row: Final = row

    async def find_unique(self, **_: object) -> _Row:
        return _Row(self.row)

    async def update_many(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        assert where["updated_at"] == self.row["updated_at"]
        self.row.update(_as_stored(data), updated_at=NOW + timedelta(seconds=1))
        return 1

    async def update(self, *, data: Mapping[str, object], **_: object) -> _Row:
        self.row.update(_as_stored(data))
        return _Row(self.row)

    async def find_many(self, **_: object) -> list[object]:
        return []


class _Empty:
    """Every other table and raw query: nothing there."""

    def __getattr__(self, name: str) -> object:
        async def nothing(*_: object, **__: object) -> object:
            return [] if name in ("find_many", "query_raw") else None

        return nothing


class _Database:
    def __init__(self, row: dict[str, object]) -> None:
        self.litellm_mcpservertable: Final = _Servers(row)
        self.writer_db: Final = self
        self.db: Final = self

    def tx(self, **_: object) -> "_Database":
        return self

    async def __aenter__(self) -> "_Database":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def query_raw(self, *_: object) -> list[object]:
        return []

    async def execute_raw(self, *_: object) -> int:
        return 0

    def __getattr__(self, _: str) -> _Empty:
        return _Empty()


def _row_of(secret: str, shown: Mapping[str, object]) -> dict[str, object]:
    """A stored server whose hidden parts all hold ``secret``."""
    address: Final = f"https://example.com/{secret}"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LITELLM_SALT_KEY", SALT)
        variable: Final = str(encrypt_value_helper(secret))
    return dict(
        LiteLLM_MCPServerTable.model_validate(
            {
                "server_id": "s",
                "server_name": "weather",
                "alias": "weather",
                "transport": "http",
                "auth_type": "api_key",
                "url": address,
                "issuer": address,
                "token_url": address,
                "credentials": {"auth_value": secret, "upstream_token_header": f"X-{secret}", "audience": secret},
                "static_headers": {"X-Key": secret},
                "env_vars": [{"name": "TOKEN", "value": variable, "scope": "global"}],
                "mcp_info": {"private_note": secret},
                "approval_status": "active",
                "updated_at": NOW,
                **shown,
            }
        ).model_dump()
    )


SHOWN: Final = st.fixed_dictionaries(
    {},
    optional={
        "description": st.sampled_from(["", "d"]),
        "rpm": st.sampled_from([None, 1]),
        "allowed_tools": st.sampled_from([[], ["a"]]),
        "alias": st.sampled_from([None, "weather"]),
    },
)
_SECRETS: Final = ("aaa", "bbb")
_GUESSES: Final = (
    None,
    "",
    [],
    {},
    "[hidden]",
    *_SECRETS,
    *(f"https://example.com/{secret}" for secret in _SECRETS),
    "https://example.com",
    *(f"X-{secret}" for secret in _SECRETS),
    {"X-Key": "aaa"},
    {"upstream_token_header": "X-aaa"},
    {"audience": "new"},
    [{"name": "TOKEN", "value": "", "scope": "user"}],
)
_WANTED: Final[Mapping[str, tuple[object, ...]]] = {
    "rpm": (None, 5),
    "max_concurrent_requests": (None, 5),
    "description": (None, "new"),
    "tool_name_to_description": (None, {"a": "b"}),
    "allowed_tools": (None, [], ["b"]),
    "instructions": (None, "do this"),
    "timeout": (None, 9.0),
    "forward_client_meta": (True, False),
    "byok_description": ([], ["key"]),
    "byok_api_key_help_url": (None, "https://example.com/help"),
    "source_url": (None, "https://example.com/source"),
    "events": (None, {}, {"enabled": True}),
    "mcp_info": ({"description": "new"}, {"tool_allowlist_enforced": True}),
}
_FIELDS: Final = sorted(UpdateMCPServerRequest.model_fields.keys() - {"server_id"})


@st.composite
def _requests(draw: st.DrawFn) -> dict[str, object]:
    """Mostly fields a role may change, at times with any other field and a value that may be what is hidden."""
    wanted: Final = draw(st.lists(st.sampled_from(sorted(_WANTED)), max_size=3, unique=True))
    others: Final = draw(st.lists(st.sampled_from(_FIELDS), max_size=1 if wanted else 2, min_size=0 if wanted else 1))
    return {
        **{name: draw(st.sampled_from(_WANTED[name])) for name in wanted},
        **{name: draw(st.sampled_from(_GUESSES)) for name in others},
    }


def _discovered(issuer: str) -> MCPServer:
    return MCPServer.model_validate(
        {
            "server_id": "s",
            "name": "weather",
            "url": "https://api.githubcopilot.com/mcp/",
            "transport": "http",
            "auth_type": "oauth2",
            "oauth2_flow": "authorization_code",
            "issuer": issuer,
        }
    )


def _save(row: dict[str, object], sent: Mapping[str, object], held: frozenset[Permission]) -> tuple[int, object]:
    """The status and body of a save by someone who holds these permissions. ``row`` is written in place."""
    payload: Final = UpdateMCPServerRequest.model_validate({"server_id": "s", **sent})
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LITELLM_SALT_KEY", SALT)
        patch.setattr(proxy_server, "prisma_client", _Database(row))
        # Discovery found the stored issuer, so main drops it from a save that hands it back.
        patch.setitem(endpoints.global_mcp_server_manager.registry, "s", _discovered(str(row["issuer"])))
        try:
            answer: Final = asyncio.run(
                endpoints.edit_mcp_server(
                    payload=payload,
                    user_api_key_dict=UserAPIKeyAuth(
                        user_id="u", user_role=LitellmUserRoles.INTERNAL_USER
                    ).with_role_permissions(held),
                    litellm_changed_by=None,
                )
            )
        except HTTPException as refused:
            return refused.status_code, refused.detail
    return 202, answer.model_dump(exclude={"updated_at", "updated_by"})


def _outcome(row: dict[str, object], sent: Mapping[str, object], *, reads: bool = True) -> tuple[int, object]:
    try:
        return _save(row, sent, WRITES | READS if reads else WRITES)
    except ValidationError:
        assume(False)
        raise


_SEARCH: Final = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# Requests that once lost a hidden value, or told whether a guess at one was right.
_KNOWN: Final = (
    {"issuer": "https://example.com/aaa"},
    {"credentials": {"upstream_token_header": "X-aaa"}},
    {"credentials": {"audience": "new"}},
    {"static_headers": {"X-Key": "aaa"}},
    {"env_vars": [{"name": "TOKEN", "value": "", "scope": "user"}]},
    {"server_name": "weather", "instructions": "do this"},
)


def _known(**more: object) -> Callable[[_Test], _Test]:
    return lambda test: reduce(lambda stacked, sent: example(shown={}, sent=sent, **more)(stacked), _KNOWN, test)


@_SEARCH
@given(shown=SHOWN, sent=_requests(), reads=st.booleans())
@_known(reads=True)
def test_nobody_learns_what_a_hidden_value_is(shown: dict[str, object], sent: dict[str, object], reads: bool) -> None:
    first, second = (_outcome(_row_of(secret, shown), sent, reads=reads) for secret in _SECRETS)

    assert first == second


@_SEARCH
@given(shown=SHOWN, sent=_requests(), secret=st.sampled_from(_SECRETS))
@_known(secret="aaa")
def test_nothing_is_lost_that_the_request_did_not_send(
    shown: dict[str, object], sent: dict[str, object], secret: str
) -> None:
    before: Final = _row_of(secret, shown)
    row: Final = json.loads(json.dumps(before, default=str))
    row["updated_at"] = NOW
    original: Final = dict(row)

    status_code, _ = _outcome(row, sent)

    changed: Final = {name for name in original if row[name] != original[name]} - {"updated_at", "updated_by"}
    assert changed <= (sent.keys() & _WANTED.keys() if status_code == 202 else set())
    if status_code == 202 and "mcp_info" in sent:
        assert row["mcp_info"] == {**original["mcp_info"], **sent["mcp_info"]}


@pytest.mark.parametrize(
    "sent",
    [
        {"instructions": "do this"},
        {"allowed_tools": ["b"]},
        {"timeout": 9.0},
        {"mcp_info": {"tool_allowlist_enforced": True}},
    ],
    ids=str,
)
def test_the_connection_permission_saves_what_was_sent(sent: dict[str, object]) -> None:
    row: Final = _row_of("aaa", {})

    status_code, body = _save(row, sent, WRITES)

    assert status_code == 202, body
    ((name, value),) = sent.items()
    assert row[name] == ({"private_note": "aaa", **value} if name == "mcp_info" else value)


@pytest.mark.parametrize("field", ["issuer", "url", "credentials", "static_headers", "env_vars", "alias"])
def test_an_admins_field_is_refused_by_name_even_as_stored(field: str) -> None:
    row: Final = _row_of("aaa", {})

    status_code, body = _save(row, {field: row[field]}, WRITES | READS)

    assert (status_code, body) == (403, {"error": f"Only a proxy admin can change {field}. No role includes it."})


_GATEWAYS_OWN: Final[tuple[Mapping[str, object], ...]] = (
    {"transport": "stdio", "command": "python", "url": None},
    {"auth_type": "aws_sigv4"},
    {"spec_path": "/etc/spec.json"},
)


@pytest.mark.parametrize("stored", _GATEWAYS_OWN, ids=str)
@pytest.mark.parametrize(
    "sent",
    [{"allowed_tools": []}, {"timeout": 9.0}, {"mcp_info": {"tool_allowlist_enforced": False}}],
    ids=str,
)
def test_only_an_admin_changes_the_tools_of_a_server_with_the_gateways_power(
    stored: Mapping[str, object], sent: dict[str, object]
) -> None:
    row: Final = _row_of("aaa", stored)
    before: Final = dict(row)

    status_code, body = _save(row, sent, WRITES)

    assert (status_code, body) == (403, {"error": "Only a proxy admin can do this. No role includes it."})
    assert row == before


@pytest.mark.parametrize("sent", [{"rpm": 7}, {"description": "new"}], ids=str)
def test_limits_and_texts_of_such_a_server_are_still_a_roles_to_change(sent: dict[str, object]) -> None:
    status_code, body = _save(_row_of("aaa", _GATEWAYS_OWN[1]), sent, WRITES)

    assert status_code == 202, body


def _writer(user_id: str | None, team_id: str | None, role: LitellmUserRoles) -> UserAPIKeyAuth:
    granted: Final = frozenset() if role == LitellmUserRoles.PROXY_ADMIN else WRITES | {Permission.MCP_TOOLSET_CREATE}
    return UserAPIKeyAuth(user_id=user_id, team_id=team_id, key_alias="ci-bot", user_role=role).with_role_permissions(
        granted
    )


AUTHORS: Final = (
    ("u", "t", LitellmUserRoles.INTERNAL_USER, "u"),
    (None, "t", LitellmUserRoles.INTERNAL_USER, "t"),
    (None, None, LitellmUserRoles.INTERNAL_USER, "key:ci-bot"),
    (None, "t", LitellmUserRoles.PROXY_ADMIN, LITELLM_PROXY_ADMIN_NAME),
)


@pytest.mark.parametrize("user_id, team_id, role, author", AUTHORS)
def test_a_server_save_records_who_made_it(
    user_id: str | None, team_id: str | None, role: LitellmUserRoles, author: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: Final = _row_of("aaa", {})
    monkeypatch.setenv("LITELLM_SALT_KEY", SALT)
    monkeypatch.setattr(proxy_server, "prisma_client", _Database(row))
    monkeypatch.setitem(endpoints.global_mcp_server_manager.registry, "s", _discovered(str(row["issuer"])))

    asyncio.run(
        endpoints.edit_mcp_server(
            payload=UpdateMCPServerRequest.model_validate({"server_id": "s", "description": "new"}),
            user_api_key_dict=_writer(user_id, team_id, role),
            litellm_changed_by=None,
        )
    )

    assert row["updated_by"] == author


@pytest.mark.parametrize("user_id, team_id, role, author", AUTHORS)
def test_a_new_toolset_records_who_made_it(
    user_id: str | None, team_id: str | None, role: LitellmUserRoles, author: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: Final[list[str]] = []

    async def create(_client: object, payload: NewMCPToolsetRequest, touched_by: str) -> MCPToolset:
        recorded.append(touched_by)
        return MCPToolset(toolset_id="t", toolset_name=payload.toolset_name, tools=[], created_at=NOW)

    monkeypatch.setattr(proxy_server, "prisma_client", _Database(_row_of("aaa", {})))
    monkeypatch.setattr(endpoints, "create_mcp_toolset", create)

    asyncio.run(
        endpoints.add_mcp_toolset(
            payload=NewMCPToolsetRequest(toolset_name="mine", tools=[]),
            user_api_key_dict=_writer(user_id, team_id, role),
            litellm_changed_by=None,
        )
    )

    assert recorded == [author]
