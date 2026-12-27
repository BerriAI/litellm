import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import Final

import pytest
from fastapi import HTTPException
from hypothesis import given
from hypothesis import strategies as st

from litellm.proxy._types import LiteLLM_MCPServerTable, LitellmUserRoles, UpdateMCPServerRequest, UserAPIKeyAuth
from litellm.proxy.management.roles.authorize import held, require
from litellm.proxy.management.roles.permissions import NeedsPermissions, NeedsProxyAdmin, Permission
from litellm.proxy.mcp_server.role_view import server_shown
from litellm.proxy.mcp_server.role_writes import RoleEdit, prepare_role_edit

pytestmark = pytest.mark.usefixtures("row_stores")

LIMITS: Final = Permission.MCP_SERVER_LIMITS_UPDATE
METADATA: Final = Permission.MCP_SERVER_METADATA_UPDATE
CONNECTION: Final = Permission.MCP_SERVER_CONNECTION_UPDATE
READ: Final = Permission.MCP_SERVER_READ
ADMIN_ONLY: Final = "Only a proxy admin can do this. No role includes it."
NOW: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _holder(*permissions: Permission) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.INTERNAL_USER).with_role_permissions(
        frozenset(permissions)
    )


def _stored(**fields: object) -> LiteLLM_MCPServerTable:
    return LiteLLM_MCPServerTable.model_validate(
        {"server_id": "s", "transport": "http", "approval_status": "active", "updated_at": NOW, **fields}
    )


class _ServerTable:
    """The rows the next reads answer with. A read with none left fails the test."""

    def __init__(self) -> None:
        self.rows: Final[list[LiteLLM_MCPServerTable | None]] = []

    async def find_unique(self, **_: object) -> LiteLLM_MCPServerTable | None:
        return self.rows.pop(0)


class _Database:
    """The database as ``prepare_role_edit`` reads it. There is no reader, so a read from a replica fails."""

    def __init__(self) -> None:
        self.litellm_mcpservertable: Final = _ServerTable()
        self.writer_db: Final = self

    async def query_raw(self, query: str, *args: object) -> list[object]:
        return []  # no server here has accounts


@pytest.fixture
def database() -> _Database:
    return _Database()


@pytest.fixture
def reads(database: _Database) -> list[LiteLLM_MCPServerTable | None]:
    return database.litellm_mcpservertable.rows


def _reader(caller: UserAPIKeyAuth, today: bool) -> Callable[[LiteLLM_MCPServerTable], Awaitable[Mapping[str, object]]]:
    """What a GET shows: the role's view, or all of ``mcp_info`` to someone who sees the server without a role."""

    async def read(server: LiteLLM_MCPServerTable) -> Mapping[str, object]:
        if today:
            return server.mcp_info or {}
        return (server_shown(server, held(caller)).mcp_info or {}) if READ in held(caller) else {}

    return read


async def _prepare(
    caller: UserAPIKeyAuth, database: _Database | None = None, today: bool = False, **fields: object
) -> RoleEdit | None:
    payload: Final = UpdateMCPServerRequest.model_validate({"server_id": "s", **fields})
    return await prepare_role_edit(database, payload, frozenset(payload.fields_set()), caller, _reader(caller, today))


async def _refusal(caller: UserAPIKeyAuth, database: _Database | None = None, **fields: object) -> tuple[int, str]:
    with pytest.raises(HTTPException) as refused:
        await _prepare(caller, database, **fields)
    return refused.value.status_code, refused.value.detail["error"]


def test_require_names_what_is_missing() -> None:
    caller: Final = _holder(LIMITS)
    with pytest.raises(HTTPException) as missing:
        require(caller, NeedsPermissions(frozenset({METADATA, CONNECTION, LIMITS})))
    with pytest.raises(HTTPException) as admin_only:
        require(caller, NeedsProxyAdmin())

    require(caller, NeedsPermissions(frozenset({LIMITS})))
    require(UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN), NeedsProxyAdmin())
    assert (missing.value.status_code, missing.value.detail) == (
        403,
        {"error": "Your roles do not include this. Missing: mcp.server.connection.update, mcp.server.metadata.update"},
    )
    assert (admin_only.value.status_code, admin_only.value.detail) == (403, {"error": ADMIN_ONLY})


@pytest.mark.parametrize(
    "caller",
    [
        UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.INTERNAL_USER),
        _holder(Permission.MCP_SERVER_READ, Permission.MCP_SERVER_CREATE),
    ],
    ids=["admin", "no-role", "no-edit-permission-used-here"],
)
async def test_without_a_role_to_use_nothing_is_read(caller: UserAPIKeyAuth, reads: list[object]) -> None:
    assert await _prepare(caller, url="https://example.com/mcp", transport="http") is None


@pytest.mark.parametrize(
    "sent, refusal",
    [
        ({"rpm": 1}, "Your roles do not include this. Missing: mcp.server.limits.update"),
        ({"description": "d", "rpm": 1}, "Your roles do not include this. Missing: mcp.server.limits.update"),
        ({"dcr_bridge": True}, "Only a proxy admin can change dcr_bridge. No role includes it."),
        (
            {"url": "https://example.com", "transport": "http", "rpm": 1},
            "Only a proxy admin can change transport, url. No role includes it.",
        ),
    ],
)
async def test_a_refusal_by_name_is_given_before_anything_stored_is_read(
    sent: dict[str, object], refusal: str, reads: list[object]
) -> None:
    assert await _refusal(_holder(METADATA), **sent) == (403, refusal)


async def test_an_unknown_server_is_mains_404(database: _Database, reads: list[LiteLLM_MCPServerTable | None]) -> None:
    reads.append(None)

    assert await _refusal(_holder(LIMITS), database, rpm=1) == (404, "MCP Server not found, passed server_id=s")


@pytest.mark.parametrize("state", ["pending_review", "rejected", "draft"])
async def test_a_server_that_is_not_active_needs_a_proxy_admin(
    state: str, database: _Database, reads: list[LiteLLM_MCPServerTable | None]
) -> None:
    reads.append(_stored(approval_status=state))

    assert await _refusal(_holder(LIMITS), database, rpm=1) == (403, ADMIN_ONLY)


async def test_clearing_all_of_mcp_info_needs_a_proxy_admin(
    database: _Database, reads: list[LiteLLM_MCPServerTable | None]
) -> None:
    reads.append(_stored(mcp_info={"description": "d"}))

    assert await _refusal(_holder(METADATA), database, mcp_info=None) == (403, ADMIN_ONLY)


async def test_a_row_with_no_revision_cannot_be_saved_conditionally(
    database: _Database,
    reads: list[LiteLLM_MCPServerTable | None],
) -> None:
    reads.append(_stored(updated_at=None))

    assert (await _refusal(_holder(LIMITS), database, rpm=1))[0] == 409


async def test_sent_info_is_laid_over_the_stored_info(
    database: _Database, reads: list[LiteLLM_MCPServerTable | None]
) -> None:
    kept: Final = {"mcp_server_cost_info": {"default_cost_per_query": 1.0}, "logo_url": "a", "private_note": "n"}
    reads.append(_stored(mcp_info={**kept, "description": "old"}))

    edit: Final = await _prepare(_holder(METADATA), database, mcp_info={"description": "new"})

    assert edit is not None
    assert edit.payload.mcp_info == {**kept, "description": "new"}
    edit.check(edit.stored, _stored(mcp_info=edit.payload.mcp_info))
    with pytest.raises(HTTPException):
        edit.check(edit.stored, _stored(mcp_info={**kept, "private_note": "changed"}))


@pytest.mark.parametrize("name", ["server_name", "description", "logo_url"])
@pytest.mark.parametrize("value", [7, False, ["a"], {"a": "b"}], ids=str)
async def test_a_role_saves_only_text_where_text_is_listed(
    name: str, value: object, database: _Database, reads: list[object]
) -> None:
    reads.append(_stored(mcp_info={}))

    assert await _refusal(_holder(METADATA), database, mcp_info={name: value}) == (
        400,
        f"mcp_info.{name} must be text or null.",
    )


async def test_a_save_made_since_the_read_answers_409_before_the_permissions_are_judged(
    database: _Database, reads: list[object]
) -> None:
    reads.append(_stored(mcp_info={"description": "old"}))
    edit: Final = await _prepare(_holder(METADATA), database, mcp_info={"description": "mine"})
    assert edit is not None
    theirs: Final = _stored(mcp_info={"description": "old", "private_note": "theirs"}).model_copy(
        update={"updated_at": datetime(2030, 1, 1, tzinfo=timezone.utc)}
    )

    with pytest.raises(HTTPException) as refused:
        edit.check(theirs, _stored(mcp_info=edit.payload.mcp_info))

    assert refused.value.status_code == 409


@pytest.mark.parametrize("key", ["private_note", "mcp_server_cost_info"])
async def test_an_info_key_no_role_may_change_needs_a_proxy_admin(
    key: str, database: _Database, reads: list[object]
) -> None:
    reads.append(_stored(mcp_info={}))

    assert await _refusal(_holder(METADATA), database, mcp_info={key: {}}) == (
        403,
        "Only a proxy admin can do this. No role includes it.",
    )


async def test_someone_who_sees_the_server_without_the_read_permission_sends_it_back(
    database: _Database, reads: list[object]
) -> None:
    info: Final = {"description": "old", "mcp_server_cost_info": {"default_cost_per_query": 0.5}}
    reads.append(_stored(mcp_info=info))
    edit: Final = await _prepare(_holder(METADATA), database, True, mcp_info=info)

    assert edit is not None
    assert not edit.writes


async def test_a_whole_number_sent_back_without_its_point_is_unchanged(
    database: _Database, reads: list[object]
) -> None:
    stored: Final = {"mcp_server_cost_info": {"default_cost_per_query": 1.0, "tool_name_to_cost_per_query": {"a": 2.0}}}
    reads.append(_stored(mcp_info=stored))
    sent: Final = {"mcp_server_cost_info": {"default_cost_per_query": 1, "tool_name_to_cost_per_query": {"a": 2}}}
    edit: Final = await _prepare(_holder(METADATA, READ), database, mcp_info=sent)

    assert edit is not None
    assert not edit.writes
    assert json.dumps(edit.payload.mcp_info) == json.dumps(stored)


async def test_a_key_added_as_null_is_a_change(database: _Database, reads: list[object]) -> None:
    reads.append(_stored(mcp_info={}))
    caller: Final = _holder(LIMITS, READ)

    assert await _refusal(caller, database, mcp_info={"description": None}) == (
        403,
        "Your roles do not include this. Missing: mcp.server.metadata.update",
    )


@pytest.mark.parametrize(
    "held_by_caller, outcome",
    [((METADATA, READ), {"server_name"}), ((LIMITS, READ), "Missing: mcp.server.metadata.update")],
)
@pytest.mark.parametrize("guess", ["https://a.example.com/mcp", "https://b.example.com/mcp"], ids=["right", "wrong"])
async def test_a_guessed_address_is_answered_like_any_other(
    held_by_caller: tuple[Permission, ...], outcome: object, guess: str
) -> None:
    stored: Final = {"server_name": "https://a.example.com/mcp"}
    answer: Final = await _answer(frozenset(held_by_caller), stored, {"server_name": guess}, False)

    if isinstance(outcome, str):
        assert answer == (403, f"Your roles do not include this. {outcome}")
    else:
        assert isinstance(answer, frozenset) and answer <= outcome


_INFO_KEYS: Final = ("server_name", "description", "logo_url", "mcp_server_cost_info", "is_public", "private_note")
_READABLE: Final = frozenset(_INFO_KEYS) - {"private_note"}
_VALUES: Final = st.one_of(st.none(), st.booleans(), st.integers(0, 1), st.sampled_from([1.0, "", "a"]))
_INFOS: Final = st.dictionaries(st.sampled_from(_INFO_KEYS), _VALUES, max_size=3)
_HELD: Final = st.frozensets(st.sampled_from([LIMITS, METADATA, READ]))


def _written(info: Mapping[str, object], key: str) -> str | None:
    """Whole floats and integers of one value are the same; booleans are not numbers."""
    if key not in info:
        return None
    value: Final = info[key]
    return json.dumps(int(value) if isinstance(value, float) and value.is_integer() else value)


async def _answer(
    held_by_caller: frozenset[Permission], stored: Mapping[str, object], sent: Mapping[str, object], today: bool
) -> object:
    """A refusal's status and text, or the keys of ``mcp_info`` the save would change."""
    database: Final = _Database()
    database.litellm_mcpservertable.rows.append(_stored(mcp_info=stored))
    try:
        edit: Final = await _prepare(_holder(*held_by_caller), database, today, mcp_info=sent)
        if edit is None:
            return None
        if not edit.writes:
            return frozenset()
        saved: Final = _stored(mcp_info=edit.payload.mcp_info)
        edit.check(edit.stored, saved)
    except HTTPException as refused:
        return refused.status_code, refused.detail["error"]
    after: Final = saved.mcp_info or {}
    return frozenset(key for key in stored.keys() | after.keys() if _written(stored, key) != _written(after, key))


async def _what_is_read(
    held_by_caller: frozenset[Permission], stored: Mapping[str, object], today: bool
) -> Mapping[str, object]:
    return await _reader(_holder(*held_by_caller), today)(_stored(mcp_info=stored))


@given(held_by_caller=_HELD, stored=_INFOS, today=st.booleans())
def test_sending_back_what_was_read_is_accepted_and_writes_nothing(
    held_by_caller: frozenset[Permission], stored: dict[str, object], today: bool
) -> None:
    shown: Final = asyncio.run(_what_is_read(held_by_caller, stored, today))

    assert asyncio.run(_answer(held_by_caller, stored, shown, today)) in (None, frozenset())


@given(held_by_caller=_HELD, stored=_INFOS, sent=_INFOS, today=st.booleans())
def test_an_accepted_save_changes_only_what_the_permissions_cover(
    held_by_caller: frozenset[Permission], stored: dict[str, object], sent: dict[str, object], today: bool
) -> None:
    answer: Final = asyncio.run(_answer(held_by_caller, stored, sent, today))

    if isinstance(answer, frozenset):
        assert answer <= ({"server_name", "description", "logo_url"} if METADATA in held_by_caller else set())


@given(held_by_caller=_HELD, stored=_INFOS, other=_INFOS, sent=_INFOS)
def test_the_answer_does_not_tell_what_the_caller_cannot_read(
    held_by_caller: frozenset[Permission],
    stored: dict[str, object],
    other: dict[str, object],
    sent: dict[str, object],
) -> None:
    readable: Final = _READABLE if READ in held_by_caller else frozenset()
    alike: Final = {
        **{key: value for key, value in other.items() if key not in readable},
        **{key: value for key, value in stored.items() if key in readable},
    }
    first: Final = asyncio.run(_answer(held_by_caller, stored, sent, False))
    second: Final = asyncio.run(_answer(held_by_caller, alike, sent, False))

    assert isinstance(first, frozenset) == isinstance(second, frozenset)
    if not isinstance(first, frozenset):
        assert first == second


async def test_the_kind_of_server_is_judged_before_the_save_and_again_at_it(
    database: _Database, reads: list[LiteLLM_MCPServerTable | None]
) -> None:
    caller: Final = _holder(CONNECTION)
    sent: Final = UpdateMCPServerRequest(server_id="s", timeout=9)
    fields: Final = frozenset(sent.fields_set())
    own: Final = _stored(transport="stdio", command="python")
    remote: Final = _stored()
    reads.extend((own, remote))

    with pytest.raises(HTTPException) as before_the_save:
        await prepare_role_edit(database, sent, fields, caller, _reader(caller, False))
    edit: Final = await prepare_role_edit(database, sent, fields, caller, _reader(caller, False))
    assert edit is not None
    with pytest.raises(HTTPException) as at_the_save:
        edit.check(own, own)

    assert [before_the_save.value.status_code, at_the_save.value.status_code] == [403, 403]
