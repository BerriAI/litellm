import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Final

import pytest
from fastapi import HTTPException
from hypothesis import given, settings
from hypothesis import strategies as st
from litellm_enterprise.enterprise_callbacks.send_emails.base_email import BaseEmailLogger

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    InvitationModel,
    InvitationNew,
    LiteLLM_UserTable,
    LitellmUserRoles,
    NewUserRequest,
    NewUserResponse,
    UserAPIKeyAuth,
)
from litellm.proxy.hooks.user_management_event_hooks import UserManagementEventHooks
from litellm.proxy.management_helpers import user_invitation
from litellm.types.integrations.slack_alerting import WebhookEvent

pytestmark = pytest.mark.usefixtures("row_stores")

# Far enough either side of any real clock that the test does not depend on it.
LONG_AGO: Final = datetime(2000, 1, 1, tzinfo=timezone.utc)
FAR_AHEAD: Final = datetime(9999, 1, 1, tzinfo=timezone.utc)


def _invitation(maker: str = "someone", *, accepted: bool = False, expires_at: datetime = FAR_AHEAD) -> InvitationModel:
    return InvitationModel(
        id=f"made-by-{maker}",
        user_id="ada",
        is_accepted=accepted,
        accepted_at=None,
        expires_at=expires_at,
        created_at=LONG_AGO,
        created_by=maker,
        updated_at=LONG_AGO,
        updated_by=maker,
    )


@dataclass(slots=True)
class FakeInvitationDatabase:
    """A database where ``holders`` hold a role. It records who each invitation was made by."""

    holders: frozenset[str] = frozenset({"ada"})
    failure: Exception | None = None
    made_by: tuple[str, ...] = ()
    newest: InvitationModel | None = None

    @asynccontextmanager
    async def tx(self) -> AsyncIterator["FakeInvitationDatabase"]:
        yield self

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        if self.failure is not None:
            raise self.failure
        if "LiteLLM_RoleAssignment" in query and args:
            return [{"held": 1}] if args[0] in self.holders else []
        return [{"ready": 1}]

    @property
    def litellm_invitationlink(self) -> "FakeInvitationDatabase":
        return self

    async def find_first(self, where: Mapping[str, object], order: Mapping[str, str]) -> InvitationModel | None:
        return self.newest

    async def create(self, data: Mapping[str, object]) -> InvitationModel:
        self.made_by = (*self.made_by, str(data["created_by"]))
        return _invitation(str(data["created_by"]))


class FakeUserTable:
    async def find_unique(self, where: Mapping[str, object], include: object = None) -> LiteLLM_UserTable:
        return LiteLLM_UserTable(user_id=str(where["user_id"]))


@dataclass(slots=True)
class FakeUserDatabase:
    litellm_usertable: FakeUserTable = field(default_factory=FakeUserTable)


@dataclass(slots=True)
class FakeClient:
    db: FakeInvitationDatabase
    writer_db: FakeUserDatabase = field(default_factory=FakeUserDatabase)


class RecordingEmailLogger(BaseEmailLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: tuple[WebhookEvent, ...] = ()

    async def send_user_invitation_email(self, event: WebhookEvent) -> None:
        self.events = (*self.events, event)


def _install(monkeypatch: pytest.MonkeyPatch, database: FakeInvitationDatabase, roles: bool) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", FakeClient(database))
    if roles:
        monkeypatch.setenv("LITELLM_ENABLE_ROLES", "true")
    else:
        monkeypatch.delenv("LITELLM_ENABLE_ROLES", raising=False)


def _caller(role: LitellmUserRoles | None, user_id: str = "olive") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id=user_id, user_role=role)


async def _invite(who: UserAPIKeyAuth, invitee: str = "ada") -> object:
    return await user_invitation.create_invitation_for_user(InvitationNew(user_id=invitee), who)


@pytest.mark.parametrize(
    "role", [LitellmUserRoles.ORG_ADMIN, LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, None]
)
@pytest.mark.asyncio
async def test_only_a_proxy_admin_invites_a_role_holder(
    monkeypatch: pytest.MonkeyPatch, role: LitellmUserRoles | None
) -> None:
    database: Final = FakeInvitationDatabase()
    _install(monkeypatch, database, roles=True)

    with pytest.raises(HTTPException) as refused:
        await _invite(_caller(role))

    assert (refused.value.status_code, refused.value.detail) == (
        403,
        {"error": "Only a proxy admin may invite a role holder."},
    )
    assert database.made_by == ()


@pytest.mark.parametrize(
    "roles, role, invitee",
    [
        (True, LitellmUserRoles.PROXY_ADMIN, "ada"),
        (True, LitellmUserRoles.ORG_ADMIN, "bob"),
        (False, LitellmUserRoles.ORG_ADMIN, "ada"),
        (False, None, "ada"),
    ],
)
@pytest.mark.asyncio
async def test_every_other_invitation_is_made_as_before(
    monkeypatch: pytest.MonkeyPatch, roles: bool, role: LitellmUserRoles | None, invitee: str
) -> None:
    database: Final = FakeInvitationDatabase()
    _install(monkeypatch, database, roles=roles)

    await _invite(_caller(role), invitee)

    assert database.made_by == ("olive",)


@pytest.mark.asyncio
async def test_roles_off_asks_the_database_nothing_new(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = FakeInvitationDatabase(failure=ConnectionError("a role query ran"))
    _install(monkeypatch, database, roles=False)

    await _invite(_caller(LitellmUserRoles.ORG_ADMIN))

    assert database.made_by == ("olive",)


@pytest.mark.asyncio
async def test_a_failed_role_read_makes_no_invitation(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = FakeInvitationDatabase(failure=ConnectionError("away"))
    _install(monkeypatch, database, roles=True)

    with pytest.raises(HTTPException) as failed:
        await _invite(_caller(LitellmUserRoles.ORG_ADMIN))

    assert (failed.value.status_code, database.made_by) == (500, ())


STATE: Final = st.sampled_from([None, "open", "accepted", "expired"])


def _in_state(state: str | None, maker: str) -> InvitationModel | None:
    if state is None:
        return None
    return _invitation(maker, accepted=state == "accepted", expires_at=LONG_AGO if state == "expired" else FAR_AHEAD)


@given(roles=st.booleans(), admin=st.booleans(), holds=st.booleans(), seen=STATE, stored=STATE)
@settings(max_examples=100, deadline=None)
@pytest.mark.asyncio
async def test_which_invitation_a_welcome_mail_links_to(
    roles: bool, admin: bool, holds: bool, seen: str | None, stored: str | None
) -> None:
    latest: Final = _in_state(seen, "read-by-the-mail")
    newest: Final = _in_state(stored, "stored-now")
    database: Final = FakeInvitationDatabase(holders=frozenset({"ada"} if holds else ()), newest=newest)
    with pytest.MonkeyPatch.context() as monkeypatch:
        _install(monkeypatch, database, roles=roles)
        try:
            linked: object = await user_invitation.welcome_mail_invitation(
                invitee="ada", invited_by_proxy_admin="root" if admin else None, latest=latest
            )
        except HTTPException as refused:
            linked = refused.status_code

    if not roles:
        assert linked is latest if latest is not None else database.made_by == ("ada",)
    elif admin:
        assert linked is latest if seen == "open" else database.made_by == ("root",)
    elif holds:
        assert (linked, database.made_by) == (403, ())
    elif newest is not None:
        assert linked is newest
        assert database.made_by == ()
    else:
        assert database.made_by == ("ada",)


@pytest.mark.parametrize(
    "role, carried",
    [(LitellmUserRoles.PROXY_ADMIN, "olive"), (LitellmUserRoles.ORG_ADMIN, None), (None, None)],
)
@pytest.mark.asyncio
async def test_a_welcome_mail_carries_the_proxy_admin_who_sent_it_and_never_shows_them(
    monkeypatch: pytest.MonkeyPatch, role: LitellmUserRoles | None, carried: str | None
) -> None:
    mail: Final = RecordingEmailLogger()
    monkeypatch.setattr(litellm, "callbacks", [mail])

    await UserManagementEventHooks.async_send_user_invitation_email(
        NewUserRequest(send_invite_email=True),
        NewUserResponse(user_id="ada", key="stub-key"),
        _caller(role),
    )

    assert mail.events[0].invited_by_proxy_admin == carried
    shown: Final = (str(mail.events[0]), mail.events[0].model_dump_json(), json.dumps(mail.events[0], default=str))
    assert not any("invited_by" in text for text in shown)
