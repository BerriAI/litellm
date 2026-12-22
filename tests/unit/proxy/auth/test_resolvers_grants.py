from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast

import httpx
import pytest
from fastapi import HTTPException

from litellm.proxy._types import (
    LiteLLM_TeamMembership,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    ProxyException,
)
from litellm.proxy.auth.auth_checks import (
    TeamNotFoundError,
    UserNotFoundError,
    forget_missing_team,
    forget_missing_user,
)
from litellm.proxy.auth.resolvers.grants import (
    GrantResolver,
    LookupDegraded,
    NotAMember,
    ResolvedGrants,
    RestrictedModelGrant,
    TeamGone,
    UnreadableModelGrant,
    UnrestrictedModelGrant,
    UserGone,
    UserLookup,
    UserModelGrant,
    raise_public,
    read_user_model_grant,
    user_models,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from tests.unit.proxy.rust_auth_stores import FakeTeamMembershipStore, RustAuthStores, install_rust_auth_stores

USER_ID = "user-1"
TEAM_ID = "team-1"

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


@pytest.mark.parametrize("user_exists", (True, False), ids=("created-on-another-worker", "still-missing"))
async def test_session_grants_recheck_a_recently_missing_user(
    user_exists: bool, monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.setattr("time.time", lambda: 1_700_000_000.0)
    user_id: Final = "session-user-after-miss"
    row: Final = LiteLLM_UserTable(user_id=user_id, user_role="internal_user")
    database: Final = cast("PrismaClient", SimpleNamespace(db=SimpleNamespace()))
    resolver: Final = GrantResolver(database, UserApiKeyCache())
    forget_missing_user(user_id)
    try:
        assert await resolver.resolve(UserLookup(user_id=user_id), team_id=None) == UserGone(user_id=user_id)
        if user_exists:
            rust_auth_stores.user.rows[user_id] = row.model_dump(mode="json")

        outcome: Final = await resolver.resolve(UserLookup(user_id=user_id), team_id=None)

        assert outcome == (ResolvedGrants(row, None, None, user_id) if user_exists else UserGone(user_id=user_id))
    finally:
        forget_missing_user(user_id)


@pytest.mark.parametrize("team_exists", (True, False), ids=("created-on-another-worker", "still-missing"))
async def test_session_grants_recheck_a_recently_missing_team(
    team_exists: bool, monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    monkeypatch.setattr("time.time", lambda: 1_700_000_000.0)
    user_id: Final = "session-user"
    team_id: Final = "session-team-after-miss"
    rust_auth_stores.user.rows[user_id] = LiteLLM_UserTable(
        user_id=user_id, user_role="internal_user", teams=[team_id]
    ).model_dump(mode="json")
    resolver: Final = GrantResolver(cast("PrismaClient", SimpleNamespace(db=SimpleNamespace())), UserApiKeyCache())
    forget_missing_team(team_id)
    try:
        assert await resolver.resolve(UserLookup(user_id=user_id), team_id=team_id) == TeamGone(team_id=team_id)
        if team_exists:
            rust_auth_stores.team.rows[team_id] = LiteLLM_TeamTableCachedObj(team_id=team_id)

        outcome: Final = await resolver.resolve(UserLookup(user_id=user_id), team_id=team_id)

        found: Final = outcome.team_object if isinstance(outcome, ResolvedGrants) else None
        assert (found.team_id if found is not None else outcome) == (
            team_id if team_exists else TeamGone(team_id=team_id)
        )
    finally:
        forget_missing_team(team_id)


class _Loaders:
    """Fake row readers standing in for the ``auth_checks`` loaders, recording every call they receive."""

    def __init__(self, *, user=None, team=None, membership=None, user_error=None, team_error=None):
        self._user = user
        self._team = team
        self._membership = membership
        self._user_error = user_error
        self._team_error = team_error
        self.user_calls = []
        self.team_calls = []
        self.membership_calls = []

    async def load_user(self, **kwargs):
        self.user_calls.append(kwargs)
        if self._user_error is not None:
            raise self._user_error
        return self._user

    async def load_team(self, **kwargs):
        self.team_calls.append(kwargs)
        if self._team_error is not None:
            raise self._team_error
        return self._team

    async def load_membership(self, **kwargs):
        self.membership_calls.append(kwargs)
        return self._membership

    def resolver(self) -> GrantResolver:
        return GrantResolver(
            object(),
            UserApiKeyCache(),
            load_user=self.load_user,
            load_team=self.load_team,
            load_membership=self.load_membership,
        )


def _user(teams=(TEAM_ID,), user_id=USER_ID) -> LiteLLM_UserTable:
    return LiteLLM_UserTable(user_id=user_id, user_role="internal_user", teams=list(teams), models=["gpt-5.5"])


def _team(models=("gpt-5.5",)) -> LiteLLM_TeamTableCachedObj:
    return LiteLLM_TeamTableCachedObj(team_id=TEAM_ID, team_alias="alias", models=list(models))


async def test_resolve_returns_live_rows_for_a_member():
    membership = LiteLLM_TeamMembership(user_id=USER_ID, team_id=TEAM_ID, spend=1.5)
    loaders = _Loaders(user=_user(), team=_team(models=("new-a", "new-b")), membership=membership)

    outcome = await loaders.resolver().resolve(UserLookup(user_id=USER_ID), team_id=TEAM_ID)

    assert outcome == ResolvedGrants(
        user_object=_user(),
        team_object=_team(models=("new-a", "new-b")),
        team_membership=membership,
        effective_user_id=USER_ID,
    )
    assert loaders.team_calls[0]["team_id"] == TEAM_ID
    assert loaders.membership_calls[0]["user_id"] == USER_ID
    assert loaders.membership_calls[0]["team_id"] == TEAM_ID


async def test_resolve_denies_a_user_removed_from_the_team_without_reading_the_team():
    loaders = _Loaders(user=_user(teams=("other-team",)), team=_team())

    outcome = await loaders.resolver().resolve(UserLookup(user_id=USER_ID), team_id=TEAM_ID)

    assert outcome == NotAMember(user_id=USER_ID, team_id=TEAM_ID)
    assert loaders.team_calls == []


async def test_resolve_reports_a_deleted_user():
    loaders = _Loaders(user_error=UserNotFoundError(user_id=USER_ID), team=_team())

    outcome = await loaders.resolver().resolve(UserLookup(user_id=USER_ID), team_id=TEAM_ID)

    assert outcome == UserGone(user_id=USER_ID)
    assert loaders.team_calls == []


async def test_resolve_reports_a_deleted_team():
    loaders = _Loaders(user=_user(), team_error=TeamNotFoundError(team_id=TEAM_ID))

    outcome = await loaders.resolver().resolve(UserLookup(user_id=USER_ID), team_id=TEAM_ID)

    assert outcome == TeamGone(team_id=TEAM_ID)


@pytest.mark.parametrize(
    "loaders",
    [
        _Loaders(user_error=Exception("No db connected")),
        _Loaders(user=_user(), team_error=HTTPException(status_code=500, detail="db timeout")),
    ],
    ids=["user-read-failed", "team-read-failed"],
)
async def test_resolve_marks_an_unreadable_row_as_degraded_not_denied(loaders):
    outcome = await loaders.resolver().resolve(UserLookup(user_id=USER_ID), team_id=TEAM_ID)

    assert isinstance(outcome, LookupDegraded)


async def test_resolve_without_a_team_skips_team_and_membership_reads():
    loaders = _Loaders(user=_user(teams=()))

    outcome = await loaders.resolver().resolve(UserLookup(user_id=USER_ID), team_id=None)

    assert outcome == ResolvedGrants(
        user_object=_user(teams=()), team_object=None, team_membership=None, effective_user_id=USER_ID
    )
    assert loaders.team_calls == []
    assert loaders.membership_calls == []


async def test_resolve_identity_reads_membership_under_the_matched_rows_id():
    legacy_uuid = "bb8ab11f-09aa-47ae-b063-6e80506ac3bc"
    loaders = _Loaders(user=_user(user_id=legacy_uuid))

    user_object, _membership, effective_user_id = await loaders.resolver().resolve_identity(
        UserLookup(user_id="matt@example.com", user_email="matt@example.com", sso_user_id="matt@example.com"),
        team_id=TEAM_ID,
    )

    assert user_object is not None and user_object.user_id == legacy_uuid
    assert effective_user_id == legacy_uuid
    assert loaders.membership_calls[0]["user_id"] == legacy_uuid
    assert loaders.user_calls[0]["user_email"] == "matt@example.com"


async def test_resolve_identity_without_a_user_id_reads_nothing():
    loaders = _Loaders(user=_user())

    outcome = await loaders.resolver().resolve_identity(UserLookup(user_id=None), team_id=TEAM_ID)

    assert outcome == (None, None, None)
    assert loaders.user_calls == []
    assert loaders.membership_calls == []


async def test_resolve_identity_lets_loader_errors_surface():
    loaders = _Loaders(user_error=UserNotFoundError(user_id=USER_ID))

    with pytest.raises(UserNotFoundError):
        await loaders.resolver().resolve_identity(UserLookup(user_id=USER_ID), team_id=None)


async def test_resolve_marks_a_membership_read_that_hits_a_db_outage_as_degraded(
    monkeypatch: pytest.MonkeyPatch,
):
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            team_membership=FakeTeamMembershipStore(
                rows={(USER_ID, TEAM_ID): httpx.ConnectError("All connection attempts failed")}
            )
        ),
    )
    loaders = _Loaders(user=_user(), team=_team())
    resolver = GrantResolver(
        cast("PrismaClient", object()),
        UserApiKeyCache(),
        load_user=loaders.load_user,
        load_team=loaders.load_team,
    )

    outcome = await resolver.resolve(UserLookup(user_id=USER_ID), team_id=TEAM_ID)

    assert isinstance(outcome, LookupDegraded)
    assert isinstance(outcome.error, httpx.ConnectError)


def test_raise_public_maps_a_deleted_user_to_401():
    with pytest.raises(ProxyException) as exc_info:
        raise_public(UserGone(user_id=USER_ID))
    assert exc_info.value.code == "401"
    assert USER_ID in exc_info.value.message


def test_raise_public_maps_a_removed_member_to_403():
    with pytest.raises(HTTPException) as exc_info:
        raise_public(NotAMember(user_id=USER_ID, team_id=TEAM_ID))
    assert exc_info.value.status_code == 403
    assert TEAM_ID in str(exc_info.value.detail)


def test_raise_public_maps_a_deleted_team_to_404():
    with pytest.raises(TeamNotFoundError) as exc_info:
        raise_public(TeamGone(team_id=TEAM_ID))
    assert exc_info.value.status_code == 404


@pytest.mark.parametrize(
    ("stored", "expected"),
    [(["gpt-5.5", "claude-opus-5"], ("gpt-5.5", "claude-opus-5")), ([], ()), ([{"not": "a model"}], ())],
    ids=["models", "empty", "unusable-column"],
)
def test_user_models_reads_the_column_as_a_tuple_of_names(stored, expected):
    assert user_models(LiteLLM_UserTable(user_id=USER_ID, models=stored)) == expected


@pytest.mark.parametrize(
    ("user_object", "expected"),
    [
        (None, UnreadableModelGrant()),
        (LiteLLM_UserTable(user_id=USER_ID, models=[]), UnrestrictedModelGrant()),
        (
            LiteLLM_UserTable(user_id=USER_ID, models=["gpt-5.5", "claude-opus-5"]),
            RestrictedModelGrant(models=("gpt-5.5", "claude-opus-5")),
        ),
        (LiteLLM_UserTable(user_id=USER_ID, models=[{"not": "a model"}]), UnreadableModelGrant()),
        (LiteLLM_UserTable(user_id=USER_ID, models=[123]), UnreadableModelGrant()),
        (LiteLLM_UserTable.model_construct(user_id=USER_ID, models=None), UnreadableModelGrant()),
        (LiteLLM_UserTable.model_construct(user_id=USER_ID, models="gpt-5.5"), UnreadableModelGrant()),
    ],
    ids=[
        "missing-user",
        "explicit-unrestricted",
        "restricted-list",
        "dict-entry",
        "int-entry",
        "none-column",
        "bare-string",
    ],
)
def test_read_user_model_grant_separates_unrestricted_from_unreadable(
    user_object: LiteLLM_UserTable | None,
    expected: UserModelGrant,
) -> None:
    assert read_user_model_grant(user_object) == expected
