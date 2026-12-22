from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from pydantic import JsonValue

from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import hash_token
from litellm.proxy.auth.v2.authentication import (
    Authenticated,
    Expired,
    NotFound,
    OwnerDeactivated,
    OwnerGone,
    authenticate,
)
from litellm.proxy.auth.v2.grants import Grant, GrantAction, UserTarget
from litellm.proxy.auth.v2.token import mint
from litellm.repositories.personal_access_token_repository import PersonalAccessTokenRow

NOW: Final = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
TOKEN_CREATED: Final = NOW - timedelta(days=1)
OWNER_CREATED: Final = NOW - timedelta(days=30)
OWN_INFERENCE: Final[JsonValue] = [{"action": "inference.invoke", "target": {"user_id": "owner"}}]


def _row(
    secret: str,
    *,
    expires_at: datetime | None = None,
    grants: JsonValue = OWN_INFERENCE,
    owner_created_at: datetime | None = OWNER_CREATED,
) -> PersonalAccessTokenRow:
    return PersonalAccessTokenRow(
        token_id="token-1",
        token_hash=hash_token(secret),
        name="laptop",
        user_id="owner",
        owner_created_at=owner_created_at,
        grants=grants,
        expires_at=expires_at,
        created_at=TOKEN_CREATED,
    )


class _Store:
    """Rows keyed the way the real store keys them, tokens by hash and owners by user id."""

    def __init__(self, tokens: tuple[PersonalAccessTokenRow, ...], owners: Mapping[str, LiteLLM_UserTable]) -> None:
        self._tokens: Final = {token.token_hash: token for token in tokens}
        self._owners: Final = owners
        self.owners_read = ()

    async def token(self, token_hash: str) -> PersonalAccessTokenRow | None:
        return self._tokens.get(token_hash)

    async def owner(self, user_id: str) -> LiteLLM_UserTable | None:
        self.owners_read = (*self.owners_read, user_id)
        return self._owners.get(user_id)


def _owner(
    metadata: Mapping[str, object] | None = None, user_role: str | None = None
) -> Mapping[str, LiteLLM_UserTable]:
    return {
        "owner": LiteLLM_UserTable(user_id="owner", metadata=metadata, user_role=user_role, created_at=OWNER_CREATED)
    }


async def test_a_stored_unexpired_token_of_an_active_owner_authenticates_as_that_owner_with_its_grants() -> None:
    secret: Final = mint()
    store: Final = _Store((_row(secret, expires_at=NOW + timedelta(microseconds=1)),), _owner(user_role="proxy_admin"))
    outcome: Final = await authenticate(secret, tokens=store.token, owners=store.owner, now=NOW)
    assert isinstance(outcome, Authenticated)
    assert (outcome.user_id, outcome.token_id, outcome.token_hash, outcome.name, outcome.expires_at) == (
        "owner",
        "token-1",
        hash_token(secret),
        "laptop",
        NOW + timedelta(microseconds=1),
    )
    assert outcome.grants == (Grant(action=GrantAction.INFERENCE_INVOKE, target=UserTarget(user_id="owner")),)


async def test_a_secret_no_row_is_stored_for_is_not_found_and_reads_no_owner() -> None:
    store: Final = _Store((_row(mint()),), _owner())
    assert await authenticate(mint(), tokens=store.token, owners=store.owner, now=NOW) == NotFound()
    assert store.owners_read == ()


async def test_a_token_is_expired_from_its_expiry_instant_on_and_reads_no_owner() -> None:
    secret: Final = mint()
    store: Final = _Store((_row(secret, expires_at=NOW),), _owner())
    assert await authenticate(secret, tokens=store.token, owners=store.owner, now=NOW) == Expired(
        expires_at=NOW, now=NOW
    )
    assert store.owners_read == ()


async def test_a_token_whose_owner_has_no_row_is_refused_as_owner_gone() -> None:
    secret: Final = mint()
    store: Final = _Store((_row(secret),), {})
    assert await authenticate(secret, tokens=store.token, owners=store.owner, now=NOW) == OwnerGone(user_id="owner")


@pytest.mark.parametrize(
    ("minted_for", "current", "refused"),
    [
        (OWNER_CREATED, OWNER_CREATED, False),
        (OWNER_CREATED, OWNER_CREATED + timedelta(microseconds=999), False),
        (OWNER_CREATED, OWNER_CREATED - timedelta(microseconds=999), False),
        (TOKEN_CREATED + timedelta(seconds=30), TOKEN_CREATED + timedelta(seconds=30), False),
        (None, None, False),
        (OWNER_CREATED, OWNER_CREATED + timedelta(milliseconds=1), True),
        (OWNER_CREATED, OWNER_CREATED - timedelta(milliseconds=1), True),
        (OWNER_CREATED, OWNER_CREATED + timedelta(milliseconds=500), True),
        (OWNER_CREATED, None, True),
        (None, OWNER_CREATED, True),
    ],
    ids=[
        "same_stamp",
        "just_under_a_millisecond_newer",
        "just_under_a_millisecond_older",
        "row_stamped_after_the_token_was_minted",
        "neither_has_a_stamp",
        "row_a_millisecond_newer",
        "row_a_millisecond_older",
        "replacement_row_half_a_second_newer",
        "row_lost_its_stamp",
        "token_minted_without_a_stamp",
    ],
)
async def test_a_token_is_refused_as_owner_gone_unless_its_owners_row_is_the_one_it_was_minted_for(
    minted_for: datetime | None, current: datetime | None, refused: bool
) -> None:
    secret: Final = mint()
    store: Final = _Store(
        (_row(secret, owner_created_at=minted_for),), {"owner": LiteLLM_UserTable(user_id="owner", created_at=current)}
    )
    outcome: Final = await authenticate(secret, tokens=store.token, owners=store.owner, now=NOW)
    assert (outcome == OwnerGone(user_id="owner")) is refused
    assert isinstance(outcome, Authenticated) is not refused


@pytest.mark.parametrize(
    ("metadata", "refused"),
    [({"scim_active": False}, True), ({"scim_active": True}, False), ({}, False), (None, False)],
    ids=["deactivated", "reactivated", "never_synced", "no_metadata"],
)
async def test_only_an_owner_scim_deactivated_is_refused(metadata: Mapping[str, object] | None, refused: bool) -> None:
    secret: Final = mint()
    store: Final = _Store((_row(secret),), _owner(metadata=metadata))
    outcome: Final = await authenticate(secret, tokens=store.token, owners=store.owner, now=NOW)
    assert (outcome == OwnerDeactivated(user_id="owner")) is refused
    assert isinstance(outcome, Authenticated) is not refused


async def test_a_token_whose_stored_grants_do_not_parse_authenticates_with_no_grants() -> None:
    secret: Final = mint()
    store: Final = _Store((_row(secret, grants=[{"action": "keys.write", "target": {"user_id": "owner"}}]),), _owner())
    outcome: Final = await authenticate(secret, tokens=store.token, owners=store.owner, now=NOW)
    assert isinstance(outcome, Authenticated)
    assert outcome.grants == ()


def test_an_authenticated_cannot_be_built_outside_authenticate() -> None:
    with pytest.raises(TypeError):
        Authenticated(
            user_id="owner",
            token_id="token-1",
            token_hash="hash",
            name="laptop",
            expires_at=None,
            grants=(Grant(action=GrantAction.INFERENCE_INVOKE, target=UserTarget(user_id="owner")),),
            witness=object(),
        )
