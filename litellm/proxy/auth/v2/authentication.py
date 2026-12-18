"""Who presents a personal access token, or why nobody does."""

from collections.abc import Awaitable, Callable
from dataclasses import InitVar, dataclass
from datetime import datetime, timedelta
from typing import Final, TypeAlias

from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.auth.host.facts import deactivated
from litellm.proxy.auth.v2.grants import Grant, parse_grants
from litellm.repositories.personal_access_token_repository import PersonalAccessTokenRow
from litellm.types.proxy.auth.user_api_key_auth import hash_token


class _Witness:
    __slots__ = ()


_WITNESS: Final = _Witness()


@dataclass(frozen=True, slots=True)
class Authenticated:
    """A caller that authenticated. Only `authenticate` holds the witness that builds one."""

    user_id: str
    token_id: str
    token_hash: str
    name: str
    expires_at: datetime | None
    grants: tuple[Grant, ...]
    witness: InitVar[_Witness]

    def __post_init__(self, witness: _Witness) -> None:
        if witness is not _WITNESS:
            raise TypeError("an Authenticated is only built by authenticate()")


@dataclass(frozen=True, slots=True)
class NotFound:
    pass


@dataclass(frozen=True, slots=True)
class Expired:
    expires_at: datetime
    now: datetime


@dataclass(frozen=True, slots=True)
class OwnerGone:
    user_id: str


@dataclass(frozen=True, slots=True)
class OwnerDeactivated:
    user_id: str


Authentication: TypeAlias = Authenticated | NotFound | Expired | OwnerGone | OwnerDeactivated
TokenLookup: TypeAlias = Callable[[str], Awaitable[PersonalAccessTokenRow | None]]
OwnerLookup: TypeAlias = Callable[[str], Awaitable[LiteLLM_UserTable | None]]


_SAME_ROW_WITHIN: Final = timedelta(seconds=1)


def _minted_for(token: PersonalAccessTokenRow, owner: LiteLLM_UserTable) -> bool:
    """A token is bound to the user row it was minted for, which the row's creation time tells apart from a later
    row with the same id. The stamps of one row can differ by storage precision, never by a second."""
    if token.owner_created_at is None or owner.created_at is None:
        return token.owner_created_at is None and owner.created_at is None
    return abs(owner.created_at - token.owner_created_at) < _SAME_ROW_WITHIN


async def authenticate(secret: str, *, tokens: TokenLookup, owners: OwnerLookup, now: datetime) -> Authentication:
    token: Final = await tokens(hash_token(secret))
    if token is None:
        return NotFound()
    if token.expires_at is not None and token.expires_at <= now:
        return Expired(expires_at=token.expires_at, now=now)
    owner: Final = await owners(token.user_id)
    if owner is None or not _minted_for(token, owner):
        return OwnerGone(user_id=token.user_id)
    if deactivated(owner):
        return OwnerDeactivated(user_id=token.user_id)
    return Authenticated(
        user_id=token.user_id,
        token_id=token.token_id,
        token_hash=token.token_hash,
        name=token.name,
        expires_at=token.expires_at,
        grants=parse_grants(token.grants),
        witness=_WITNESS,
    )
