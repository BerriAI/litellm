"""Who a key speaks for. Every route of agent sessions and services decides what a caller may do from this."""

from dataclasses import dataclass
from typing import Final, TypeAlias

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_sessions.permissions import is_session, session_starter
from litellm.types.proxy.agent_sessions import SessionStarter


@dataclass(frozen=True, slots=True)
class SessionToken:
    pass


@dataclass(frozen=True, slots=True)
class Platform:
    """An agent's key that a proxy admin let start sessions."""

    starter: SessionStarter


@dataclass(frozen=True, slots=True)
class Admin:
    user_id: str | None


@dataclass(frozen=True, slots=True)
class Person:
    user_id: str


@dataclass(frozen=True, slots=True)
class NoOne:
    """Any other agent's key, whoever owns it, or a key without an owner."""


CallerKind: TypeAlias = SessionToken | Platform | Admin | Person | NoOne


def caller_kind(auth: UserAPIKeyAuth) -> CallerKind:
    if is_session(auth):
        return SessionToken()
    starter: Final = session_starter(auth)
    if starter is not None:
        return Platform(starter)
    if auth.agent_id is not None:
        return NoOne()
    if auth.user_role == LitellmUserRoles.PROXY_ADMIN:
        return Admin(auth.user_id)
    return Person(auth.user_id) if auth.user_id is not None else NoOne()
