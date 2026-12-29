import asyncio
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

REQUEST_AUTH: Final[ContextVar["UserAPIKeyAuth | None"]] = ContextVar("litellm_pre_call_request_auth", default=None)

LOG_DESTINATION_AUTH: Final[ContextVar["UserAPIKeyAuth | None"]] = ContextVar("litellm_log_destination_auth")

_ORGANIZATION_LOOKUP_TIMEOUT_SECONDS: Final = 1.0


def log_destination_auth() -> "UserAPIKeyAuth | None":
    """The caller whose organization receives the logs. An MCP session's task keeps the ``REQUEST_AUTH`` of the request
    that opened it, so the sender of the message being served wins."""
    return LOG_DESTINATION_AUTH.get(REQUEST_AUTH.get())


@contextmanager
def logging_for(auth: "UserAPIKeyAuth | None") -> Generator[None, None, None]:
    """Send the logs set up inside to the organization of ``auth``, whoever's request is being served."""
    token: Final = LOG_DESTINATION_AUTH.set(auth)
    try:
        yield
    finally:
        LOG_DESTINATION_AUTH.reset(token)


async def with_log_destination(owner: "UserAPIKeyAuth") -> "UserAPIKeyAuth | None":
    """``owner`` with the settings of its organization, or None when that organization has no S3 destination.

    A lookup that fails or is slow counts as none, so the event is logged proxy-wide instead of being held up."""
    from litellm.proxy.auth.user_api_key_auth import (
        _inherit_org_identity,  # pyright: ignore[reportPrivateUsage]  # the lookup that answered requests use
    )
    from litellm.proxy.common_utils.callback_config_validation import usable_org_s3_entry
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    resolved: Final = owner.model_copy()
    try:
        await asyncio.wait_for(
            _inherit_org_identity(resolved, None, prisma_client, user_api_key_cache, None, None),
            timeout=_ORGANIZATION_LOOKUP_TIMEOUT_SECONDS,
        )
    except Exception as e:  # noqa: BLE001  # neither a bill nor a refusal waits for, or fails on, this lookup
        verbose_proxy_logger.warning(
            "Logging without the settings of the organization that owns the event, they failed to load: %s",
            type(e).__name__,
        )
        return None
    return None if usable_org_s3_entry(resolved.organization_metadata) is None else resolved


async def organization_log_destination(org_id: object) -> "UserAPIKeyAuth | None":
    """Who to call ``logging_for`` with to log an event that organization ``org_id`` owns."""
    if not isinstance(org_id, str):
        return None
    from litellm.proxy._types import UserAPIKeyAuth

    return await with_log_destination(UserAPIKeyAuth(org_id=org_id))


async def organization_log_destinations(org_ids: Sequence[object]) -> "tuple[UserAPIKeyAuth | None, ...]":
    """``organization_log_destination`` of each id, looking every organization up once and all of them together."""
    distinct: Final = tuple(frozenset(org_id for org_id in org_ids if isinstance(org_id, str)))
    found: Final = MappingProxyType(
        dict(zip(distinct, await asyncio.gather(*map(organization_log_destination, distinct))))
    )
    return tuple(found[org_id] if isinstance(org_id, str) else None for org_id in org_ids)


class RequestAuthSlot:
    """Shared by reference, so an identity resolved inside a task the request spawned still reaches its creator."""

    __slots__ = ("auth",)

    def __init__(self) -> None:
        self.auth: UserAPIKeyAuth | None = None


_REQUEST_AUTH_SLOT: Final[ContextVar[RequestAuthSlot | None]] = ContextVar("litellm_request_auth_slot", default=None)


@contextmanager
def capture_request_auth(slot: RequestAuthSlot) -> Generator[RequestAuthSlot]:
    """Start the request with no identity, and collect the one auth resolves for it into ``slot``."""
    auth_token: Final = REQUEST_AUTH.set(None)
    slot_token: Final = _REQUEST_AUTH_SLOT.set(slot)
    try:
        yield slot
    finally:
        _REQUEST_AUTH_SLOT.reset(slot_token)
        REQUEST_AUTH.reset(auth_token)


def record_request_caller(auth: "UserAPIKeyAuth | None") -> None:
    """Name the caller in ``slot`` once authenticated, so a request refused by a later check still has one."""
    slot: Final = _REQUEST_AUTH_SLOT.get()
    if slot is not None and auth is not None:
        slot.auth = auth


def set_request_auth(auth: "UserAPIKeyAuth") -> None:
    REQUEST_AUTH.set(auth)
    record_request_caller(auth)


__all__ = [
    "LOG_DESTINATION_AUTH",
    "REQUEST_AUTH",
    "RequestAuthSlot",
    "capture_request_auth",
    "log_destination_auth",
    "logging_for",
    "organization_log_destination",
    "organization_log_destinations",
    "record_request_caller",
    "set_request_auth",
    "with_log_destination",
]
