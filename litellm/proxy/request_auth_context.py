from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

REQUEST_AUTH: Final[ContextVar["UserAPIKeyAuth | None"]] = ContextVar("litellm_pre_call_request_auth", default=None)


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


__all__ = ["REQUEST_AUTH", "RequestAuthSlot", "capture_request_auth", "record_request_caller", "set_request_auth"]
