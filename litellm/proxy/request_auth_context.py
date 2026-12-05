from contextvars import ContextVar
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

REQUEST_AUTH: Final[ContextVar["UserAPIKeyAuth | None"]] = ContextVar("litellm_pre_call_request_auth", default=None)


def request_auth_covering(model: str) -> "UserAPIKeyAuth | None":
    caller: Final = REQUEST_AUTH.get()
    selector: Final = caller.deployment_selector if caller is not None else None
    return caller if selector is not None and selector.covers(model) else None


__all__ = ["REQUEST_AUTH", "request_auth_covering"]
