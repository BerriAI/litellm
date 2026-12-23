from contextvars import ContextVar
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

REQUEST_AUTH: Final[ContextVar["UserAPIKeyAuth | None"]] = ContextVar("litellm_pre_call_request_auth", default=None)

LOG_DESTINATION_AUTH: Final[ContextVar["UserAPIKeyAuth | None"]] = ContextVar("litellm_log_destination_auth")
"""The caller whose organization receives the logs of an MCP message, set only while that message is served."""


def log_destination_auth() -> "UserAPIKeyAuth | None":
    """A task serving an MCP session keeps the ``REQUEST_AUTH`` of the request that opened it, so the message's wins."""
    return LOG_DESTINATION_AUTH.get(REQUEST_AUTH.get())


__all__ = ["LOG_DESTINATION_AUTH", "REQUEST_AUTH", "log_destination_auth"]
