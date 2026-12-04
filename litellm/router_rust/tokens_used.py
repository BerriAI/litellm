"""The tokens an answer used, as router-core counts them: the total its usage reported, and the usage
document the pricing core prices it by."""

from typing import Final

from typing_extensions import ReadOnly, TypedDict

from litellm.cost_calculator import as_chat_usage, reply_usage
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.llm_cost_calc.utils import BilledUsage, billed_usage
from litellm.types.utils import Usage


class TokensUsed(TypedDict):
    """router-core's ``TokensUsed``. An answer whose usage reported no tokens is ``None`` in its place."""

    total: ReadOnly[int]
    """The usage's own ``total_tokens``, else its prompt plus completion tokens."""
    split: ReadOnly[BilledUsage | None]
    """``None`` for a usage that reported its ``total_tokens`` alone."""


class BilledResponse(TypedDict):
    """router-core's ``BilledResponse``: an answer the provider billed although the attempt failed on it."""

    used: ReadOnly[TokensUsed]
    tracks_usage: ReadOnly[bool]
    """Whether the attempt counts against its deployment's usage."""


def reply_tokens(reply: object) -> TokensUsed | None:
    """The tokens ``reply`` used, ``None`` when it reports none."""
    return tokens_used(reply_usage(reply))


def usage_tokens(usage: object) -> TokensUsed | None:
    """The tokens ``usage``, as any API surface reports it, used; ``None`` when it reports none."""
    return tokens_used(as_chat_usage(usage))


def logged_usage(standard_logging_object: object) -> Usage | None:
    """The usage a ``StandardLoggingPayload`` logged: its ``usage_object``, else its own token counts."""
    logged: Final = as_str_mapping(standard_logging_object)
    if logged is None:
        return None
    metadata: Final = as_str_mapping(logged.get("metadata")) or {}
    return as_chat_usage(metadata.get("usage_object")) or as_chat_usage(
        {key: logged[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens") if key in logged}
    )


def tokens_used(*usages: Usage | None) -> TokensUsed | None:
    """The first of ``usages`` that used any tokens, ``None`` when none did."""
    return next((used for used in map(_tokens, usages) if used is not None), None)


def _tokens(usage: Usage | None) -> TokensUsed | None:
    if usage is None:
        return None
    parts: Final = usage.prompt_tokens + usage.completion_tokens
    total: Final = usage.total_tokens or parts
    if total <= 0:
        return None
    return TokensUsed(total=total, split=billed_usage(usage) if parts > 0 else None)
