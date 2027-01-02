from collections.abc import Collection
from typing import Final

from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import is_guardrail_intervention
from litellm.types.guardrails import Mode


def is_fastapi_http_exception(e: Exception, block_status_codes: Collection[int]) -> bool:
    try:
        from fastapi.exceptions import HTTPException
    except ImportError:
        return False
    return isinstance(e, HTTPException) and e.status_code in block_status_codes


def is_content_block(exc: BaseException) -> bool:
    """
    Whether the guardrail judged the content, as opposed to failing to judge it.

    Stricter than ``is_guardrail_intervention``, which answers a different question and counts
    every ``GuardrailRaisedException`` as a block. Several integrations raise that same exception
    for an unreachable backend or an unparseable response, and only when the operator configured
    the guardrail to fail closed, so treating it as a block would turn "refuse this request" into
    "drop this record and submit the rest", which is the silent loss of enforcement this whole
    path exists to prevent. A guardrail that does not say it blocked content aborts the upload.

    Guardrails that report a technical failure as an ``HTTPException`` carrying a block status
    are caught by ``__cause__``: raising ``from`` the underlying error is a deliberate statement
    that something else caused this, which a verdict on content never is. Implicit context is
    left alone, since a block raised inside an unrelated ``except`` would read as a failure.
    """
    if isinstance(exc, GuardrailRaisedException):
        return exc.blocked_content
    if exc.__cause__ is not None:
        return False
    return is_guardrail_intervention(exc)


def enrich_http_exception_with_guardrail_context(exc: BaseException, callback: object) -> None:
    if not hasattr(exc, "mcp_block_behavior"):
        setattr(  # noqa: B010  # exception types do not declare per-deployment MCP context
            exc, "mcp_block_behavior", getattr(callback, "mcp_block_behavior", None)
        )
    try:
        from fastapi.exceptions import HTTPException
    except ImportError:
        return
    if not isinstance(exc, HTTPException):
        return
    guardrail_name: Final[object] = getattr(callback, "guardrail_name", None)
    detail: Final = getattr(exc, "detail", None)
    if not isinstance(detail, dict):
        if isinstance(guardrail_name, str):
            setattr(exc, "guardrail_name", guardrail_name)  # noqa: B010  # HTTPException does not declare guardrail_name
        return
    if guardrail_name:
        detail.setdefault("guardrail_name", guardrail_name)
    event_hook: Final[object] = getattr(callback, "event_hook", None)
    if event_hook and not isinstance(event_hook, Mode):
        detail.setdefault("guardrail_mode", event_hook)


def pre_call_rejection(message: str, guardrail_name: str | None) -> Exception:
    try:
        from fastapi.exceptions import HTTPException
    except ImportError:
        return GuardrailRaisedException(
            guardrail_name=guardrail_name, message=message, should_wrap_with_default_message=False
        )
    return HTTPException(status_code=400, detail={"error": message})
