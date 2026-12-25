import json
from typing import Final

from fastapi import HTTPException
from pydantic import ValidationError

from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    BudgetExceededError,
    PermissionDeniedError,
    RateLimitError,
    RateLimitErrorCategory,
)
from litellm.proxy._types import ModelAccessDeniedProxyException, ProxyErrorTypes, ProxyException
from litellm.proxy.auth.model_access_denied import ModelAccessDeniedHTTPException
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

_CLIENT_PROXY_ERROR_TYPE_VALUES: Final = frozenset(
    (
        ProxyErrorTypes.budget_exceeded.value,
        ProxyErrorTypes.token_not_found_in_db.value,
        ProxyErrorTypes.key_model_access_denied.value,
        ProxyErrorTypes.team_model_access_denied.value,
        ProxyErrorTypes.user_model_access_denied.value,
        ProxyErrorTypes.org_model_access_denied.value,
        ProxyErrorTypes.project_model_access_denied.value,
        ProxyErrorTypes.agent_model_access_denied.value,
        ProxyErrorTypes.expired_key.value,
        ProxyErrorTypes.auth_error.value,
        ProxyErrorTypes.bad_request_error.value,
        ProxyErrorTypes.validation_error.value,
    )
)

_LITELLM_RATE_LIMIT_CATEGORIES: Final = frozenset(
    (
        RateLimitErrorCategory.LITELLM_RATE_LIMIT.value,
        RateLimitErrorCategory.LITELLM_BATCH_RATE_LIMIT.value,
        "litellm_rate_limit",
        "litellm_batch_rate_limit",
    )
)

_VENDOR_RATE_LIMIT_CATEGORIES: Final = frozenset(
    (
        RateLimitErrorCategory.VENDOR_RATE_LIMIT.value,
        RateLimitErrorCategory.VENDOR_BATCH_RATE_LIMIT.value,
        "vendor_rate_limit",
        "vendor_batch_rate_limit",
    )
)

_CLIENT_AUTH_MESSAGE_FRAGMENTS: Final = (
    "No api key passed in",
    "Malformed API Key passed in",
    "Invalid proxy server token passed",
    "Key is blocked",
    "is not available for this API key, or the model name is invalid",
)


def _is_client_proxy_error_type(error_type: object) -> bool:
    if error_type is None:
        return False
    error_type_val: Final = error_type.value if isinstance(error_type, ProxyErrorTypes) else str(error_type)
    return error_type_val in _CLIENT_PROXY_ERROR_TYPE_VALUES


def _extract_status_code(exc: Exception) -> int | None:
    if isinstance(exc, HTTPException):
        return exc.status_code
    if isinstance(exc, ProxyException):
        code_str: Final = str(exc.code)
        return int(code_str) if code_str.isdigit() else None
    raw_status: Final[object] = getattr(exc, "status_code", None)
    if raw_status is None or isinstance(raw_status, bool):
        return None
    try:
        return int(str(raw_status))
    except (ValueError, TypeError):
        return None


def is_publicai_client_error_exception(
    exc: Exception,
    *,
    error_type: ProxyErrorTypes | str | None = None,
    upstream_is_client_error: bool = False,
) -> bool:
    if upstream_is_client_error:
        return True

    if isinstance(exc, (BadRequestError, ValidationError, json.JSONDecodeError)):
        return True

    if _is_client_proxy_error_type(error_type) or _is_client_proxy_error_type(getattr(exc, "type", None)):
        return True

    if isinstance(exc, (ModelAccessDeniedProxyException, ModelAccessDeniedHTTPException, ProxyRateLimitError)):
        return True

    if isinstance(exc, BudgetExceededError):
        budget_status: Final[int | None] = _extract_status_code(exc)
        return budget_status is None or budget_status < 500

    category: Final[object] = getattr(exc, "category", None)
    category_val: Final[object] = category.value if isinstance(category, RateLimitErrorCategory) else category
    if category_val in _LITELLM_RATE_LIMIT_CATEGORIES:
        return True
    if category_val in _VENDOR_RATE_LIMIT_CATEGORIES:
        return False

    if isinstance(exc, (AuthenticationError, PermissionDeniedError, RateLimitError)):
        return False

    status_code: Final[int | None] = _extract_status_code(exc)
    if status_code is not None:
        if status_code >= 500:
            return False
        if getattr(exc, "llm_provider", None) and status_code in (401, 403, 429):
            return False
        return 400 <= status_code < 500

    exc_message: Final = str(exc)
    if exc_message.startswith("Authentication Error"):
        return True
    return any(fragment in exc_message for fragment in _CLIENT_AUTH_MESSAGE_FRAGMENTS)
