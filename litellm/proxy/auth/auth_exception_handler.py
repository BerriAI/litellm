"""
Handles Authentication Errors
"""

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from fastapi import HTTPException, Request, status

import litellm
from litellm._logging import verbose_proxy_logger, verbose_proxy_stdout_logger
from litellm.constants import EMPTY_MAPPING
from litellm.integrations.otel.runtime import seed_request_identity
from litellm.litellm_core_utils.core_helpers import as_str_mapping, is_expected_client_error
from litellm.litellm_core_utils.redact_messages import MESSAGE_REDACTION_ENABLE_HEADERS
from litellm.proxy._types import (
    LitellmUserRoles,
    ModelAccessDeniedProxyException,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import get_key_end_user_budget_id, resolve_and_validate_end_user_id
from litellm.proxy.auth.auth_utils import (  # noqa: F401  # legacy module exports
    _get_request_ip_address,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    get_end_user_id_from_request_body,
    get_request_ip_address,
    is_invalid_virtual_key_error,
    is_unauthorized_error,
    mark_invalid_virtual_key_error,
    normalize_request_route,
)
from litellm.proxy.auth.jwt import is_jwt
from litellm.proxy.auth.model_access_denied import ModelAccessDeniedHTTPException
from litellm.proxy.auth.resolvers.exceptions import KeyNotFoundError
from litellm.proxy.common_utils.customer_budget_headers import customer_budget_headers
from litellm.proxy.common_utils.http_parsing_utils import safe_get_request_headers
from litellm.proxy.common_utils.openai_error_payload import openai_error_param
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.rust_bridge._rust import auth_database_unavailable_caller
from litellm.types.services import ServiceTypes

# The synthetic UserAPIKeyAuth issued during a DB outage when
# allow_requests_on_db_unavailable is True, which the Rust gateway issues too.
# Downstream enforcement can key off the user_id; it must never collide with a
# real user_id.
_DB_UNAVAILABLE_FALLBACK_KEY, DB_UNAVAILABLE_FALLBACK_USER_ID, _DB_UNAVAILABLE_FALLBACK_ROLE = (
    auth_database_unavailable_caller()
)

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    Span = _Span
else:
    Span = Any


def _as_proxy_exception(e: Exception, general_settings: Mapping[str, object] = EMPTY_MAPPING) -> ProxyException:
    """Convert an authentication failure into the ProxyException the client receives."""
    if isinstance(e, litellm.BudgetExceededError):
        return ProxyException(
            message=e.message,
            type=ProxyErrorTypes.budget_exceeded,
            param=None,
            code=getattr(e, "status_code", status.HTTP_429_TOO_MANY_REQUESTS),
            headers=dict(customer_budget_headers(getattr(e, "customer_hierarchy", None), general_settings)),
        )
    if isinstance(e, ModelAccessDeniedHTTPException):
        return ModelAccessDeniedProxyException(
            message=str(e.detail),
            internal_message=e.internal_message,
            type=ProxyErrorTypes.auth_error,
            param=None,
            code=e.status_code,
        )
    if isinstance(e, HTTPException):
        return ProxyException(
            message=getattr(e, "detail", f"Authentication Error({e})"),
            type=ProxyErrorTypes.auth_error,
            param=openai_error_param(e),
            code=getattr(e, "status_code", status.HTTP_401_UNAUTHORIZED),
        )
    if isinstance(e, ProxyException):
        return e
    database_unavailable: Final = PrismaDBExceptionHandler.is_database_connection_error(e) or (
        PrismaDBExceptionHandler.is_database_service_unavailable_error(e)
    )
    if database_unavailable:
        return PrismaDBExceptionHandler.service_unavailable_proxy_exception(e)
    return ProxyException(
        message="Authentication Error, " + str(e),
        type=ProxyErrorTypes.auth_error,
        param=openai_error_param(e),
        code=status.HTTP_401_UNAUTHORIZED,
    )


def _get_user_agent(request: Request) -> str | None:
    if "headers" not in request.scope:
        return None
    return request.headers.get("user-agent")


def _get_spend_logs_metadata(request: Request) -> Mapping[str, object] | None:
    if "headers" not in request.scope:
        return None
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    return as_str_mapping(LiteLLMProxyRequestSetup.get_spend_logs_metadata_from_request_headers(request.headers))


def _with_client_context(
    request_data: dict[str, object], route: str, requester_ip: str | None, user_agent: str | None
) -> dict[str, object]:
    """Auth gate rejections are raised before `add_litellm_data_to_request` records the
    caller IP and User-Agent, so their failure logs would otherwise carry neither. Any value
    already there came from the client's body, so the request's own replaces it. The bucket
    follows the route, since the spend-logs header later creates `litellm_metadata` on the
    routes whose callbacks read it."""
    from litellm.proxy.litellm_pre_call_utils import metadata_variable_name_for_request

    key: Final = (
        "litellm_metadata"
        if "litellm_metadata" in request_data
        else metadata_variable_name_for_request(route, request_data)
    )
    known: Final = {"requester_ip_address": requester_ip, "user_agent": user_agent}
    kept: Final = {name: value for name, value in _metadata_bucket(request_data, key).items() if name not in known}
    return {**request_data, key: {**kept, **{name: value for name, value in known.items() if value}}}


def _metadata_bucket(request_data: Mapping[str, object], key: str) -> Mapping[str, object]:
    metadata: Final = request_data.get(key)
    return metadata if isinstance(metadata, Mapping) else EMPTY_MAPPING


def _with_redaction_headers(request_data: Mapping[str, object], request: Request) -> Mapping[str, object]:
    """Auth gate rejections are raised before `add_litellm_data_to_request` records the request
    headers, so a caller's redaction header would otherwise never reach the failure log."""
    if "headers" not in request.scope:
        return request_data
    redaction_headers: Final = {
        name: value for name in MESSAGE_REDACTION_ENABLE_HEADERS if (value := request.headers.get(name))
    }
    if not redaction_headers:
        return request_data
    key: Final = "litellm_metadata" if "litellm_metadata" in request_data else "metadata"
    base: Final = as_str_mapping(request_data.get(key)) or EMPTY_MAPPING
    known: Final = as_str_mapping(base.get("headers")) or EMPTY_MAPPING
    return {**request_data, key: {**base, "headers": {**known, **redaction_headers}}}


def _with_spend_logs_metadata(
    request_data: dict[str, object], route: str, spend_logs_metadata: Mapping[str, object] | None
) -> dict[str, object]:
    """The failure spend row reads `metadata` on every route, while callbacks on
    `litellm_metadata` routes read that bucket, so the header goes into both."""
    if spend_logs_metadata is None:
        return request_data
    from litellm.proxy.litellm_pre_call_utils import metadata_variable_name_for_request

    keys: Final = frozenset(("metadata", metadata_variable_name_for_request(route, request_data)))
    return {
        **request_data,
        **{key: {**_metadata_bucket(request_data, key), "spend_logs_metadata": spend_logs_metadata} for key in keys},
    }


def _escape_control_chars(value: str) -> str:
    return "".join(ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in value)


def _identity_log_suffix(resolved_identity: UserAPIKeyAuth | None) -> str:
    """Names the owner of the rejected key so the failure log line alone identifies the caller."""
    if resolved_identity is None or not litellm.log_auth_failure_key_identity:
        return ""
    fields: Final = (
        ("key_alias", resolved_identity.key_alias),
        ("user_id", resolved_identity.user_id),
        ("user_email", resolved_identity.user_email),
        ("team_id", resolved_identity.team_id),
        ("team_alias", resolved_identity.team_alias),
    )
    known: Final = " ".join(f"{name}={_escape_control_chars(value)}" for name, value in fields if value)
    return f"\nKey Identity: {known}" if known else ""


def _auth_failure_log_message(e: Exception) -> str:
    if not isinstance(e, KeyNotFoundError):
        return str(e)
    return (
        "Authentication Error, Invalid proxy server token passed. "
        f"key={_escape_control_chars(e.hashed_token)}, not found in db. Create key via `/key/generate` call."
    )


async def _refused_request_end_user(
    user_api_key_dict: UserAPIKeyAuth,
    request: Request,
    request_context: Mapping[str, object],
    route: str,
    parent_otel_span: Span | None,
    api_key: str,
) -> str | None:
    """The end user a refused request names, for its failure log.

    A check that refuses the request (a spent budget, a blocked team) raises before
    user_api_key_auth() copies the request's end user onto the token, so the log would
    otherwise name no customer. The id is validated as on success, so a customer auth
    would drop stays out. A JWT's end-user claim outranks the request's and a refusal
    does not carry it, so a JWT request names no end user rather than the wrong one.
    A failed lookup leaves the end user unnamed, so the client still gets the original
    refusal and the failure is still logged.
    """
    if is_jwt(api_key):
        return None
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    try:
        return await resolve_and_validate_end_user_id(
            raw_end_user_id=get_end_user_id_from_request_body(
                request_context, safe_get_request_headers(request=request)
            ),
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            route=route,
            key_end_user_budget_id=get_key_end_user_budget_id(
                user_api_key_dict.metadata  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # narrow the untyped field
            ),
        )
    except Exception as e:  # noqa: BLE001  # the refusal must reach the client even if naming its end user fails
        verbose_proxy_logger.warning("auth failure log: could not resolve the request's end user: %s", e)
        return None


class UserAPIKeyAuthExceptionHandler:
    @staticmethod
    async def handle_authentication_error(
        e: Exception,
        request: Request,
        request_data: object,
        route: str,
        parent_otel_span: Span | None,
        api_key: str,
        resolved_identity: UserAPIKeyAuth | None = None,
        dispatched_call_type: str | None = None,
    ) -> UserAPIKeyAuth:
        """
        Handles Connection Errors when reading a Virtual Key from LiteLLM DB
        Use this if you don't want failed DB queries to block LLM API reqiests

        Reliability scenarios this covers:
        - DB is down and having an outage
        - Unable to read / recover a key from the DB

        Returns:
            - UserAPIKeyAuth: If general_settings.allow_requests_on_db_unavailable is True

        Raises:
            - Original Exception in all other cases
        """
        from litellm.proxy.proxy_server import (
            current_general_settings,
            general_settings,
            proxy_logging_obj,
        )

        if (
            PrismaDBExceptionHandler.should_allow_request_on_db_unavailable()
            and PrismaDBExceptionHandler.is_database_connection_error(e)
        ):
            # log this as a DB failure on prometheus
            proxy_logging_obj.service_logging_obj.service_failure_hook(
                service=ServiceTypes.DB,
                call_type="get_key_object",
                error=e,
                duration=0.0,
            )

            # Non-admin restricted token so a DB outage cannot escalate
            # an anonymous caller to proxy-admin privileges.
            verbose_proxy_logger.warning(
                "Auth: DB unavailable — issuing restricted INTERNAL_USER "
                "fallback token (allow_requests_on_db_unavailable=True)"
            )
            return UserAPIKeyAuth(
                key_name=_DB_UNAVAILABLE_FALLBACK_KEY,
                token=_DB_UNAVAILABLE_FALLBACK_KEY,
                user_id=DB_UNAVAILABLE_FALLBACK_USER_ID,
                user_role=LitellmUserRoles(_DB_UNAVAILABLE_FALLBACK_ROLE),
                request_route=route,
            )
        else:
            request_mapping: Final = as_str_mapping(request_data)
            request_context: Final[dict[str, object]] = dict(request_mapping) if request_mapping is not None else {}
            # raise the exception to the caller
            requester_ip: Final = get_request_ip_address(
                request=request,
                use_x_forwarded_for=general_settings.get("use_x_forwarded_for") is True,
            )
            user_agent: Final = _get_user_agent(request)

            # Log authentication failures before identity seeding and callbacks, so the log
            # survives a raising callback pipeline. Route 401 rejections to WARNING on stdout
            # (suppressible via LITELLM_LOG=ERROR); anything else is unexpected and logs at ERROR.
            log_extra: Final = {"requester_ip": requester_ip}
            is_invalid_virtual_key: Final = is_invalid_virtual_key_error(e)
            is_quiet_log: Final = is_unauthorized_error(e) and not litellm.log_client_error_tracebacks
            logger: Final = verbose_proxy_stdout_logger if is_quiet_log else verbose_proxy_logger
            logger.log(
                logging.WARNING if is_quiet_log else logging.ERROR,
                "litellm.proxy.proxy_server.user_api_key_auth(): Exception occured - %s\nRequester IP Address:%s%s",
                _auth_failure_log_message(e),
                requester_ip,
                _identity_log_suffix(resolved_identity),
                exc_info=True if litellm.log_client_error_tracebacks or not is_expected_client_error(e) else None,
                extra=log_extra,
            )

            # Log this exception to OTEL, Datadog etc. Reuse the identity resolved
            # before the failure (team alias/id, metadata, user) so the failed span
            # is labeled — a fresh UserAPIKeyAuth here would drop everything auth had
            # already looked up (e.g. an expired key whose team/user is known). Copy
            # so the handler is side-effect-free for the caller's identity object.
            user_api_key_dict = resolved_identity.model_copy() if resolved_identity is not None else UserAPIKeyAuth()
            user_api_key_dict.parent_otel_span = parent_otel_span
            user_api_key_dict.request_route = normalize_request_route(route)
            user_api_key_dict.api_key = user_api_key_dict.api_key or UserAPIKeyAuth(api_key=api_key).api_key
            # Refusing checks raise before user_api_key_auth() copies the end user onto the token.
            if user_api_key_dict.end_user_id is None:
                user_api_key_dict.end_user_id = await _refused_request_end_user(
                    user_api_key_dict, request, request_context, route, parent_otel_span, api_key
                )

            # Stamp identity onto the request's server span now, before the request
            # is rejected; the OTEL failure hooks don't touch the server span, so
            # without this the failed trace would carry no team/key attributes.
            seed_request_identity(
                user_api_key_dict,
                model=request_context.get("model"),
            )

            # Budget checks live in tenant-scoped helpers (key / team / org / tag)
            # that don't see the request model, so the BudgetExceededError they
            # raise carries `llm_provider=""`. Resolve it here off `request_data`
            # so custom-callback consumers reading StandardLoggingPayload get
            # the same `llm_provider` attribution as for RPM/TPM 429s.
            if isinstance(e, litellm.BudgetExceededError) and not e.llm_provider:
                from litellm.proxy.hooks.rate_limiter_utils import (
                    resolve_llm_provider_for_rate_limit,
                )

                budget_model: Final = request_context.get("model")
                _, e.llm_provider = resolve_llm_provider_for_rate_limit(
                    budget_model if isinstance(budget_model, str) else None
                )

            # Allow callbacks to transform the error response
            transformed_exception: Final = await proxy_logging_obj.post_call_failure_hook(
                request_data=_with_spend_logs_metadata(
                    dict(
                        _with_redaction_headers(
                            _with_client_context(
                                request_context, normalize_request_route(route), requester_ip, user_agent
                            ),
                            request,
                        )
                    ),
                    normalize_request_route(route),
                    _get_spend_logs_metadata(request),
                ),
                original_exception=e,
                user_api_key_dict=user_api_key_dict,
                error_type=ProxyErrorTypes.auth_error,
                route=route,
                dispatched_call_type=dispatched_call_type,
            )
            # Use transformed exception if callback returned one, otherwise use original
            if transformed_exception is not None:
                e = transformed_exception

            final_exception: Final = mark_invalid_virtual_key_error(
                _as_proxy_exception(e, current_general_settings()), is_invalid_virtual_key
            )
            # If a quiet-logged malformed-key transform yields non-401, escalate to ERROR
            if is_quiet_log and str(final_exception.code) != str(status.HTTP_401_UNAUTHORIZED):
                verbose_proxy_logger.error(
                    "litellm.proxy.proxy_server.user_api_key_auth(): Exception occured - %s\nRequester IP Address:%s",
                    final_exception,
                    requester_ip,
                    extra=log_extra,
                )
            raise final_exception

    _handle_authentication_error = handle_authentication_error
