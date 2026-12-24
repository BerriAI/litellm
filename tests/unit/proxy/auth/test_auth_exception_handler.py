import asyncio
import copy
import json
import sys
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException, Request, status
from prisma import errors as prisma_errors
from prisma.engine.errors import (
    BinaryNotFoundError,
    EngineConnectionError,
    EngineRequestError,
    MismatchedVersionsError,
)
from prisma.errors import (
    ClientNotConnectedError,
    DataError,
    ForeignKeyViolationError,
    HTTPClientClosedError,
    MissingRequiredValueError,
    PrismaError,
    RawQueryError,
    RecordNotFoundError,
    TableNotFoundError,
    UniqueViolationError,
)

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import INVALID_VIRTUAL_KEY_ERROR_MARKER
from litellm.exceptions import BudgetExceededError
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import (
    LiteLLM_OrganizationTable,
    ModelAccessDeniedProxyException,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_exception_handler import (
    DB_UNAVAILABLE_FALLBACK_USER_ID,
    UserAPIKeyAuthExceptionHandler,
    _as_proxy_exception,
)
from litellm.proxy.auth.auth_utils import is_invalid_virtual_key_error
from litellm.proxy.auth.model_access_denied import ModelAccessDeniedHTTPException
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded, bounded_db_lookup
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.db.log_db_metrics import log_db_metrics
from litellm.proxy.db.request_error_tracking import RequestErrorAccumulator
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.utils import PrismaClient, dequeue_spend_logs
from litellm.responses.streaming_iterator import drain_logging_tasks
from tests.unit.proxy.rust_auth_stores import native_database_failure


class _EngineHttp500:
    """The response half of an EngineRequestError: the query engine answered a request with HTTP 500."""

    status = 500


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "db_error",
    [
        pytest.param(httpx.ConnectError("All connection attempts failed"), id="ConnectError"),
        pytest.param(httpx.ReadError("read failed"), id="ReadError"),
        pytest.param(httpx.ReadTimeout("timed out"), id="ReadTimeout"),
        pytest.param(EngineConnectionError(), id="EngineConnectionError"),
    ],
)
async def test_handle_authentication_error_db_unavailable_connectivity(db_error):
    """A database that is temporarily unreachable triggers the HA fallback.

    These are the failures a real outage actually produces: the query engine is
    a local HTTP server, so an unreachable database surfaces as a transport
    error against it."""
    handler = UserAPIKeyAuthExceptionHandler()

    mock_request = MagicMock()
    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"allow_requests_on_db_unavailable": True},
    ):
        result = await handler.handle_authentication_error(
            db_error,
            mock_request,
            {},
            "/test",
            None,
            "test-key",
        )
        assert result.key_name == "failed-to-connect-to-db"
        assert result.token == "failed-to-connect-to-db"


async def _timed_out_in_a_span() -> None:
    async with db_span("_get_team_db_check", "LiteLLM_TeamTable"):
        await bounded_db_lookup(asyncio.Event().wait(), name="team", deadline_seconds=0.01)


@log_db_metrics
async def _timed_out_in_a_decorated_read() -> None:
    await bounded_db_lookup(asyncio.Event().wait(), name="user", deadline_seconds=0.01)


async def _timed_out_again_after_a_swallowed_timeout() -> None:
    with suppress(DBLookupDeadlineExceeded):
        await _timed_out_in_a_decorated_read()
    await _timed_out_in_a_decorated_read()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "read",
    [
        pytest.param(_timed_out_in_a_span, id="db_span"),
        pytest.param(_timed_out_in_a_decorated_read, id="log_db_metrics"),
        pytest.param(_timed_out_again_after_a_swallowed_timeout, id="second-read-of-one-request"),
    ],
)
async def test_a_lookup_timeout_let_through_as_db_unavailable_is_counted_once_as_get_key_object(
    read: Callable[[], Awaitable[None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    failure_hook: Final = AsyncMock()
    monkeypatch.setattr(proxy_server.proxy_logging_obj.service_logging_obj, "async_service_failure_hook", failure_hook)
    monkeypatch.setattr(proxy_server, "general_settings", {"allow_requests_on_db_unavailable": True})
    with pytest.raises(DBLookupDeadlineExceeded) as timed_out:
        await read()

    admitted: Final = await UserAPIKeyAuthExceptionHandler.handle_authentication_error(
        timed_out.value, MagicMock(), {}, "/test", None, "test-key"
    )
    await asyncio.sleep(0)

    assert admitted.user_id == DB_UNAVAILABLE_FALLBACK_USER_ID
    assert [event.kwargs["call_type"] for event in failure_hook.await_args_list] == ["get_key_object"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prisma_error",
    [
        pytest.param(BinaryNotFoundError("query engine binary not found"), id="BinaryNotFoundError"),
        pytest.param(MismatchedVersionsError(expected="1", got="2"), id="MismatchedVersionsError"),
        pytest.param(HTTPClientClosedError(), id="HTTPClientClosedError"),
        pytest.param(ClientNotConnectedError(), id="ClientNotConnectedError"),
        pytest.param(PrismaError(), id="bare_PrismaError"),
    ],
)
async def test_handle_authentication_error_permanent_fault_gets_no_fallback_identity(
    prisma_error,
):
    """A fault that cannot resolve on its own must not mint a fallback identity,
    even with ``allow_requests_on_db_unavailable`` enabled.

    That setting trades verification for availability on the assumption the
    database returns. When it never will, the trade buys nothing and the proxy
    would keep admitting callers it cannot verify for as long as it runs, so the
    fault has to reach the caller instead.

    It must still reach them as a service failure. Denying the fallback is not
    licence to report a database fault as a rejected credential, which would
    send an operator hunting a key problem that does not exist."""
    handler = UserAPIKeyAuthExceptionHandler()

    mock_request = MagicMock()
    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"allow_requests_on_db_unavailable": True},
    ):
        with pytest.raises(ProxyException) as exc_info:
            await handler.handle_authentication_error(
                prisma_error,
                mock_request,
                {},
                "/test",
                None,
                "test-key",
            )

    assert exc_info.value.type == ProxyErrorTypes.no_db_connection
    assert exc_info.value.code == str(status.HTTP_503_SERVICE_UNAVAILABLE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prisma_error",
    [
        pytest.param(BinaryNotFoundError("query engine binary not found"), id="BinaryNotFoundError"),
        pytest.param(MismatchedVersionsError(expected="1", got="2"), id="MismatchedVersionsError"),
        pytest.param(EngineRequestError(_EngineHttp500(), "query engine crashed"), id="EngineRequestError"),
        pytest.param(PrismaError(), id="bare_PrismaError"),
    ],
)
async def test_handle_authentication_error_permanent_fault_503_is_not_worded_as_transient(prisma_error):
    """The 503 for a fault that never heals must not say the database is
    "temporarily unreachable" and ask the caller to retry. The status is right
    (the service is at fault) but that wording sends the operator to wait out an
    outage that is not one, so the message has to say retrying will not help and
    name the engine fault."""
    handler = UserAPIKeyAuthExceptionHandler()

    with patch(  # test-quality-ok: the handler reads general_settings off the proxy module, no injection seam
        "litellm.proxy.proxy_server.general_settings", {"allow_requests_on_db_unavailable": False}
    ):
        with pytest.raises(ProxyException) as exc_info:
            await handler.handle_authentication_error(prisma_error, MagicMock(), {}, "/test", None, "test-key")

    assert exc_info.value.code == str(status.HTTP_503_SERVICE_UNAVAILABLE)
    assert exc_info.value.type == ProxyErrorTypes.no_db_connection
    assert "temporarily unreachable" not in exc_info.value.message
    assert "retry shortly" not in exc_info.value.message.lower()
    assert "will not clear by retrying" in exc_info.value.message
    assert type(prisma_error).__name__ in exc_info.value.message


@pytest.mark.asyncio
async def test_handle_authentication_error_transport_error_raised_over_a_permanent_fault_names_the_fault():
    """A reconnect attempt that fails because the engine binary is missing surfaces as a transport
    error with the BinaryNotFoundError as __context__. The response must describe the binary, which is
    what keeps the database down, rather than promise the connection will come back."""
    try:
        raise BinaryNotFoundError("query engine binary not found")
    except BinaryNotFoundError:
        try:
            raise httpx.ConnectError("All connection attempts failed")
        except httpx.ConnectError as surfaced:
            transport_over_fault = surfaced
    handler = UserAPIKeyAuthExceptionHandler()

    with patch(  # test-quality-ok: the handler reads general_settings off the proxy module, no injection seam
        "litellm.proxy.proxy_server.general_settings", {"allow_requests_on_db_unavailable": False}
    ):
        with pytest.raises(ProxyException) as exc_info:
            await handler.handle_authentication_error(transport_over_fault, MagicMock(), {}, "/test", None, "k")

    assert exc_info.value.code == str(status.HTTP_503_SERVICE_UNAVAILABLE)
    assert "temporarily unreachable" not in exc_info.value.message
    assert "BinaryNotFoundError" in exc_info.value.message
    assert "will not clear by retrying" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "db_error",
    [
        pytest.param(httpx.ConnectError("All connection attempts failed"), id="ConnectError"),
        pytest.param(EngineConnectionError(), id="EngineConnectionError"),
        pytest.param(PrismaError("can't reach database server"), id="P1001_text"),
    ],
)
async def test_handle_authentication_error_transient_outage_503_keeps_retry_wording(db_error):
    """A genuine outage is expected to come back, so its 503 keeps telling the
    caller the database is temporarily unreachable and to retry."""
    handler = UserAPIKeyAuthExceptionHandler()

    with patch(  # test-quality-ok: the handler reads general_settings off the proxy module, no injection seam
        "litellm.proxy.proxy_server.general_settings", {"allow_requests_on_db_unavailable": False}
    ):
        with pytest.raises(ProxyException) as exc_info:
            await handler.handle_authentication_error(db_error, MagicMock(), {}, "/test", None, "test-key")

    assert exc_info.value.code == str(status.HTTP_503_SERVICE_UNAVAILABLE)
    assert exc_info.value.message == (
        "Service Unavailable, the authentication database is temporarily unreachable. Please retry shortly."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prisma_error",
    [
        DataError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        UniqueViolationError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        ForeignKeyViolationError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        MissingRequiredValueError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        RawQueryError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        TableNotFoundError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        RecordNotFoundError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
    ],
)
async def test_handle_authentication_error_data_layer_errors_do_not_fall_back(
    prisma_error,
):
    """Known data-layer PrismaError subclasses (UniqueViolation,
    RecordNotFound, etc.) mean the DB IS reachable — they must propagate
    instead of triggering the HA fallback, which would grant the
    restricted INTERNAL_USER token to a request that should have
    returned 401."""
    handler = UserAPIKeyAuthExceptionHandler()

    mock_request = MagicMock()
    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"allow_requests_on_db_unavailable": True},
    ):
        with pytest.raises(ProxyException):
            await handler.handle_authentication_error(
                prisma_error,
                mock_request,
                {},
                "/test",
                None,
                "test-key",
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "db_error",
    [
        ConnectionError("connection refused"),
        TimeoutError("timed out"),
        asyncio.TimeoutError(),
        OSError("network is unreachable"),
        native_database_failure("unreachable"),
        native_database_failure("capacity"),
        HTTPClientClosedError(),
        PrismaError("can't reach database server"),
        RawQueryError(
            data={
                "user_facing_error": {
                    "message": "cached plan must not change result type",
                    "meta": {"table": "t"},
                }
            }
        ),
    ],
)
async def test_handle_authentication_error_db_infra_error_returns_503(db_error):
    """Regression for the outage where valid keys got 401 for 4 hours: an
    infrastructure-level DB failure during auth must surface as 503 (the DB
    could not confirm the key), never as 401 ("Invalid API key")."""
    handler = UserAPIKeyAuthExceptionHandler()

    with (
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity",
        ),
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException) as exc_info:
            await handler.handle_authentication_error(
                db_error,
                MagicMock(),
                {},
                "/v1/chat/completions",
                None,
                "sk-valid-but-db-down",
            )

    assert int(exc_info.value.code) == status.HTTP_503_SERVICE_UNAVAILABLE
    assert exc_info.value.type == ProxyErrorTypes.no_db_connection
    assert "Invalid API key" not in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_handle_authentication_error_prisma_engine_teardown_returns_503():
    """Regression for the first-request-of-an-outage edge case: at the instant
    the DB socket drops, the prisma query engine returns a malformed error
    payload and prisma-client-py crashes with a bare
    ``AttributeError: 'NoneType' object has no attribute 'get'`` before it can
    raise P1001. That AttributeError reached auth and fell through to 401. It
    must surface as 503 like every other infra failure during the outage."""
    from prisma.engine import utils as prisma_engine_utils

    malformed_payload = [
        {
            "error": "Can't reach database server",
            "user_facing_error": {
                "error_code": "P1001",
                "message": "Can't reach database server at `localhost`:`5503`",
                "meta": None,
            },
        }
    ]
    try:
        prisma_engine_utils.handle_response_errors(None, malformed_payload)
        raise AssertionError("expected prisma to raise AttributeError")
    except AttributeError as e:
        teardown_error = e

    handler = UserAPIKeyAuthExceptionHandler()

    with (
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity",
        ),
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException) as exc_info:
            await handler.handle_authentication_error(
                teardown_error,
                MagicMock(),
                {},
                "/v1/chat/completions",
                None,
                "sk-valid-but-db-down",
            )

    assert int(exc_info.value.code) == status.HTTP_503_SERVICE_UNAVAILABLE
    assert exc_info.value.type == ProxyErrorTypes.no_db_connection
    assert "Invalid API key" not in str(exc_info.value.message)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auth_error",
    [
        # DB returned no row -> get_key_object raises this exact 401.
        ProxyException(
            message="Authentication Error, Invalid proxy server token passed.",
            type=ProxyErrorTypes.token_not_found_in_db,
            param="key",
            code=status.HTTP_401_UNAUTHORIZED,
        ),
        # A bare auth failure raised as a plain Exception (e.g. master-key-only
        # route) must keep returning 401, not get reclassified as 503.
        Exception("Invalid proxy server token passed"),
    ],
)
async def test_handle_authentication_error_genuine_auth_failure_stays_401(auth_error):
    """Guard against the 503 conversion being too broad: a genuine auth
    failure (missing key / wrong key) must still be 401."""
    handler = UserAPIKeyAuthExceptionHandler()

    with (
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity",
        ),
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException) as exc_info:
            await handler.handle_authentication_error(
                auth_error,
                MagicMock(),
                {},
                "/v1/chat/completions",
                None,
                "sk-bad-key",
            )

    assert int(exc_info.value.code) == status.HTTP_401_UNAUTHORIZED


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_requests_on_db_unavailable", [True, False])
@pytest.mark.parametrize(
    "auth_error",
    [
        ProxyException(
            message="Authentication Error, No api key passed in.",
            type=ProxyErrorTypes.auth_error,
            param=None,
            code=status.HTTP_401_UNAUTHORIZED,
        ),
        Exception("No api key passed in."),
    ],
)
async def test_auth_failure_stays_401_when_prisma_is_not_installed(
    auth_error: Exception, allow_requests_on_db_unavailable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "prisma", None)

    with (
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch("litellm.proxy.auth.auth_exception_handler.seed_request_identity"),
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": allow_requests_on_db_unavailable},
        ),
        pytest.raises(ProxyException) as exc_info,
    ):
        await UserAPIKeyAuthExceptionHandler.handle_authentication_error(
            auth_error, MagicMock(), {}, "/v1/models", None, ""
        )

    assert int(exc_info.value.code) == status.HTTP_401_UNAUTHORIZED, exc_info.value.message


@pytest.mark.asyncio
async def test_database_outage_still_gets_fallback_identity_when_prisma_is_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "prisma", None)

    with patch("litellm.proxy.proxy_server.general_settings", {"allow_requests_on_db_unavailable": True}):
        identity: Final = await UserAPIKeyAuthExceptionHandler.handle_authentication_error(
            httpx.ConnectError("connection refused"), MagicMock(), {}, "/v1/models", None, ""
        )

    assert identity.user_id == DB_UNAVAILABLE_FALLBACK_USER_ID


@pytest.mark.asyncio
async def test_handle_authentication_error_budget_exceeded():
    handler = UserAPIKeyAuthExceptionHandler()

    # Mock request and other dependencies
    mock_request = MagicMock()
    mock_request_data = {}
    mock_route = "/test"
    mock_span = None
    mock_api_key = "test-key"

    # Test with budget exceeded error
    from litellm.exceptions import BudgetExceededError

    budget_error = BudgetExceededError(message="Budget exceeded", current_cost=100, max_budget=100)

    with pytest.raises(ProxyException) as exc_info:
        await handler.handle_authentication_error(
            budget_error,
            mock_request,
            mock_request_data,
            mock_route,
            mock_span,
            mock_api_key,
        )

    assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
    assert int(exc_info.value.code) == status.HTTP_422_UNPROCESSABLE_CONTENT


@pytest.mark.asyncio
async def test_route_passed_to_post_call_failure_hook():
    """
    This route is used by proxy track_cost_callback's async_post_call_failure_hook to check if the route is an LLM route
    """
    handler = UserAPIKeyAuthExceptionHandler()

    # Mock request and other dependencies
    mock_request = MagicMock()
    mock_request_data = {}
    test_route = "/custom/route"
    mock_span = None
    mock_api_key = "test-key"

    # Mock proxy_logging_obj.post_call_failure_hook
    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
        new_callable=AsyncMock,
    ) as mock_post_call_failure_hook:
        # Test with DB connection error
        with patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ):
            try:
                await handler.handle_authentication_error(
                    PrismaError(),
                    mock_request,
                    mock_request_data,
                    test_route,
                    mock_span,
                    mock_api_key,
                )
            except Exception as e:
                pass
            asyncio.sleep(1)
            # Verify post_call_failure_hook was called with the correct route
            mock_post_call_failure_hook.assert_called_once()
            call_args = mock_post_call_failure_hook.call_args[1]
            assert call_args["user_api_key_dict"].request_route == test_route


@pytest.mark.asyncio
async def test_dynamic_route_normalized_on_auth_failure():
    handler = UserAPIKeyAuthExceptionHandler()

    with (
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
        ) as mock_post_call_failure_hook,
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.general_settings", {}
        ),
        pytest.raises(ProxyException),
    ):
        await handler.handle_authentication_error(
            HTTPException(status_code=401, detail="Authentication Error, Invalid proxy server token passed"),
            MagicMock(),
            {},
            "/v1/responses/resp_attacker_controlled_id",
            None,
            "sk-doesnotexist",
        )

    hook_kwargs = mock_post_call_failure_hook.call_args.kwargs
    assert hook_kwargs["route"] == "/v1/responses/resp_attacker_controlled_id"
    assert hook_kwargs["user_api_key_dict"].request_route == "/v1/responses/{response_id}"


@pytest.mark.asyncio
async def test_resolved_identity_exported_on_auth_failure():
    """Regression: when auth fails AFTER the key/team/user identity is resolved
    (e.g. an expired key), that identity must still reach the failure logging /
    span instead of being dropped for a blank UserAPIKeyAuth. Before the fix the
    handler built a fresh empty object, so the failed trace showed no team alias,
    team id, or metadata."""
    handler = UserAPIKeyAuthExceptionHandler()

    resolved_identity = UserAPIKeyAuth(
        token="hashed-token",
        team_id="team-123",
        team_alias="acme-team",
        user_id="user-456",
        metadata={"foo": "bar"},
        team_metadata={"baz": "qux"},
    )

    expired_key_error = ProxyException(
        message="Authentication Error - Expired Key.",
        type=ProxyErrorTypes.expired_key,
        param="sk-...",
        code=status.HTTP_401_UNAUTHORIZED,
    )

    seeded = {}

    def _capture_seed(user_api_key_dict, model=None):
        seeded["dict"] = user_api_key_dict
        seeded["model"] = model

    with (
        patch(
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity",
            side_effect=_capture_seed,
        ) as mock_seed,
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
        ) as mock_hook,
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException):
            await handler.handle_authentication_error(
                expired_key_error,
                MagicMock(),
                {"model": "gpt-4o"},
                "/v1/chat/completions",
                None,
                "sk-raw-key",
                resolved_identity=resolved_identity,
            )

    # The identity that auth already resolved is what gets logged on failure.
    logged = mock_hook.call_args[1]["user_api_key_dict"]
    assert logged.team_id == "team-123"
    assert logged.team_alias == "acme-team"
    assert logged.user_id == "user-456"
    assert logged.metadata == {"foo": "bar"}
    assert logged.team_metadata == {"baz": "qux"}
    assert logged.request_route == "/v1/chat/completions"

    # And it is stamped onto the span eagerly, before the request is rejected.
    mock_seed.assert_called_once()
    assert seeded["dict"] is logged
    assert seeded["dict"].team_alias == "acme-team"
    assert seeded["model"] == "gpt-4o"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log_identity_enabled, resolved_identity, expected_fragment, absent_fragment",
    [
        pytest.param(
            True,
            UserAPIKeyAuth(
                token="hashed-token",
                key_alias="skip-laptop-key",
                user_id="skip-user",
                user_email="skip@example.com",
                team_id="team-123",
                team_alias="research-team",
            ),
            "Key Identity: key_alias=skip-laptop-key user_id=skip-user user_email=skip@example.com "
            "team_id=team-123 team_alias=research-team",
            None,
            id="expired_key_owner_named_in_log",
        ),
        pytest.param(
            True,
            UserAPIKeyAuth(token="hashed-token", user_id="skip-user"),
            "Key Identity: user_id=skip-user",
            "key_alias=",
            id="unset_fields_omitted",
        ),
        pytest.param(
            True,
            UserAPIKeyAuth(token="hashed-token", team_alias="ops\nRequester IP Address:10.0.0.1"),
            "Key Identity: team_alias=ops\\nRequester IP Address:10.0.0.1",
            "\nRequester IP Address:10.0.0.1",
            id="control_chars_in_alias_cannot_forge_log_lines",
        ),
        pytest.param(True, None, None, "Key Identity", id="unknown_key_has_no_identity_line"),
        pytest.param(
            False,
            UserAPIKeyAuth(token="hashed-token", key_alias="skip-laptop-key", user_email="skip@example.com"),
            None,
            "Key Identity",
            id="identity_logging_is_opt_in_and_off_by_default",
        ),
    ],
)
async def test_expired_key_error_log_names_the_key_owner(
    log_identity_enabled, resolved_identity, expected_fragment, absent_fragment, caplog, monkeypatch
):
    """With `litellm.log_auth_failure_key_identity` on, an expired key rejection is logged with the
    key alias, user and team auth already resolved, so an operator can trace the caller from the
    log line alone. It defaults off because some deployments must keep PII out of logs."""
    monkeypatch.setattr(litellm, "log_auth_failure_key_identity", log_identity_enabled)
    handler = UserAPIKeyAuthExceptionHandler()
    expired_key_error = ProxyException(
        message="Authentication Error - Expired Key.",
        type=ProxyErrorTypes.expired_key,
        param="sk-...",
        code=status.HTTP_401_UNAUTHORIZED,
    )

    with (
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch("litellm.proxy.auth.auth_exception_handler.seed_request_identity"),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        verbose_proxy_logger.propagate = True
        try:
            with caplog.at_level("WARNING", logger="LiteLLM Proxy"), pytest.raises(ProxyException):
                await handler.handle_authentication_error(
                    expired_key_error,
                    MagicMock(),
                    {"model": "gpt-4o"},
                    "/v1/chat/completions",
                    None,
                    "sk-raw-key",
                    resolved_identity=resolved_identity,
                )
        finally:
            verbose_proxy_logger.propagate = False

    records = [r for r in caplog.records if "user_api_key_auth(): Exception occured" in r.getMessage()]
    assert len(records) == 1, [r.getMessage() for r in caplog.records]
    logged = records[0].getMessage()
    assert "Expired Key" in logged and "Requester IP Address:" in logged, logged
    if expected_fragment is not None:
        assert expected_fragment in logged, logged
    if absent_fragment is not None:
        assert absent_fragment not in logged, logged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "looked_up, logged_fragment, absent_fragment",
    [
        pytest.param(
            "d748053a" * 8,
            "Exception occured - Authentication Error, Invalid proxy server token passed. key="
            + "d748053a" * 8
            + ", not found in db. Create key via `/key/generate` call.",
            None,
            id="operator_wording_and_hash_kept_in_log",
        ),
        pytest.param(
            "abc\nforged log line",
            "key=abc\\nforged log line, not found in db",
            "\nforged log line",
            id="control_chars_in_hash_cannot_forge_log_lines",
        ),
    ],
)
async def test_unknown_key_error_log_keeps_the_operator_wording_the_401_hides(
    looked_up, logged_fragment, absent_fragment, caplog
):
    """A wrong key gets a generic 401, while the one auth failure log line, a WARNING with no
    traceback, keeps the operator wording and the hash that was looked up, next to the requester IP."""
    from litellm.constants import INVALID_API_KEY_ERROR_MESSAGE
    from litellm.proxy.auth.resolvers.exceptions import KeyNotFoundError

    with (
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch("litellm.proxy.auth.auth_exception_handler.seed_request_identity"),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        verbose_proxy_logger.propagate = True
        try:
            with caplog.at_level("WARNING", logger="LiteLLM Proxy"), pytest.raises(ProxyException) as exc_info:
                await UserAPIKeyAuthExceptionHandler().handle_authentication_error(
                    KeyNotFoundError(looked_up),
                    MagicMock(),
                    {"model": "gpt-4o"},
                    "/v1/chat/completions",
                    None,
                    "sk-raw-key",
                )
        finally:
            verbose_proxy_logger.propagate = False

    assert exc_info.value.message == INVALID_API_KEY_ERROR_MESSAGE
    records = [r for r in caplog.records if "user_api_key_auth(): Exception occured" in r.getMessage()]
    assert len(records) == 1, [r.getMessage() for r in caplog.records]
    assert records[0].levelname == "WARNING" and records[0].exc_info is None
    logged = records[0].getMessage()
    assert "Requester IP Address:" in logged and logged_fragment in logged, logged
    if absent_fragment is not None:
        assert absent_fragment not in logged, logged


@pytest.mark.asyncio
async def test_auth_failure_without_resolved_identity_still_logs():
    """When auth fails before any identity is resolved (e.g. an unknown key),
    the handler must still log a usable object carrying the raw api key and
    route, not crash on the missing identity."""
    handler = UserAPIKeyAuthExceptionHandler()

    with (
        patch(
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity",
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
        ) as mock_hook,
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException):
            await handler.handle_authentication_error(
                ProxyException(
                    message="Invalid API key",
                    type=ProxyErrorTypes.auth_error,
                    param=None,
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
                MagicMock(),
                {},
                "/v1/chat/completions",
                None,
                "sk-unknown",
            )

    logged = mock_hook.call_args[1]["user_api_key_dict"]
    # Raw key must NOT land on the object — it would be promoted into telemetry
    # as litellm.api_key.hash and leak a real sk-... to anyone reading the trace.
    assert logged.api_key != "sk-unknown"
    assert logged.api_key == UserAPIKeyAuth(api_key="sk-unknown").api_key
    assert logged.request_route == "/v1/chat/completions"


def _http_request(client_host: str | None = "10.1.2.3", headers: dict[str, str] | None = None) -> Request:
    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "server": ("testserver", 80),
            "client": (client_host, 51234) if client_host is not None else None,
            "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
        }
    )


class _AuthFailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.data: dict[str, object] | None = None
        self.error: Exception | None = None

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException | None:
        self.data = dict(request_data)
        self.error = original_exception
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("request_data", [[], None, "metadata", 1, True])
@pytest.mark.parametrize("error_kind", ["auth", "budget", "database"])
async def test_auth_error_preserves_classification_with_non_object_context(
    monkeypatch: pytest.MonkeyPatch, request_data: object, error_kind: str
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(litellm, "budget_exceeded_status_code", 429)
    errors: Final = {
        "auth": HTTPException(status_code=401, detail="Invalid API key"),
        "budget": BudgetExceededError(current_cost=2, max_budget=1),
        "database": httpx.ConnectError("Database unavailable"),
    }
    error: Final = errors[error_kind]
    expected: Final = _as_proxy_exception(error)
    recorder: Final = _AuthFailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(proxy_server, "general_settings", {"allow_requests_on_db_unavailable": False})

    with pytest.raises(ProxyException) as exc_info:
        await UserAPIKeyAuthExceptionHandler.handle_authentication_error(
            error,
            _http_request(headers={"user-agent": "shape-regression"}),
            request_data,
            "/key/info",
            None,
            "sk-test",
        )

    assert exc_info.value.code == expected.code
    assert exc_info.value.type == expected.type
    assert exc_info.value.message == expected.message
    assert recorder.error is error
    assert recorder.data is not None
    metadata: Final = recorder.data["metadata"]
    assert isinstance(metadata, Mapping)
    assert metadata["requester_ip_address"] == "10.1.2.3"
    assert metadata["user_agent"] == "shape-regression"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auth_error, general_settings, request_kwargs, expected_ip",
    [
        pytest.param(
            ProxyException(
                message="Invalid API key",
                type=ProxyErrorTypes.auth_error,
                param=None,
                code=status.HTTP_401_UNAUTHORIZED,
            ),
            {"allow_requests_on_db_unavailable": False},
            {},
            "10.1.2.3",
            id="401_socket_peer",
        ),
        pytest.param(
            ProxyException(
                message="Invalid API key",
                type=ProxyErrorTypes.auth_error,
                param=None,
                code=status.HTTP_401_UNAUTHORIZED,
            ),
            {"allow_requests_on_db_unavailable": False, "use_x_forwarded_for": True},
            {"headers": {"x-forwarded-for": "203.0.113.9"}},
            "203.0.113.9",
            id="401_x_forwarded_for",
        ),
        pytest.param(
            BudgetExceededError(message="Budget exceeded", current_cost=100, max_budget=100),
            {"allow_requests_on_db_unavailable": False},
            {},
            "10.1.2.3",
            id="422_budget_exceeded",
        ),
    ],
)
async def test_auth_failure_logs_requester_ip_address(
    auth_error: Exception,
    general_settings: dict[str, bool],
    request_kwargs: dict[str, dict[str, str]],
    expected_ip: str,
) -> None:
    """401s and budget 422s are rejected before `add_litellm_data_to_request` stamps
    the caller IP, so without this the failure logs (spend logs, prometheus client_ip)
    had no IP, and a 401 rarely carries a key or user identity either."""
    with (
        patch("litellm.proxy.auth.auth_exception_handler.seed_request_identity"),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_hook,
        patch("litellm.proxy.proxy_server.general_settings", general_settings),
    ):
        with pytest.raises(ProxyException):
            await UserAPIKeyAuthExceptionHandler._handle_authentication_error(
                auth_error,
                _http_request(**request_kwargs),
                {"model": "gpt-4o"},
                "/v1/chat/completions",
                None,
                "sk-bad-key",
            )

    logged_request_data = mock_hook.call_args[1]["request_data"]
    assert logged_request_data["metadata"]["requester_ip_address"] == expected_ip


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
async def test_auth_failure_replaces_a_client_supplied_requester_ip_address(metadata_key):
    """Auth rejections run before the proxy records the caller, so an IP or User-Agent in the
    body's metadata came from the client and is replaced by the request's own."""
    with (
        patch("litellm.proxy.auth.auth_exception_handler.seed_request_identity"),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_hook,
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException):
            await UserAPIKeyAuthExceptionHandler._handle_authentication_error(
                ProxyException(
                    message="Invalid API key",
                    type=ProxyErrorTypes.auth_error,
                    param=None,
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
                _http_request(),
                {metadata_key: {"requester_ip_address": "198.51.100.4", "user_agent": "forged/1"}},
                "/v1/chat/completions",
                None,
                "sk-bad-key",
            )

    logged_metadata = mock_hook.call_args[1]["request_data"][metadata_key]
    assert logged_metadata["requester_ip_address"] == "10.1.2.3"
    assert "user_agent" not in logged_metadata


@pytest.mark.asyncio
async def test_auth_failure_ip_uses_litellm_metadata_when_present():
    """Routes that keep proxy metadata under `litellm_metadata` (e.g. /responses) must
    get the IP there, since that is the dict the logging layer reads for them."""
    with (
        patch("litellm.proxy.auth.auth_exception_handler.seed_request_identity"),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_hook,
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException):
            await UserAPIKeyAuthExceptionHandler._handle_authentication_error(
                ProxyException(
                    message="Invalid API key",
                    type=ProxyErrorTypes.auth_error,
                    param=None,
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
                _http_request(),
                {"litellm_metadata": {}, "metadata": {"user_supplied": "keep-me"}},
                "/v1/responses",
                None,
                "sk-bad-key",
            )

    logged_request_data = mock_hook.call_args[1]["request_data"]
    assert logged_request_data["litellm_metadata"]["requester_ip_address"] == "10.1.2.3"
    assert logged_request_data["metadata"] == {"user_supplied": "keep-me"}


@pytest.mark.asyncio
async def test_auth_failure_ip_stamp_does_not_mutate_callers_request_data():
    """The handler must not rewrite the caller's dict; the IP is for the failure log only."""
    request_data = {"model": "gpt-4o"}

    with (
        patch("litellm.proxy.auth.auth_exception_handler.seed_request_identity"),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException):
            await UserAPIKeyAuthExceptionHandler._handle_authentication_error(
                ProxyException(
                    message="Invalid API key",
                    type=ProxyErrorTypes.auth_error,
                    param=None,
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
                _http_request(),
                request_data,
                "/v1/chat/completions",
                None,
                "sk-bad-key",
            )

    assert request_data == {"model": "gpt-4o"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_data, metadata_key, route",
    [
        pytest.param({"model": "gpt-4o"}, "metadata", "/v1/chat/completions", id="chat_metadata"),
        pytest.param({"litellm_metadata": {}}, "litellm_metadata", "/v1/responses", id="responses_litellm_metadata"),
    ],
)
async def test_auth_failure_logs_user_agent(request_data: dict[str, object], metadata_key: str, route: str) -> None:
    """Auth gate rejections never reach `add_litellm_data_to_request`, which is what
    stamps `user_agent`, so the failure spend log and prometheus `user_agent` label
    had nothing to identify an abusive client by."""
    with (
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity"
        ),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_hook,
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException):
            await UserAPIKeyAuthExceptionHandler._handle_authentication_error(
                ProxyException(
                    message="Invalid API key",
                    type=ProxyErrorTypes.auth_error,
                    param=None,
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
                _http_request(headers={"user-agent": "abusive-client/9.9"}),
                request_data,
                route,
                None,
                "sk-bad-key",
            )

    logged_metadata = mock_hook.call_args[1]["request_data"][metadata_key]
    assert logged_metadata["user_agent"] == "abusive-client/9.9"
    assert logged_metadata["requester_ip_address"] == "10.1.2.3"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, body",
    [
        pytest.param("/v1/responses", {"input": "hi", "metadata": {"native": "keep-me"}}, id="responses"),
        pytest.param("/v1/messages", {"messages": [], "metadata": {"native": "keep-me"}}, id="messages"),
    ],
)
async def test_auth_failure_client_context_survives_spend_logs_header_on_litellm_metadata_routes(
    route: str, body: dict[str, object]
) -> None:
    """Callbacks on these routes read `litellm_metadata`, which the spend-logs header creates,
    so the caller's IP and User-Agent must land there and not only in `metadata`."""
    with (
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity"
        ),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_hook,
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException):
            await UserAPIKeyAuthExceptionHandler._handle_authentication_error(
                ProxyException(
                    message="Invalid API key",
                    type=ProxyErrorTypes.auth_error,
                    param=None,
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
                _http_request(
                    headers={
                        "user-agent": "abusive-client/9.9",
                        "x-litellm-spend-logs-metadata": '{"marker": "routed"}',
                    }
                ),
                {"model": "gpt-4o", **body},
                route,
                None,
                "sk-bad-key",
            )

    logged: Final = mock_hook.call_args[1]["request_data"]
    assert logged["litellm_metadata"] == {
        "requester_ip_address": "10.1.2.3",
        "user_agent": "abusive-client/9.9",
        "spend_logs_metadata": {"marker": "routed"},
    }
    assert logged["metadata"]["native"] == "keep-me"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_data, metadata_key, route, header",
    [
        pytest.param(
            {"model": "gpt-4o"}, "metadata", "/v1/completions", "litellm-enable-message-redaction", id="metadata"
        ),
        pytest.param(
            {"litellm_metadata": {}},
            "litellm_metadata",
            "/v1/responses",
            "x-litellm-enable-message-redaction",
            id="litellm_metadata",
        ),
    ],
)
async def test_auth_failure_logs_the_redaction_header(
    request_data: dict[str, object], metadata_key: str, route: str, header: str
) -> None:
    """Auth gate rejections never reach `add_litellm_data_to_request`, which is what
    records the request headers, so the failure log could not tell that the caller
    asked for redaction."""
    with (
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity"
        ),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_hook,
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException):
            await UserAPIKeyAuthExceptionHandler._handle_authentication_error(
                ProxyException(
                    message="Invalid API key",
                    type=ProxyErrorTypes.auth_error,
                    param=None,
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
                _http_request(headers={header: "true", "authorization": "Bearer sk-bad-key"}),
                request_data,
                route,
                None,
                "sk-bad-key",
            )

    assert mock_hook.call_args[1]["request_data"][metadata_key]["headers"] == {header: "true"}


@pytest.mark.asyncio
async def test_auth_failure_without_headers_scope_still_raises_original_error() -> None:
    """A request scope with no `headers` entry must surface the auth error itself, not a
    `KeyError` from reading the User-Agent."""
    with (
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity"
        ),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_hook,
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        with pytest.raises(ProxyException) as exc_info:
            await UserAPIKeyAuthExceptionHandler._handle_authentication_error(
                ProxyException(
                    message="Invalid API key",
                    type=ProxyErrorTypes.auth_error,
                    param=None,
                    code=status.HTTP_401_UNAUTHORIZED,
                ),
                Request(scope={"type": "http"}),
                {"model": "gpt-4o"},
                "/v1/chat/completions",
                None,
                "sk-bad-key",
            )

    assert str(exc_info.value.code) == str(status.HTTP_401_UNAUTHORIZED)
    assert "user_agent" not in mock_hook.call_args[1]["request_data"].get("metadata", {})


def _marked_malformed_key_error() -> HTTPException:
    """Build the malformed-key 401 as its raise site does: marker stamped on it."""
    error = HTTPException(status_code=401, detail="LiteLLM Virtual Key expected. Received=test")
    setattr(error, INVALID_VIRTUAL_KEY_ERROR_MARKER, True)
    return error


async def _reject_and_read_failure_row(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    route: str,
    headers: dict[str, str],
    request_data: dict[str, object],
    recorder: _AuthFailureRecorder | None = None,
) -> tuple[ProxyException, Mapping[str, object]]:
    from litellm.proxy import proxy_server
    from litellm.proxy.db import db_spend_update_writer as writer_module

    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_server.proxy_logging_obj)
    monkeypatch.setattr(database, "spend_log_transactions", [])
    monkeypatch.setattr(database, "_spend_log_transactions_lock", asyncio.Lock())
    spend_writer: Final = DBSpendUpdateWriter()
    monkeypatch.setattr(writer_module, "request_error_accumulator", RequestErrorAccumulator())
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [*([recorder] if recorder is not None else []), ProxyDBLogger(spend_writer=lambda: spend_writer)],
    )
    monkeypatch.setattr(proxy_server, "general_settings", {"allow_requests_on_db_unavailable": False})
    try:
        with pytest.raises(ProxyException) as exc_info:
            await UserAPIKeyAuthExceptionHandler.handle_authentication_error(
                error, _http_request(headers=headers), request_data, route, None, "sk-test"
            )
    finally:
        await drain_logging_tasks()
        rows: Final = await dequeue_spend_logs(database, len(database.spend_log_transactions))
    (row,) = rows
    row_metadata: Final = json.loads(row["metadata"])
    assert isinstance(row_metadata, dict)
    return exc_info.value, row_metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_kind, expect_invalid_key",
    [("budget", False), ("unauthorized", False), ("malformed_key", True)],
)
async def test_auth_failure_row_keeps_spend_logs_metadata_header(
    monkeypatch: pytest.MonkeyPatch, error_kind: str, expect_invalid_key: bool
) -> None:
    monkeypatch.setattr(litellm, "budget_exceeded_status_code", 429)
    errors: Final = {
        "budget": BudgetExceededError(current_cost=2, max_budget=1),
        "unauthorized": HTTPException(status_code=401, detail="Invalid API key"),
        "malformed_key": _marked_malformed_key_error(),
    }
    error: Final = errors[error_kind]
    expected: Final = _as_proxy_exception(error)

    raised, row_metadata = await _reject_and_read_failure_row(
        monkeypatch,
        error,
        "/v1/chat/completions",
        {"x-litellm-spend-logs-metadata": '{"marker": "rejected-call", "attempt": 2}'},
        {"model": "gpt-4o"},
    )

    assert (raised.code, raised.type, raised.message) == (expected.code, expected.type, expected.message)
    assert is_invalid_virtual_key_error(raised) is expect_invalid_key
    assert row_metadata["status"] == "failure"
    assert row_metadata["spend_logs_metadata"] == {"marker": "rejected-call", "attempt": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header, body, expected",
    [
        pytest.param(
            '{"marker": "header"}',
            {"metadata": {"spend_logs_metadata": {"marker": "body"}}},
            {"marker": "header"},
            id="header_overrides_body_like_successful_requests",
        ),
        pytest.param(
            '{"marker": "header"}',
            {"metadata": {}, "litellm_metadata": {"spend_logs_metadata": {"marker": "body"}}},
            {"marker": "header"},
            id="chat_body_with_both_metadata_buckets",
        ),
        pytest.param("{}", {"metadata": {"spend_logs_metadata": {"marker": "body"}}}, {}, id="empty_object_header"),
        pytest.param(
            "{not json", {"metadata": {"spend_logs_metadata": {"marker": "body"}}}, {"marker": "body"}, id="malformed"
        ),
        pytest.param(
            '["marker"]', {"metadata": {"spend_logs_metadata": {"marker": "body"}}}, {"marker": "body"}, id="non_object"
        ),
        pytest.param(None, {"metadata": {"spend_logs_metadata": {"marker": "body"}}}, {"marker": "body"}, id="missing"),
        pytest.param("{not json", {"metadata": {}}, None, id="malformed_without_body_value"),
        pytest.param(None, {"metadata": {}}, None, id="missing_without_body_value"),
    ],
)
async def test_auth_failure_row_spend_logs_metadata_precedence(
    monkeypatch: pytest.MonkeyPatch,
    header: str | None,
    body: dict[str, object],
    expected: dict[str, object] | None,
) -> None:
    request_data: Final[dict[str, object]] = {"model": "gpt-4o", **body}
    original_request_data: Final = copy.deepcopy(request_data)

    _, row_metadata = await _reject_and_read_failure_row(
        monkeypatch,
        HTTPException(status_code=401, detail="Invalid API key"),
        "/v1/chat/completions",
        {"x-litellm-spend-logs-metadata": header} if header is not None else {},
        request_data,
    )

    assert row_metadata["spend_logs_metadata"] == expected
    assert request_data == original_request_data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, body",
    [
        pytest.param("/v1/responses", {"input": "hi", "metadata": {"native": "keep-me"}}, id="responses"),
        pytest.param("/v1/messages", {"messages": [], "metadata": {"native": "keep-me"}}, id="messages"),
    ],
)
async def test_auth_failure_row_keeps_spend_logs_metadata_header_on_litellm_metadata_routes(
    monkeypatch: pytest.MonkeyPatch, route: str, body: dict[str, object]
) -> None:
    request_data: Final[dict[str, object]] = {"model": "gpt-4o", **body}
    original_request_data: Final = copy.deepcopy(request_data)
    recorder: Final = _AuthFailureRecorder()

    _, row_metadata = await _reject_and_read_failure_row(
        monkeypatch,
        BudgetExceededError(current_cost=2, max_budget=1),
        route,
        {"x-litellm-spend-logs-metadata": '{"marker": "routed"}'},
        request_data,
        recorder,
    )

    assert row_metadata["spend_logs_metadata"] == {"marker": "routed"}
    assert recorder.data is not None
    litellm_metadata: Final = recorder.data["litellm_metadata"]
    metadata: Final = recorder.data["metadata"]
    assert isinstance(litellm_metadata, Mapping)
    assert isinstance(metadata, Mapping)
    assert litellm_metadata["spend_logs_metadata"] == {"marker": "routed"}
    assert metadata["native"] == "keep-me"
    assert request_data == original_request_data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auth_error,expect_traceback,expect_level",
    [
        pytest.param(
            ProxyException(message="Authentication Error", type=ProxyErrorTypes.auth_error, param=None, code=401),
            False,
            "WARNING",
            id="proxy_exception_401_warning_no_traceback",
        ),
        pytest.param(ValueError("unexpected internal error"), True, "ERROR", id="unexpected_error_keeps_traceback"),
        pytest.param(
            Exception("No api key passed in."),
            True,
            "ERROR",
            id="bare_exception_coerced_to_401_still_keeps_traceback",
        ),
        pytest.param(
            _marked_malformed_key_error(),
            False,
            "WARNING",
            id="malformed_virtual_key_warning_no_traceback",
        ),
        pytest.param(
            HTTPException(status_code=401, detail="LiteLLM Virtual Key expected. Received=test"),
            False,
            "WARNING",
            id="http_exception_401_warning_no_traceback",
        ),
        pytest.param(
            ProxyException(message="Forbidden", type=ProxyErrorTypes.auth_error, param=None, code=403),
            False,
            "ERROR",
            id="403_stays_error_without_traceback",
        ),
    ],
)
async def test_handle_authentication_error_traceback_only_for_unexpected_errors(
    auth_error, expect_traceback, expect_level, caplog
):
    """Regression for LIT-6043: expected 4xx auth rejections must not format a
    traceback via logger.exception; malformed virtual keys log at WARNING."""
    handler = UserAPIKeyAuthExceptionHandler()

    with (
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity",
        ),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
    ):
        verbose_proxy_logger.propagate = True
        try:
            try:
                raise auth_error
            except Exception as caught:
                with (
                    caplog.at_level(expect_level, logger="LiteLLM Proxy"),
                    pytest.raises((ProxyException, HTTPException)),
                ):
                    await handler.handle_authentication_error(
                        caught,
                        MagicMock(),
                        {},
                        "/v1/chat/completions",
                        None,
                        "sk-bad-key",
                    )
        finally:
            verbose_proxy_logger.propagate = False

    records = [r for r in caplog.records if "user_api_key_auth(): Exception occured" in r.getMessage()]
    assert len(records) == 1
    assert (records[0].exc_info is not None) is expect_traceback
    assert records[0].levelname == expect_level
    expected_logger_name = "LiteLLM Proxy.stdout" if expect_level == "WARNING" else "LiteLLM Proxy"
    assert records[0].name == expected_logger_name


_DENIED_CLIENT_MESSAGE = (
    "The requested model 'gpt-5.6' is not available for this API key, or the model name is invalid. "
    "Check the models available to you and try again."
)


def _denied_proxy_exception() -> ModelAccessDeniedProxyException:
    return ModelAccessDeniedProxyException(
        message=_DENIED_CLIENT_MESSAGE,
        internal_message="key not allowed to access model. This key can only access models=['internal-models']. "
        "Tried to access gpt-5.6\r\nWARNING forged log line",
        type=ProxyErrorTypes.key_model_access_denied,
        param="model",
        code=status.HTTP_403_FORBIDDEN,
    )


def _denied_jwt_exception() -> ModelAccessDeniedHTTPException:
    return ModelAccessDeniedHTTPException(
        internal_message="Role=engineer not allowed to call model=gpt-5.6\r\nWARNING forged log line. "
        "Allowed models=['internal-models']",
        status_code=status.HTTP_403_FORBIDDEN,
        detail=_DENIED_CLIENT_MESSAGE,
        error_type=ProxyErrorTypes.key_model_access_denied,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_denial",
    [
        pytest.param(_denied_proxy_exception, id="proxy_exception"),
        pytest.param(_denied_jwt_exception, id="jwt_http_exception"),
    ],
)
async def test_handle_authentication_error_keeps_internal_message_on_model_access_denial(make_denial, caplog):
    handler = UserAPIKeyAuthExceptionHandler()
    denial = make_denial()

    with (
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.auth.auth_exception_handler.seed_request_identity",
        ),
        patch(  # test-quality-ok: handler reads proxy_server globals at call time
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ),
        caplog.at_level("WARNING", logger="LiteLLM Proxy"),
        pytest.raises(ModelAccessDeniedProxyException) as exc_info,
    ):
        await handler.handle_authentication_error(denial, MagicMock(), {}, "/v1/chat/completions", None, "sk-bad-key")

    assert exc_info.value.code == str(status.HTTP_403_FORBIDDEN)
    assert "internal-models" not in str(exc_info.value.message)
    assert exc_info.value.internal_message == denial.internal_message
    assert [r for r in caplog.records if r.levelname == "WARNING" and "internal-models" in r.getMessage()] == []


def test_as_proxy_exception_keeps_jwt_scope_denial_message_shape_and_types_it_as_a_model_denial():
    detail = {"error": _DENIED_CLIENT_MESSAGE}
    denial = ModelAccessDeniedHTTPException(
        internal_message="model=gpt-5.6 not allowed. Allowed_models=['internal-models']",
        status_code=status.HTTP_403_FORBIDDEN,
        detail=detail,
        error_type=ProxyErrorTypes.key_model_access_denied,
    )
    plain = _as_proxy_exception(HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=detail))

    converted = _as_proxy_exception(denial)

    assert converted.to_dict() == {**plain.to_dict(), "type": ProxyErrorTypes.key_model_access_denied}
    assert converted.internal_message == denial.internal_message


@pytest.mark.parametrize(
    "auth_failure",
    [
        pytest.param(HTTPException(status_code=401, detail="Authentication Error, invalid key"), id="http_exception"),
        pytest.param(Exception("Invalid proxy server token passed"), id="bare_exception"),
    ],
)
def test_auth_failure_error_body_carries_a_json_null_param(auth_failure: Exception) -> None:
    body = json.loads(json.dumps({"error": _as_proxy_exception(auth_failure).to_dict()}))

    assert body["error"]["type"] == ProxyErrorTypes.auth_error.value
    assert body["error"]["param"] is None


_ORG_S3_ENTRY: Final = {"callback_name": "s3_v2", "callback_vars": {"s3_bucket_name": "org-logs"}}


class _OrgCache:
    """The auth cache, answering every organization read with ``answer`` and counting them."""

    def __init__(self, answer: Callable[[], Awaitable[object]]) -> None:
        self.answer: Final = answer
        self.reads = 0

    async def async_get_cache(self, *args: object, **kwargs: object) -> object:
        self.reads += 1
        return await self.answer()

    async def async_set_cache(self, *args: object, **kwargs: object) -> None:
        return None


async def _refuse(
    monkeypatch: pytest.MonkeyPatch,
    identity: UserAPIKeyAuth | None,
    cache: _OrgCache,
    general_settings: Mapping[str, object] = MappingProxyType({}),
) -> tuple[ProxyException, UserAPIKeyAuth]:
    """The error a refused caller gets, and the identity its refusal is logged with."""
    hook: Final = AsyncMock(return_value=None)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook", hook)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", dict(general_settings))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock(name="a database no test may read"))
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    denied: Final = ProxyException(message="refused", type=ProxyErrorTypes.expired_key, param=None, code=401)
    with pytest.raises(ProxyException) as raised:
        await UserAPIKeyAuthExceptionHandler.handle_authentication_error(
            denied, MagicMock(), {"model": "gpt-4o"}, "/v1/chat/completions", None, "sk-raw", resolved_identity=identity
        )
    return raised.value, hook.await_args.kwargs["user_api_key_dict"]


def _org(metadata: dict[str, object] | None) -> LiteLLM_OrganizationTable:
    return LiteLLM_OrganizationTable(
        organization_id="org-1",
        organization_alias="The org",
        budget_id="budget-1",
        models=[],
        created_by="admin",
        updated_by="admin",
        metadata=metadata,
    )


@pytest.mark.asyncio
async def test_a_refusal_is_logged_with_the_s3_destination_of_the_organization_its_team_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata: Final = {"cost_center": "cc-1", "logging": [_ORG_S3_ENTRY]}
    identity: Final = UserAPIKeyAuth(api_key="hashed", team_id="team-1", org_id="org-1")
    _, logged = await _refuse(monkeypatch, identity, _OrgCache(AsyncMock(return_value=_org(metadata))))
    assert (logged.org_id, logged.organization_metadata, logged.organization_alias) == ("org-1", metadata, None)
    assert identity.organization_metadata is None


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [None, {}, {"cost_center": "cc-1"}, {"logging": {"level": "debug"}}])
async def test_a_refusal_is_logged_as_before_when_the_organization_has_no_s3_destination(
    monkeypatch: pytest.MonkeyPatch, metadata: dict[str, object] | None
) -> None:
    identity: Final = UserAPIKeyAuth(api_key="hashed", team_id="team-1", org_id="org-1")
    _, logged = await _refuse(monkeypatch, identity, _OrgCache(AsyncMock(return_value=_org(metadata))))
    assert (logged.org_id, logged.organization_metadata, logged.organization_alias) == ("org-1", None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "identity",
    [
        None,
        UserAPIKeyAuth(api_key="hashed", team_id="team-without-an-org"),
        UserAPIKeyAuth(api_key="hashed", org_id="org-1", organization_metadata={"logging": [_ORG_S3_ENTRY]}),
    ],
    ids=["unknown key", "no organization", "settings already loaded"],
)
async def test_a_refusal_looks_up_no_organization_it_does_not_need(
    monkeypatch: pytest.MonkeyPatch, identity: UserAPIKeyAuth | None
) -> None:
    cache: Final = _OrgCache(AsyncMock(return_value=_org({"logging": [_ORG_S3_ENTRY]})))
    _, logged = await _refuse(monkeypatch, identity, cache)
    assert cache.reads == 0
    assert logged.organization_metadata == (identity.organization_metadata if identity is not None else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["slow", "failed"])
async def test_an_organization_lookup_never_changes_or_holds_up_a_refusal(
    monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    async def unusable() -> object:
        if problem == "failed":
            raise ClientNotConnectedError()
        return await asyncio.sleep(600)

    identity: Final = UserAPIKeyAuth(api_key="hashed", team_id="team-1", org_id="org-1")
    refused, logged = await asyncio.wait_for(_refuse(monkeypatch, identity, _OrgCache(unusable)), timeout=30)
    assert (refused.message, refused.code, refused.type) == ("refused", "401", ProxyErrorTypes.expired_key)
    assert logged.organization_metadata is None


@pytest.mark.asyncio
@pytest.mark.parametrize("runs_common_checks", [False, True])
async def test_a_refusal_under_custom_auth_loads_the_organization_only_when_an_answered_request_does(
    monkeypatch: pytest.MonkeyPatch, runs_common_checks: bool
) -> None:
    metadata: Final = {"logging": [_ORG_S3_ENTRY]}
    cache: Final = _OrgCache(AsyncMock(return_value=_org(metadata)))
    identity: Final = UserAPIKeyAuth(api_key="hashed", org_id="org-1")
    monkeypatch.setattr("litellm.proxy.proxy_server.user_custom_auth", AsyncMock(name="the operator's own auth"))
    _, logged = await _refuse(
        monkeypatch, identity, cache, general_settings={"custom_auth_run_common_checks": runs_common_checks}
    )
    assert (cache.reads > 0) is runs_common_checks
    assert logged.organization_metadata == (metadata if runs_common_checks else None)
