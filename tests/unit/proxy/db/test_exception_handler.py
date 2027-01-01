import asyncio
import sys
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
from prisma import errors as prisma_errors
from prisma.engine.errors import BinaryNotFoundError, EngineConnectionError, EngineRequestError, NotConnectedError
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
from litellm.proxy._types import ProxyErrorTypes, ProxyException
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, db_write_never_sent, db_write_refused
from litellm.rust_bridge._rust import RustDatabaseFailure


# Test is_database_connection_error method
@pytest.mark.parametrize(
    "prisma_error",
    [
        HTTPClientClosedError(),
        ClientNotConnectedError(),
        PrismaError("can't reach database server"),
        PrismaError("connection refused"),
        PrismaError("timed out while connecting"),
    ],
)
def test_is_database_infrastructure_error_prisma_connection_errors(prisma_error):
    """
    Test that Prisma failures originating below the request are reported as
    infrastructure faults, so a caller is told the service failed rather than
    that its credentials did.
    """
    assert PrismaDBExceptionHandler.is_database_infrastructure_error(prisma_error) == True


@pytest.mark.parametrize(
    "prisma_error",
    [
        PrismaError(),
        PrismaError("validation failed on query"),
        DataError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        UniqueViolationError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        ForeignKeyViolationError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        MissingRequiredValueError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        RawQueryError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        TableNotFoundError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        RecordNotFoundError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
    ],
)
def test_is_database_transport_error_non_connection_prisma_errors(prisma_error):
    """Data-layer errors should not trigger reconnect — DB is reachable when these occur."""
    assert PrismaDBExceptionHandler.is_database_transport_error(prisma_error) == False


def test_is_database_connection_generic_errors():
    """
    Test non-Prisma error cases for database connection checking
    """
    assert PrismaDBExceptionHandler.is_database_connection_error(Exception("Regular error")) == False

    # Test with ProxyException (DB connection)
    db_proxy_exception = ProxyException(
        message="DB Connection Error",
        type=ProxyErrorTypes.no_db_connection,
        param="test-param",
    )
    assert PrismaDBExceptionHandler.is_database_connection_error(db_proxy_exception) == True

    # Test with non-DB error
    regular_exception = Exception("Regular error")
    assert PrismaDBExceptionHandler.is_database_connection_error(regular_exception) == False


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("connection refused"),
        TimeoutError("timed out"),
        OSError("network is unreachable"),
        asyncio.TimeoutError(),
        httpx.ConnectError("connection refused"),
        httpx.ConnectTimeout("connect timed out"),
        HTTPClientClosedError(),
        ClientNotConnectedError(),
        PrismaError("can't reach database server"),
        PrismaError(),
    ],
)
def test_is_database_service_unavailable_error_infra_failures(error):
    """Infrastructure-level failures (socket/connection/timeout, prisma
    transport, unknown PrismaError) mean the DB could not answer, so auth
    must surface 503 instead of treating a valid key as invalid."""
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(error) is True


def test_is_database_service_unavailable_error_prisma_p1001_masquerades_as_dataerror():
    """Real-world regression: prisma-client-py raises the P1001 "can't reach
    database server" connectivity failure as a DataError (a data-layer type).
    A type-only check would miss it and return 401 during a genuine outage;
    the message keyword must still classify it as service-unavailable -> 503."""
    p1001_as_dataerror = DataError(
        data={
            "user_facing_error": {
                "message": "Can't reach database server at `127.0.0.1`:`5499`",
                "meta": {"table": "t"},
            }
        }
    )
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(p1001_as_dataerror) is True


def test_is_prisma_data_error_only_true_for_dataerror():
    """The spend-log poison-row isolation gates on this: only a prisma
    ``DataError`` (the DB refused the data, e.g. a NUL byte) may be bisected
    into a per-row drop. A connectivity failure or any non-prisma exception
    must not be treated as a data rejection, so the whole batch surfaces."""
    import httpx

    data_error = DataError(data={"user_facing_error": {"message": "invalid byte sequence for encoding UTF8: 0x00"}})
    assert PrismaDBExceptionHandler.is_prisma_data_error(data_error) is True

    for non_data in (
        httpx.ConnectError("conn refused"),
        PrismaError("can't reach database server"),
        UniqueViolationError(data={"user_facing_error": {"meta": {"table": "t"}}}),
        RuntimeError("boom"),
    ):
        assert PrismaDBExceptionHandler.is_prisma_data_error(non_data) is False


def test_is_prisma_data_error_true_for_connection_masquerade_dataerror():
    """The P1001 outage prisma mislabels as a ``DataError`` is still a
    ``DataError`` by type, so this returns True; the spend-log helper relies on
    ``is_database_service_unavailable_error`` (not this check) to keep that
    outage on the retry path instead of dropping rows."""
    p1001_as_dataerror = DataError(
        data={"user_facing_error": {"message": "Can't reach database server at `127.0.0.1`:`5499`"}}
    )
    assert PrismaDBExceptionHandler.is_prisma_data_error(p1001_as_dataerror) is True
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(p1001_as_dataerror) is True


def test_is_database_service_unavailable_error_cached_plan_escapes_as_503():
    """Composes with the cached-plan retry: when that recovery fails and the
    Postgres "cached plan must not change result type" error escapes (raised by
    prisma as a data-layer RawQueryError), it is a transient stale-DB-state
    condition, not an invalid key, so it must classify as service-unavailable
    -> 503 rather than fall through to 401."""
    cached_plan_error = RawQueryError(
        data={
            "user_facing_error": {
                "message": "cached plan must not change result type",
                "meta": {"table": "t"},
            }
        }
    )
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(cached_plan_error) is True


def test_is_database_service_unavailable_error_prisma_engine_malformed_payload():
    """Real-world regression: at the instant the DB socket drops, the prisma
    query engine returns a malformed error payload (``user_facing_error.meta``
    is ``null``). prisma-client-py's ``handle_response_errors`` then crashes
    with ``AttributeError: 'NoneType' object has no attribute 'get'`` before it
    can raise the proper P1001 error. That bare AttributeError has no
    connection keyword, so without the prisma-engine-origin check it falls
    through to 401 on the first request of an outage. Reproduce the exact
    prisma crash and assert it classifies as service-unavailable -> 503."""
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
    with pytest.raises(AttributeError) as exc_info:
        prisma_engine_utils.handle_response_errors(None, malformed_payload)

    assert "no attribute 'get'" in str(exc_info.value)
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(exc_info.value) is True


def test_is_prisma_engine_internal_error_excludes_application_attributeerror():
    """The prisma-engine-origin check must stay narrow: a genuine AttributeError
    raised by application code (a real bug) must NOT be classified as
    service-unavailable, otherwise real bugs would silently become 503s."""

    def application_bug():
        none_value = None
        return none_value.get("oops")

    with pytest.raises(AttributeError) as exc_info:
        application_bug()

    assert PrismaDBExceptionHandler.is_prisma_engine_internal_error(exc_info.value) is False
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(exc_info.value) is False


def test_is_prisma_engine_internal_error_excludes_data_layer_prisma_error():
    """A data-layer ``PrismaError`` (the DB IS reachable and rejected the data)
    must stay 401. These are always raised from prisma internals, so the check
    excludes any ``PrismaError`` by type before inspecting the traceback."""
    data_layer_error = UniqueViolationError(data={"user_facing_error": {"meta": {"table": "t"}}})
    with pytest.raises(UniqueViolationError) as exc_info:
        raise data_layer_error
    e = exc_info.value
    assert PrismaDBExceptionHandler.is_prisma_engine_internal_error(e) is False


@pytest.mark.parametrize(
    "error",
    [
        DataError(data={"user_facing_error": {"meta": {"table": "t"}}}),
        UniqueViolationError(data={"user_facing_error": {"meta": {"table": "t"}}}),
        RecordNotFoundError(data={"user_facing_error": {"meta": {"table": "t"}}}),
        Exception("some unrelated error"),
        ValueError("bad value"),
    ],
)
def test_is_database_service_unavailable_error_excludes_non_infra(error):
    """Data-layer errors (the DB IS reachable and answered) and generic
    non-DB errors must NOT be classified as service-unavailable, otherwise a
    genuine 401 would be masked as a transient 503."""
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(error) is False


def _wrapped_like_get_user_object(original):
    """Reproduce get_user_object's exception contract (litellm/proxy/auth/auth_checks.py): it catches
    every DB failure in a broad ``except`` and re-raises a bare ``ValueError``, so the original error
    survives only as ``__context__``. Building it by raising inside an ``except`` sets ``__context__``
    exactly as production does."""
    try:
        raise original
    except BaseException:
        try:
            raise ValueError("User doesn't exist in db. Got error - x")
        except ValueError as wrapped:
            return wrapped


def test_is_database_service_unavailable_error_in_chain_sees_through_wrapping():
    """The chain-aware classifier must see a real outage that a caller wrapped in a different type.
    get_user_object turns a connection error into a bare ValueError whose type check reads as non-infra,
    so the single-exception check returns False and only the chain walk recovers the outage. A missing
    user (whose wrapped cause is a plain Exception) must stay non-infra on both."""
    outage = _wrapped_like_get_user_object(ConnectionError("can't reach database server"))
    missing_user = _wrapped_like_get_user_object(Exception())

    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(outage) is False
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(outage) is True
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(missing_user) is False
    # parity: a raw outage with no wrapper is still an outage, and a plain ValueError is not
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(ConnectionError("boom")) is True
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(ValueError("nope")) is False


def test_find_database_service_unavailable_error_in_chain_returns_the_wrapped_outage_itself():
    """Wording a 503 by the kind of outage needs the wrapped database error, not the ValueError
    get_user_object wrapped it in, so the finder must hand back the inner exception."""
    outage = _wrapped_like_get_user_object(ConnectionError("can't reach database server"))
    found = PrismaDBExceptionHandler.find_database_service_unavailable_error_in_chain(outage)
    assert isinstance(found, ConnectionError)
    assert found is outage.__context__
    missing_user = _wrapped_like_get_user_object(Exception())
    assert PrismaDBExceptionHandler.find_database_service_unavailable_error_in_chain(missing_user) is None


def _raised_while_handling(inner, outer):
    try:
        raise inner
    except BaseException:
        try:
            raise outer
        except BaseException as surfaced:
            return surfaced


def test_permanent_fault_outranks_the_transient_error_that_surfaced_it():
    """A reconnect that dies on a missing engine binary raises the transport error last, with the
    BinaryNotFoundError left as __context__. The binary is what keeps the database down, so both the
    finder and the 503 wording must pick it over the outer transient error, whichever way they nest."""
    permanent = BinaryNotFoundError("query engine binary not found")
    transient_over_permanent = _raised_while_handling(permanent, httpx.ConnectError("connection refused"))
    permanent_over_transient = _raised_while_handling(httpx.ConnectError("connection refused"), permanent)

    for chain in (transient_over_permanent, permanent_over_transient):
        assert PrismaDBExceptionHandler.find_database_service_unavailable_error_in_chain(chain) is permanent
        message = PrismaDBExceptionHandler.database_unavailable_message(chain)
        assert "BinaryNotFoundError" in message
        assert "will not clear by retrying" in message
        assert "temporarily unreachable" not in message


def test_is_database_service_unavailable_error_in_chain_terminates_on_a_cause_cycle():
    """The walk must terminate on a pathological __cause__ cycle rather than hang. Neither link is an
    outage, so the bounded walk returns False instead of looping forever."""
    first = ValueError("first")
    second = ValueError("second")
    first.__cause__ = second
    second.__cause__ = first
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(first) is False


def test_is_database_service_unavailable_error_asyncpg(monkeypatch):
    """asyncpg connection/interface errors map to service-unavailable. asyncpg
    is not a hard dependency, so inject a stand-in module to exercise the
    branch deterministically regardless of the install environment."""
    import types

    fake_asyncpg = types.ModuleType("asyncpg")
    fake_exceptions = types.ModuleType("asyncpg.exceptions")

    class PostgresConnectionError(Exception):
        pass

    class InterfaceError(Exception):
        pass

    class UniqueViolationError(Exception):  # data-layer, must stay False
        pass

    fake_exceptions.PostgresConnectionError = PostgresConnectionError
    fake_exceptions.InterfaceError = InterfaceError
    fake_exceptions.UniqueViolationError = UniqueViolationError
    fake_asyncpg.exceptions = fake_exceptions

    monkeypatch.setitem(sys.modules, "asyncpg", fake_asyncpg)
    monkeypatch.setitem(sys.modules, "asyncpg.exceptions", fake_exceptions)

    assert (
        PrismaDBExceptionHandler.is_database_service_unavailable_error(PostgresConnectionError("connection reset"))
        is True
    )
    assert (
        PrismaDBExceptionHandler.is_database_service_unavailable_error(InterfaceError("connection was closed")) is True
    )
    assert (
        PrismaDBExceptionHandler.is_database_service_unavailable_error(UniqueViolationError("duplicate key")) is False
    )


# Test should_allow_request_on_db_unavailable method
@patch(
    "litellm.proxy.proxy_server.general_settings",
    {"allow_requests_on_db_unavailable": True},
)
def test_should_allow_request_on_db_unavailable_true():
    assert PrismaDBExceptionHandler.should_allow_request_on_db_unavailable() == True


@patch(
    "litellm.proxy.proxy_server.general_settings",
    {"allow_requests_on_db_unavailable": False},
)
def test_should_allow_request_on_db_unavailable_false():
    assert PrismaDBExceptionHandler.should_allow_request_on_db_unavailable() == False


@patch(
    "litellm.proxy.proxy_server.general_settings",
    {"allow_requests_on_db_unavailable": True},
)
def test_handle_db_exception_with_connection_error():
    """
    Test that DB connection errors are handled gracefully when allow_requests_on_db_unavailable is True
    """
    db_error = httpx.ConnectError("All connection attempts failed")
    result = PrismaDBExceptionHandler.handle_db_exception(db_error)
    assert result is None


@patch(
    "litellm.proxy.proxy_server.general_settings",
    {"allow_requests_on_db_unavailable": False},
)
def test_handle_db_exception_raises_error():
    """
    Test that DB connection errors are raised when allow_requests_on_db_unavailable is False
    """
    db_error = httpx.ConnectError("All connection attempts failed")
    with pytest.raises(httpx.ConnectError):
        PrismaDBExceptionHandler.handle_db_exception(db_error)


def test_handle_db_exception_with_non_db_error():
    """
    Test that non-DB errors are always raised regardless of allow_requests_on_db_unavailable setting
    """
    regular_error = litellm.BudgetExceededError(
        current_cost=10,
        max_budget=10,
    )
    with pytest.raises(litellm.BudgetExceededError):
        PrismaDBExceptionHandler.handle_db_exception(regular_error)


def _permanent_prisma_faults():
    """Every prisma error class that is not a transient outage and not a
    data-layer error, built by enumeration so the list cannot drift out of sync
    with the installed prisma version."""
    import inspect

    from prisma import engine as prisma_engine

    payload = {"user_facing_error": {"meta": {"target": ["x"]}}, "error_message": "boom"}

    class _Response:
        status = 422

    def build(cls):
        attempts = (
            ((), {}),
            ((payload,), {}),
            (("x",), {}),
            (("x", "y"), {}),
            ((_Response(),), {}),
            ((_Response(), "body"), {}),
            ((), {"expected": "1", "got": "2"}),
        )
        for args, kwargs in attempts:
            try:
                return cls(*args, **kwargs)
            except Exception:
                continue
        return None

    discovered = {}
    for module in (prisma_errors, prisma_engine.errors):
        for name, obj in vars(module).items():
            if inspect.isclass(obj) and issubclass(obj, BaseException) and obj.__module__.startswith("prisma"):
                discovered[name] = obj

    faults = []
    for name, cls in sorted(discovered.items()):
        if issubclass(cls, prisma_engine.errors.EngineConnectionError):
            continue
        instance = build(cls)
        if instance is None or not PrismaDBExceptionHandler.is_database_infrastructure_error(instance):
            continue
        faults.append(pytest.param(instance, id=name))
    return faults


PERMANENT_PRISMA_FAULTS = _permanent_prisma_faults()


def test_permanent_fault_enumeration_is_not_empty():
    """Guards the parametrized tests below: if the enumeration silently found
    nothing, those tests would pass without asserting anything."""
    assert len(PERMANENT_PRISMA_FAULTS) >= 15


@pytest.mark.parametrize("prisma_error", PERMANENT_PRISMA_FAULTS)
def test_permanent_prisma_faults_are_not_transient(prisma_error):
    """A fault that cannot resolve on its own must not qualify a request to be
    served without a verified database.

    ``allow_requests_on_db_unavailable`` trades verification for availability on
    the assumption the database returns. A missing or version-skewed query
    engine, a malformed generated query, or a misused transaction never returns,
    so absorbing one turns a bounded degraded window into a permanent one."""
    assert PrismaDBExceptionHandler.is_database_connection_error(prisma_error) is False


@pytest.mark.parametrize("prisma_error", PERMANENT_PRISMA_FAULTS)
def test_permanent_prisma_faults_are_still_reported_as_service_problems(prisma_error):
    """Narrowing what may be served without a database must not change what the
    caller is told.

    A permanently faulted engine is still the service's fault, so it has to keep
    reaching the reporting predicate that renders it as unavailable rather than
    as a rejected credential."""
    assert PrismaDBExceptionHandler.is_database_infrastructure_error(prisma_error) is True
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(prisma_error) is True


RECONNECTABLE_CLIENT_STATE_FAULTS = (prisma_errors.ClientNotConnectedError, prisma_errors.HTTPClientClosedError)


@pytest.mark.parametrize("prisma_error", PERMANENT_PRISMA_FAULTS)
def test_permanent_prisma_faults_are_worded_as_not_retryable(prisma_error):
    """A 503 for a fault that never heals must not tell the operator to wait.

    The status stays 503 (the service is at fault), but the message has to say
    the outage is not transient and name the engine fault, or an operator
    watching a version-skewed engine keeps retrying a request that can never
    succeed. The two client-state faults a reconnect can repair keep the retry
    wording."""
    reconnectable = isinstance(prisma_error, RECONNECTABLE_CLIENT_STATE_FAULTS)
    message = PrismaDBExceptionHandler.database_unavailable_message(prisma_error)

    assert PrismaDBExceptionHandler.is_permanent_database_fault(prisma_error) is (not reconnectable)
    assert message.startswith("Service Unavailable")
    assert ("temporarily unreachable" in message) is reconnectable
    assert ("Please retry shortly" in message) is reconnectable
    assert ("will not clear by retrying" in message) is (not reconnectable)
    assert (type(prisma_error).__name__ in message) is (not reconnectable)


@pytest.mark.parametrize(
    "transient_error",
    [
        pytest.param(httpx.ConnectError("All connection attempts failed"), id="ConnectError"),
        pytest.param(ConnectionError("connection refused"), id="ConnectionError"),
        pytest.param(EngineConnectionError(), id="EngineConnectionError"),
        pytest.param(prisma_errors.PrismaError("can't reach database server"), id="P1001_text"),
        pytest.param(
            ProxyException(message="no db", type=ProxyErrorTypes.no_db_connection, param=None, code=503),
            id="ProxyException",
        ),
    ],
)
def test_transient_outages_keep_the_retry_wording(transient_error):
    """A genuine outage is expected to come back, so the retry guidance is the
    right message and must not be replaced by the permanent-fault text."""
    assert PrismaDBExceptionHandler.is_permanent_database_fault(transient_error) is False
    assert PrismaDBExceptionHandler.database_unavailable_message(transient_error) == (
        "Service Unavailable, the authentication database is temporarily unreachable. Please retry shortly."
    )


@pytest.mark.parametrize(
    "transient_error",
    [
        pytest.param(httpx.ConnectError("All connection attempts failed"), id="ConnectError"),
        pytest.param(httpx.ReadError("read failed"), id="ReadError"),
        pytest.param(httpx.ReadTimeout("timed out"), id="ReadTimeout"),
        pytest.param(prisma_errors.HTTPClientClosedError(), id="HTTPClientClosedError_is_not_transient"),
    ],
)
def test_genuine_outage_still_qualifies_for_the_fallback(transient_error):
    """The httpx transport errors are how a real outage actually reaches the
    caller: the query engine is a local HTTP server, so an unreachable database
    surfaces as a transport failure against it rather than as a prisma type.
    Narrowing the classifier must leave that path intact."""
    expected = not isinstance(transient_error, prisma_errors.HTTPClientClosedError)
    assert PrismaDBExceptionHandler.is_database_connection_error(transient_error) is expected


def test_engine_connection_error_is_the_transient_prisma_type():
    """``EngineConnectionError`` is the one prisma class that means the engine
    could not reach the database and may succeed later."""
    from prisma.engine.errors import EngineConnectionError

    assert PrismaDBExceptionHandler.is_database_connection_error(EngineConnectionError()) is True


@patch(
    "litellm.proxy.proxy_server.general_settings",
    {"allow_requests_on_db_unavailable": True},
)
def test_handle_db_exception_surfaces_a_permanent_fault_even_when_degraded_mode_is_enabled():
    """The startup gate must not boot a proxy whose engine is permanently
    faulted. Absorbing it produces a process that reports healthy and persists
    nothing, indefinitely, with no error for an operator to find."""
    from prisma.engine.errors import BinaryNotFoundError

    with pytest.raises(BinaryNotFoundError):
        PrismaDBExceptionHandler.handle_db_exception(BinaryNotFoundError("query engine binary not found"))


@pytest.mark.parametrize(
    "error",
    [
        RawQueryError(data={"user_facing_error": {"error_code": "P2034", "meta": {"table": "t"}}}),
        PrismaError("Transaction failed due to a write conflict or a deadlock. Please retry your transaction"),
        RawQueryError(data={"user_facing_error": {"message": "deadlock detected", "meta": {"table": "t"}}}),
        RawQueryError(
            data={"user_facing_error": {"message": "ERROR: 40P01: deadlock detected", "meta": {"table": "t"}}}
        ),
    ],
)
def test_is_deadlock_error_matches_postgres_deadlock(error):
    """A Postgres deadlock surfaced through prisma (P2034 or 40P01 / "deadlock detected" text) is recognized."""
    assert PrismaDBExceptionHandler.is_deadlock_error(error) is True


@pytest.mark.parametrize(
    "error",
    [
        UniqueViolationError(data={"user_facing_error": {"error_code": "P2002", "meta": {"table": "t"}}}),
        RecordNotFoundError(data={"user_facing_error": {"meta": {"table": "t"}}}),
        PrismaError("validation failed on query"),
        PrismaError("can't reach database server"),
        httpx.ConnectError("connection refused"),
        RuntimeError("deadlock detected"),
        ValueError("40P01"),
    ],
)
def test_is_deadlock_error_excludes_non_deadlocks(error):
    """Non-deadlock prisma errors, connectivity failures, and non-prisma exceptions are not treated as deadlocks."""
    assert PrismaDBExceptionHandler.is_deadlock_error(error) is False


@pytest.mark.parametrize(
    ("error", "sqlstate"),
    [
        (
            RawQueryError(
                data={"user_facing_error": {"error_code": "P2010", "meta": {"code": "22021", "message": "m"}}}
            ),
            "22021",
        ),
        (RawQueryError(data={"user_facing_error": {"error_code": "P2010", "meta": {"message": "m"}}}), None),
        (
            RawQueryError(data={"user_facing_error": {"error_code": "P2010", "meta": {"code": 42, "message": "m"}}}),
            None,
        ),
        (prisma_errors.DataError(data={"user_facing_error": {"meta": None}}), None),
        (
            prisma_errors.DataError(
                data={
                    "user_facing_error": {
                        "is_panic": False,
                        "message": "Error occurred during query execution:\nConnectorError(ConnectorError { "
                        'user_facing_error: None, kind: QueryError(PostgresError { code: "23514", '
                        'message: "new row violates check constraint", severity: "ERROR" }) })',
                        "batch_request_idx": 0,
                    }
                }
            ),
            "23514",
        ),
        (PrismaError("db error"), None),
        (httpx.ReadTimeout("no reply"), None),
    ],
)
def test_postgres_sqlstate_reads_the_code_prisma_attached_to_the_failed_statement(
    error: Exception, sqlstate: str | None
):
    """Only a prisma data error carrying Postgres's own error code yields a SQLSTATE, whether in ``meta``
    or, for a batched statement, only in the message; a codeless or malformed payload, an engine-level
    error, and a transport error yield None."""
    assert PrismaDBExceptionHandler.postgres_sqlstate(error) == sqlstate


READ_ONLY_CONNECTOR_ERROR: Final = (
    "Error occurred during query execution:\nConnectorError(ConnectorError { user_facing_error: None, "
    'kind: QueryError(PostgresError { code: "25006", message: "cannot execute UPDATE in a read-only transaction", '
    'severity: "ERROR", detail: None, column: None, hint: None }), transient: false })'
)


@pytest.mark.parametrize(
    "error",
    [
        DataError(data={"user_facing_error": {"message": READ_ONLY_CONNECTOR_ERROR}}),
        RawQueryError(data={"user_facing_error": {"message": "cannot execute INSERT in a read-only transaction"}}),
        PrismaError(
            'PostgresError { code: "25006", message: "kann DELETE in einer Read-Only-Transaktion nicht ausführen" }'
        ),
    ],
)
def test_is_read_only_transaction_error_matches_sqlstate_25006(error):
    assert PrismaDBExceptionHandler.is_read_only_transaction_error(error) is True


@pytest.mark.parametrize(
    "error",
    [
        UniqueViolationError(data={"user_facing_error": {"error_code": "P2002", "meta": {"table": "t"}}}),
        PrismaError("can't reach database server"),
        RawQueryError(data={"user_facing_error": {"message": "deadlock detected", "meta": {"table": "t"}}}),
        httpx.ConnectError("connection refused"),
        RuntimeError("cannot execute UPDATE in a read-only transaction"),
        ValueError('"25006"'),
    ],
)
def test_is_read_only_transaction_error_excludes_other_failures(error):
    assert PrismaDBExceptionHandler.is_read_only_transaction_error(error) is False


MOCKED_PRISMA_PREDICATES: Final = (
    PrismaDBExceptionHandler.is_database_infrastructure_error,
    PrismaDBExceptionHandler.is_database_transport_error,
    PrismaDBExceptionHandler.is_deadlock_error,
    PrismaDBExceptionHandler.is_read_only_transaction_error,
    PrismaDBExceptionHandler.is_prisma_engine_internal_error,
    PrismaDBExceptionHandler.is_database_service_unavailable_error,
)


@pytest.mark.parametrize("predicate", MOCKED_PRISMA_PREDICATES, ids=lambda p: p.__name__)
def test_predicates_answer_false_for_a_plain_exception_when_prisma_is_mocked(predicate):
    """Suites that swap ``sys.modules["prisma"]`` for a ``MagicMock`` hand the
    predicates mocks in place of prisma's error classes. ``isinstance`` against
    a mock raises ``TypeError``; the predicate must instead answer for the
    non-prisma checks it still has."""
    with patch.dict(sys.modules, {"prisma": MagicMock()}):
        assert predicate(Exception("db connection dropped")) is False


def test_infrastructure_error_still_recognizes_transport_errors_when_prisma_is_mocked():
    """Skipping the prisma classes must not skip the checks that do not need them."""
    with patch.dict(sys.modules, {"prisma": MagicMock()}):
        no_db: Final = ProxyException(message="no db", type=ProxyErrorTypes.no_db_connection, param=None, code=503)
        assert PrismaDBExceptionHandler.is_database_infrastructure_error(httpx.ConnectError("refused")) is True
        assert PrismaDBExceptionHandler.is_database_infrastructure_error(no_db) is True


def test_connection_error_answers_when_prisma_is_mocked_after_import():
    """``prisma.engine`` is already loaded in a real process, so a mock parent
    still resolves ``prisma.engine.errors``; its classes are then mocks too."""
    import prisma.engine.errors  # noqa: F401

    with patch.dict(sys.modules, {"prisma": MagicMock()}):
        assert PrismaDBExceptionHandler.is_database_connection_error(Exception("x")) is False
        assert PrismaDBExceptionHandler.is_database_connection_error(httpx.ConnectError("refused")) is True


def test_db_lookup_deadline_is_a_connection_and_unavailability_error_but_never_a_transport_error():
    """A lookup that hit its deadline fails the request as a 503 and counts as a
    DB outage for ``allow_requests_on_db_unavailable``, but it must not be read
    as a broken transport: that would send every parked request into
    ``attempt_db_reconnect`` and turn a slow database into a reconnect storm."""
    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded

    deadline: Final = DBLookupDeadlineExceeded("key", 10.0)

    assert PrismaDBExceptionHandler.is_database_connection_error(deadline) is True
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(deadline) is True
    assert PrismaDBExceptionHandler.is_database_transport_error(deadline) is False
    assert "temporarily unreachable" in PrismaDBExceptionHandler.database_unavailable_message(deadline)


_TOO_MANY_CLIENTS: Final = "Error in connector: Error querying the database: FATAL: sorry, too many clients already"


@pytest.mark.parametrize(
    "error",
    [
        DataError(data={"user_facing_error": {"message": _TOO_MANY_CLIENTS}}),
        DataError(
            data={
                "user_facing_error": {
                    "message": "Error querying the database: FATAL: zu viele Verbindungen",
                    "meta": {"code": "53300", "message": "zu viele Verbindungen"},
                }
            }
        ),
        DataError(
            data={
                "user_facing_error": {
                    "message": "Error in connector: Error querying the database: FATAL: remaining connection slots are reserved for roles with the SUPERUSER attribute"
                }
            }
        ),
        DataError(
            data={
                "user_facing_error": {
                    "message": 'Error occurred during query execution: ConnectorError(ConnectorError { user_facing_error: None, kind: QueryError(PostgresError { code: "53300", message: "too many connections for role \\"litellm\\"", severity: "FATAL" }) })'
                }
            }
        ),
        DataError(
            data={
                "user_facing_error": {
                    "message": 'Error in connector: Error querying the database: FATAL: too many connections for role "litellm"'
                }
            }
        ),
        DataError(
            data={
                "user_facing_error": {
                    "message": 'Error in connector: Error querying the database: FATAL: too many connections for database "litellm"'
                }
            }
        ),
    ],
)
def test_postgres_connection_capacity_refusal_is_service_unavailable_not_a_data_error(error: DataError) -> None:
    """Postgres refusing a new connection (SQLSTATE 53300) reaches the proxy as a
    bare ``DataError`` with no SQLSTATE in ``meta``. The server is up but full, so
    the failure is service-unavailable (the spend-log flush re-raises and requeues
    instead of bisecting the batch row by row against a full server) while not a
    transport error, which would make auth and the health check tear the engine
    down and open yet more connections against it."""
    assert PrismaDBExceptionHandler.is_database_capacity_error(error) is True
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(error) is True
    assert PrismaDBExceptionHandler.is_database_transport_error(error) is False
    assert PrismaDBExceptionHandler.is_prisma_data_error(error) is True


@pytest.mark.parametrize(
    "error",
    [
        DataError(data={"user_facing_error": {"message": "invalid byte sequence for encoding UTF8: 0x00"}}),
        UniqueViolationError(data={"user_facing_error": {"error_code": "P2002", "meta": {"table": "t"}}}),
        PrismaError("can't reach database server"),
        httpx.ConnectError("connection refused"),
        RuntimeError(_TOO_MANY_CLIENTS),
    ],
)
def test_is_database_capacity_error_excludes_other_failures(error: Exception) -> None:
    assert PrismaDBExceptionHandler.is_database_capacity_error(error) is False


def _capacity_error(message: str) -> DataError:
    """The shape prisma-client-py raises when Postgres refuses the session: the
    connector message with no SQLSTATE in ``meta`` and no P-code, so it falls
    through ``handle_response_errors`` to the base ``DataError``."""
    return DataError(
        data={
            "error": f"Error occurred during query execution:\nConnectorError(ConnectorError {{ user_facing_error: None, kind: QueryError({message}) }})",
            "user_facing_error": {
                "is_panic": False,
                "message": f"Error in connector: Error querying the database: FATAL: {message}",
                "backtrace": None,
            },
        }
    )


def _pool_timeout_error() -> DataError:
    return DataError(
        data={
            "error": "Error in connector: Error creating a database connection. (Timed out fetching a connection from the pool (connection limit: 10, in use: 10, pool timeout 60))",
            "user_facing_error": {
                "is_panic": False,
                "message": "Timed out fetching a new connection from the connection pool. More info: http://pris.ly/d/connection-pool (Current connection pool timeout: 60, connection limit: 10)",
                "meta": {"connection_limit": 10, "timeout": 60},
                "error_code": "P2024",
            },
        }
    )


@pytest.mark.parametrize(
    "error",
    [
        _capacity_error("sorry, too many clients already"),
        _pool_timeout_error(),
        EngineRequestError(
            MagicMock(status=500),
            '{"is_panic":false,"message":"Error in connector: Error querying the database: FATAL: sorry, too many clients already","backtrace":null}',
        ),
        RawQueryError(
            data={
                "user_facing_error": {
                    "message": "Raw query failed. Code: `53300`. Message: `db error: FATAL: sorry, too many clients already`",
                    "meta": {"code": "53300", "message": "FATAL: sorry, too many clients already"},
                    "error_code": "P2010",
                }
            }
        ),
    ],
    ids=["53300_connector_dataerror", "P2024_pool_timeout", "engine_500", "raw_query_53300"],
)
def test_is_database_capacity_error_recognises_postgres_and_pool_exhaustion(error: Exception) -> None:
    """SQLSTATE 53300 and prisma P2024 mean the statement was never sent because
    the deployment is over its connection budget. Both are infrastructure
    failures (503, never 401), neither is a reason to recreate the engine (that
    opens another pool against a server that is already full), and both must
    reach the spend-log writer as "requeue", not "bisect"."""
    assert PrismaDBExceptionHandler.is_database_capacity_error(error) is True
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(error) is True
    assert PrismaDBExceptionHandler.is_database_connection_error(error) is True
    assert PrismaDBExceptionHandler.is_database_transport_error(error) is False
    assert PrismaDBExceptionHandler.is_permanent_database_fault(error) is False


@pytest.mark.parametrize(
    "error",
    [
        PrismaError("timed out while connecting"),
        PrismaError("can't reach database server"),
        DataError(data={"user_facing_error": {"message": "Can't reach database server at `127.0.0.1`:`5499`"}}),
        httpx.ConnectError("conn refused"),
    ],
)
def test_capacity_check_leaves_reachability_failures_on_the_reconnect_path(error: Exception) -> None:
    assert PrismaDBExceptionHandler.is_database_capacity_error(error) is False
    assert PrismaDBExceptionHandler.is_database_transport_error(error) is True


def test_capacity_error_is_seen_through_a_wrapping_exception() -> None:
    wrapped: Final = RuntimeError("spend flush failed")
    wrapped.__cause__ = _capacity_error("sorry, too many clients already")
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(wrapped) is True


def _lock_timeout_error(
    message: str = "canceling statement due to lock timeout", code: str | None = "55P03"
) -> DataError:
    """The shape prisma raises for a statement Postgres cancelled under ``lock_timeout``."""
    user_facing: Final[dict[str, object]] = {"is_panic": False, "message": f"Error querying the database: {message}"}
    if code is not None:
        user_facing["meta"] = {"code": code, "message": message}
    return DataError(data={"user_facing_error": user_facing})


@pytest.mark.parametrize(
    "error",
    [
        _lock_timeout_error(),
        _lock_timeout_error(message="Abbruch der Anweisung wegen Zeitüberschreitung beim Warten auf eine Sperre"),
        _lock_timeout_error(code=None),
        DataError(
            data={
                "user_facing_error": {
                    "message": 'Error occurred during query execution: ConnectorError(ConnectorError { user_facing_error: None, kind: QueryError(PostgresError { code: "55P03", message: "canceling statement due to lock timeout", severity: "ERROR" }) })'
                }
            }
        ),
    ],
    ids=["meta_55P03", "meta_55P03_localised_message", "message_only", "batched_statement"],
)
def test_is_lock_timeout_error_recognises_a_statement_cancelled_under_lock_timeout(error: DataError) -> None:
    """SQLSTATE 55P03 means the statement never took its lock, so it never applied
    and its rows are safe to re-send. It is a wait budget, not a full server, so
    it stays out of the connection-capacity classification."""
    assert PrismaDBExceptionHandler.is_lock_timeout_error(error) is True
    assert PrismaDBExceptionHandler.is_database_capacity_error(error) is False


@pytest.mark.parametrize(
    "error",
    [
        _lock_timeout_error(message="canceling statement due to statement timeout", code="57014"),
        _lock_timeout_error(message="deadlock detected", code="40P01"),
        _capacity_error("sorry, too many clients already"),
        _pool_timeout_error(),
        httpx.ConnectError("connection refused"),
        RuntimeError("canceling statement due to lock timeout"),
    ],
    ids=[
        "statement_timeout_57014",
        "deadlock_40P01",
        "capacity_53300",
        "pool_timeout_P2024",
        "transport",
        "not_prisma",
    ],
)
def test_is_lock_timeout_error_excludes_other_failures(error: Exception) -> None:
    assert PrismaDBExceptionHandler.is_lock_timeout_error(error) is False


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_lock_timeout_error(message="canceling statement due to statement timeout", code="57014"), True),
        (_lock_timeout_error(message="canceling statement due to statement timeout", code=None), True),
        (_lock_timeout_error(), False),
        (_capacity_error("sorry, too many clients already"), False),
        (RuntimeError("canceling statement due to statement timeout"), False),
    ],
    ids=["meta_57014", "message_only", "lock_timeout_55P03", "capacity_53300", "not_prisma"],
)
def test_is_statement_timeout_error(error: Exception, expected: bool) -> None:
    assert PrismaDBExceptionHandler.is_statement_timeout_error(error) is expected


@pytest.mark.parametrize(
    ("meta_error", "message"),
    [
        (
            "Unable to start a transaction in the given time.",
            "Service Unavailable, the authentication database is temporarily unreachable. Please retry shortly.",
        ),
        (
            "Transaction already closed: A commit cannot be executed on an expired transaction.",
            "Service Unavailable, the authentication database query engine reported EngineRequestError, "
            "which is not a transient outage and will not clear by retrying. The proxy deployment needs attention.",
        ),
    ],
    ids=["transaction-could-not-start", "transaction-misused"],
)
def test_a_transaction_that_could_not_start_keeps_the_retry_wording(meta_error: str, message: str) -> None:
    from prisma.http import Response

    body: Final = (
        f'{{"is_panic":false,"message":"Transaction API error: {meta_error}",'
        f'"meta":{{"error":"{meta_error}"}},"error_code":"P2028"}}'
    )
    error: Final = EngineRequestError(Response(httpx.Response(504)), body)

    assert PrismaDBExceptionHandler.database_unavailable_message(error) == message
    assert PrismaDBExceptionHandler.is_permanent_database_fault(error) is True
    assert PrismaDBExceptionHandler.is_database_connection_error(error) is False


@pytest.mark.parametrize(
    ("body", "retryable"),
    [
        ('{"error_code":"P1017","message":"Server has closed the connection."}', True),
        ('{"error_code":"P1000","message":"Authentication failed."}', False),
        ('{"error_code":"P2021","message":"Table does not exist."}', False),
        ('{"error_code":"P9999","message":"Unknown engine failure."}', False),
        ("invalid engine response", False),
    ],
)
def test_engine_connection_closure_is_recoverable_without_allowing_unverified_auth(
    body: str,
    retryable: bool,
) -> None:
    from prisma.http import Response

    error: Final = EngineRequestError(Response(httpx.Response(500)), body)
    assert PrismaDBExceptionHandler.is_database_transport_error(error) is retryable
    assert PrismaDBExceptionHandler.is_permanent_database_fault(error) is not retryable
    assert PrismaDBExceptionHandler.is_database_connection_error(error) is False


def test_connection_closure_code_survives_prisma_data_error_wrapping() -> None:
    error: Final = DataError(
        data={"user_facing_error": {"error_code": "P1017", "message": "Server has closed the connection."}}
    )
    assert PrismaDBExceptionHandler.is_database_transport_error(error) is True
    assert PrismaDBExceptionHandler.is_permanent_database_fault(error) is False


def _connector_error(message: str) -> DataError:
    return DataError(
        data={"user_facing_error": {"message": f"Error in connector: Error querying the database: FATAL: {message}"}}
    )


def _batched_postgres_error(sqlstate: str, message: str) -> DataError:
    return DataError(
        data={
            "user_facing_error": {
                "message": "Error occurred during query execution: ConnectorError(ConnectorError { user_facing_error: "
                f'None, kind: QueryError(PostgresError {{ code: "{sqlstate}", message: "{message}", severity: "FATAL" }}) }})'
            }
        }
    )


def _localized_error(sqlstate: str) -> DataError:
    return DataError(data={"user_facing_error": {"message": "FATAL: Datenbank", "meta": {"code": sqlstate}}})


_NOT_ACCEPTING_CONNECTIONS: Final = (
    _connector_error("the database system is starting up"),
    _connector_error("the database system is shutting down"),
    _connector_error("the database system is not yet accepting connections"),
    _connector_error("the database system is not accepting connections"),
    _connector_error("the database system is in recovery mode"),
    _connector_error('database "litellm" is not currently accepting connections'),
    _localized_error("57P03"),
    _batched_postgres_error("57P03", "the database system is starting up"),
    EngineRequestError(
        MagicMock(status=500),
        '{"is_panic":false,"message":"Error in connector: Error querying the database: FATAL: the database system is '
        'starting up","backtrace":null}',
    ),
    RawQueryError(
        data={
            "user_facing_error": {
                "message": "Raw query failed. Code: `57P03`. Message: `db error: FATAL: the database system is starting up`",
                "meta": {"code": "57P03", "message": "FATAL: the database system is starting up"},
                "error_code": "P2010",
            }
        }
    ),
)
_SERVER_TERMINATED: Final = (
    _connector_error("terminating connection due to administrator command"),
    _connector_error("terminating connection due to immediate shutdown command"),
    _connector_error("terminating connection because of unexpected SIGQUIT signal"),
    _connector_error("terminating connection because of crash of another server process"),
    _connector_error("terminating connection due to idle-session timeout"),
    _localized_error("57P01"),
    _localized_error("57P02"),
    _localized_error("57P05"),
    _batched_postgres_error("57P01", "terminating connection due to administrator command"),
)


@pytest.mark.parametrize(
    ("error", "connection_error"),
    [
        *((error, True) for error in _NOT_ACCEPTING_CONNECTIONS),
        *((error, False) for error in _SERVER_TERMINATED),
    ],
)
def test_postgres_lifecycle_errors_mean_the_database_is_unavailable(error: Exception, connection_error: bool) -> None:
    """A server that is restarting, shutting down or cutting sessions is a transient outage:
    auth answers 503 rather than 401, and the spend-log writer must not take the rows for poison.
    Only a server refusing connections opens the ``allow_requests_on_db_unavailable`` fallback,
    one terminated session does not prove the database is down."""
    assert {
        "lifecycle": PrismaDBExceptionHandler.is_database_lifecycle_error(error),
        "service_unavailable": PrismaDBExceptionHandler.is_database_service_unavailable_error(error),
        "connection_error": PrismaDBExceptionHandler.is_database_connection_error(error),
        "permanent": PrismaDBExceptionHandler.is_permanent_database_fault(error),
    } == {
        "lifecycle": True,
        "service_unavailable": True,
        "connection_error": connection_error,
        "permanent": False,
    }


@pytest.mark.parametrize(
    ("error", "never_sent"),
    [
        *((error, True) for error in _NOT_ACCEPTING_CONNECTIONS),
        *((error, False) for error in _SERVER_TERMINATED),
        (DataError(data={"user_facing_error": {"message": "Can't reach database server at `db`:`5432`"}}), True),
        (DataError(data={"user_facing_error": {"error_code": "P1001", "message": "unreachable"}}), True),
        (_capacity_error("sorry, too many clients already"), True),
        (_localized_error("53300"), True),
        (
            DataError(
                data={
                    "user_facing_error": {
                        "error_code": "P2024",
                        "message": "Timed out fetching a new connection from the connection pool",
                    }
                }
            ),
            True,
        ),
        (ClientNotConnectedError(), True),
        (NotConnectedError("Not connected to the query engine"), True),
        (httpx.ConnectError("connection refused"), True),
        (httpx.ReadTimeout("read timed out"), False),
        (httpx.ReadError("connection reset"), False),
        (_localized_error("57014"), False),
    ],
)
def test_db_write_never_sent_only_for_failures_before_any_statement_ran(error: Exception, never_sent: bool) -> None:
    """A refused, unreachable or full server provably applied nothing, while a terminated session
    or a timeout may have committed before the failure, so only the former lets a non-idempotent
    write be replayed."""
    assert db_write_never_sent(error) is never_sent


def _coded_refusal(code: str, message: str) -> DataError:
    return DataError(data={"user_facing_error": {"error_code": code, "message": message, "meta": {}}})


_REFUSED_SESSIONS: Final = (
    _coded_refusal("P1000", "Authentication failed against database server at `db`"),
    _coded_refusal("P1003", "Database `litellm` does not exist on the database server at `db:5432`."),
    _coded_refusal("P1010", "User `litellm` was denied access on the database `litellm.public`"),
    _connector_error("no more connections allowed (max_client_conn)"),
    _connector_error("server login has been failing, try again later (server_login_retry)"),
)


@pytest.mark.parametrize("error", _REFUSED_SESSIONS, ids=str)
def test_a_refused_session_is_an_outage_that_never_opens_the_unverified_fallback(error: Exception) -> None:
    assert {
        "service_unavailable": PrismaDBExceptionHandler.is_database_service_unavailable_error(error),
        "connection_error": PrismaDBExceptionHandler.is_database_connection_error(error),
    } == {"service_unavailable": True, "connection_error": False}


@pytest.mark.parametrize(
    ("kind", "service_unavailable"),
    [("unreachable", True), ("capacity", True), ("other", True), ("data_rejected", False)],
)
def test_a_native_read_is_an_outage_unless_postgres_rejected_the_data(kind: str, service_unavailable: bool) -> None:
    failure: Final = RustDatabaseFailure("database query failed")
    failure.kind = kind
    failure.unavailable = kind in ("unreachable", "capacity")
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(failure) is service_unavailable
    assert PrismaDBExceptionHandler.is_database_connection_error(failure) is failure.unavailable


def test_a_rejected_row_whose_text_quotes_a_refusal_is_still_a_rejected_row() -> None:
    error: Final = DataError(
        data={
            "user_facing_error": {
                "message": "Error in connector: Error querying the database: ERROR: invalid input syntax for type json: "
                "FATAL: no more connections allowed (max_client_conn)"
            }
        }
    )
    assert PrismaDBExceptionHandler.is_rejected_row_error(error) is True
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error(error) is False


@pytest.mark.parametrize(
    "error",
    [
        _localized_error("57P04"),
        _localized_error("57014"),
        _localized_error("23505"),
        DataError(data={"user_facing_error": {"message": "invalid byte sequence for encoding UTF8: 0x00"}}),
        RuntimeError("the database system is starting up"),
    ],
)
def test_other_failures_are_not_postgres_lifecycle_errors(error: Exception) -> None:
    assert PrismaDBExceptionHandler.is_database_lifecycle_error(error) is False
    assert db_write_never_sent(error) is False


@pytest.mark.parametrize(
    ("error", "refused"),
    [
        (DataError(data={"user_facing_error": {"message": READ_ONLY_CONNECTOR_ERROR}}), True),
        (_batched_postgres_error("23514", "new row violates check constraint"), True),
        (_localized_error("22021"), True),
        (_localized_error("23505"), True),
        (_localized_error("42501"), True),
        (_localized_error("53100"), True),
        (_localized_error("54000"), True),
        (_localized_error("55P03"), True),
        (_localized_error("40003"), False),
        (_localized_error("57014"), False),
        (_localized_error("57P01"), False),
        (_localized_error("08006"), False),
        (DataError(data={"user_facing_error": {"message": "invalid byte sequence for encoding UTF8: 0x00"}}), False),
        (httpx.ReadTimeout("read timed out"), False),
        (ClientNotConnectedError(), False),
    ],
)
def test_db_write_refused_only_when_postgres_rolled_the_statement_back(error: Exception, refused: bool) -> None:
    assert db_write_refused(error) is refused


def test_lifecycle_error_is_seen_through_a_wrapping_exception() -> None:
    wrapped: Final = RuntimeError("spend flush failed")
    wrapped.__cause__ = _connector_error("the database system is starting up")
    assert PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(wrapped) is True


_CLASSIFIERS_FALSE_WITHOUT_PRISMA: Final = (
    PrismaDBExceptionHandler.is_database_connection_error,
    PrismaDBExceptionHandler.is_database_infrastructure_error,
    PrismaDBExceptionHandler.is_database_transport_error,
    PrismaDBExceptionHandler.is_prisma_data_error,
    PrismaDBExceptionHandler.is_rejected_row_error,
    PrismaDBExceptionHandler.is_prisma_error,
    PrismaDBExceptionHandler.is_deadlock_error,
    PrismaDBExceptionHandler.is_database_capacity_error,
    PrismaDBExceptionHandler.is_database_not_accepting_connections_error,
    PrismaDBExceptionHandler.is_database_lifecycle_error,
    PrismaDBExceptionHandler.is_lock_timeout_error,
    PrismaDBExceptionHandler.is_transaction_expired_error,
    PrismaDBExceptionHandler.is_statement_timeout_error,
    PrismaDBExceptionHandler.is_read_only_transaction_error,
    PrismaDBExceptionHandler.is_prisma_engine_internal_error,
    PrismaDBExceptionHandler.is_database_service_unavailable_error,
    db_write_never_sent,
    db_write_refused,
)


@pytest.mark.parametrize("classifier", _CLASSIFIERS_FALSE_WITHOUT_PRISMA, ids=lambda classifier: classifier.__name__)
def test_non_database_error_is_never_a_database_error_when_prisma_is_not_installed(
    classifier, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "prisma", None)

    assert classifier(ValueError("not a database error")) is False


def test_error_has_no_sqlstate_when_prisma_is_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "prisma", None)

    assert PrismaDBExceptionHandler.postgres_sqlstate(ValueError("not a database error")) is None


@pytest.mark.parametrize(
    "classifier",
    [
        PrismaDBExceptionHandler.is_database_connection_error,
        PrismaDBExceptionHandler.is_database_infrastructure_error,
        PrismaDBExceptionHandler.is_database_transport_error,
        db_write_never_sent,
    ],
    ids=lambda classifier: classifier.__name__,
)
def test_connect_error_is_still_a_database_outage_when_prisma_is_not_installed(
    classifier, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "prisma", None)

    assert classifier(httpx.ConnectError("connection refused")) is True
