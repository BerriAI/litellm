import asyncio
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from http import HTTPStatus
from typing import Final, Protocol, TypeVar

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_db_logger
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.proxy._types import (
    DB_CONNECTION_ERROR_TYPES,
    DB_RETRY_SAFE_ERROR_TYPES,
    ProxyErrorTypes,
    ProxyException,
)
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.rust_bridge._rust import RustDatabaseFailure
from litellm.secret_managers.main import str_to_bool

# Bounds the __cause__/__context__ walk in find_database_service_unavailable_error_in_chain.
# Real exception chains are a few links deep; the cap also makes the walk cycle-safe.
_MAX_EXCEPTION_CHAIN_DEPTH: Final = 20

_DATABASE_CLIENT_MODULE_PREFIXES: Final = ("prisma.", "asyncpg.", "litellm.repositories.")
_TRANSPORT_ERROR_TYPES_SHARED_WITH_OTHER_HOSTS: Final = (OSError, asyncio.TimeoutError, *DB_CONNECTION_ERROR_TYPES)

_TRANSIENT_DB_UNAVAILABLE_MESSAGE: Final = (
    "Service Unavailable, the authentication database is temporarily unreachable. Please retry shortly."
)

_DATABASE_ERROR_META: Final = TypeAdapter(dict[str, object])
_BATCH_POSTGRES_ERROR_CODE: Final = re.compile(r'PostgresError \{ code: "([0-9A-Z]{5})"')
_CONNECTION_CAPACITY_PHRASES: Final = (
    "too many clients already",
    "too many connections for role",
    "too many connections for database",
    "remaining connection slots are reserved",
)
_NOT_ACCEPTING_CONNECTIONS_SQLSTATE: Final = "57P03"
_TRANSACTION_START_TIMEOUT: Final = "Unable to start a transaction in the given time."
_NOT_ACCEPTING_CONNECTIONS_PHRASES: Final = (
    "the database system is starting up",
    "the database system is shutting down",
    "the database system is not yet accepting connections",
    "the database system is not accepting connections",
    "the database system is in recovery mode",
    "is not currently accepting connections",
)
_SERVER_TERMINATED_SQLSTATES: Final = frozenset({"57P01", "57P02", "57P05"})
_SERVER_TERMINATED_PHRASES: Final = (
    "terminating connection due to administrator command",
    "terminating connection due to immediate shutdown command",
    "terminating connection because of unexpected sigquit signal",
    "terminating connection because of crash of another server process",
    "terminating connection due to idle-session timeout",
)
_UNREACHABLE_PRISMA_CODE: Final = "P1001"
_UNREACHABLE_PHRASES: Final = ("can't reach database server", "cannot reach database server")
_PRISMA_POOL_TIMEOUT_CODE: Final = "P2024"
_LOCK_TIMEOUT_SQLSTATE: Final = "55P03"
_LOCK_TIMEOUT_PHRASE: Final = "canceling statement due to lock timeout"
_STATEMENT_TIMEOUT_SQLSTATE: Final = "57014"
_REJECTED_ROW_SQLSTATE_CLASSES: Final = frozenset({"22", "23", "54"})
_REFUSED_WRITE_SQLSTATE_CLASSES: Final = frozenset({"22", "23", "25", "42", "53", "54", "55"})
_STATEMENT_TIMEOUT_PHRASE: Final = "canceling statement due to statement timeout"


def exception_chain(e: BaseException) -> Iterator[BaseException]:
    current = e  # rebind-ok: advances one link per iteration of the bounded walk
    for _ in range(_MAX_EXCEPTION_CHAIN_DEPTH):
        yield current
        following = current.__cause__ or current.__context__
        if following is None:
            return
        current = following


def _database_service_unavailable_errors(e: BaseException) -> tuple[Exception, ...]:
    return tuple(
        link
        for link in exception_chain(e)
        if isinstance(link, Exception) and PrismaDBExceptionHandler.is_database_service_unavailable_error(link)
    )


def _raised_by_database_client(e: BaseException) -> bool:
    tb = e.__traceback__  # rebind-ok: advances one frame per iteration of the traceback walk
    while tb is not None:
        if _frame_module_name(tb.tb_frame).startswith(_DATABASE_CLIENT_MODULE_PREFIXES):
            return True
        tb = tb.tb_next
    return False


def _is_database_outage(e: Exception) -> bool:
    if not PrismaDBExceptionHandler.is_database_service_unavailable_error(e):
        return False
    if isinstance(e, DBLookupDeadlineExceeded) or not isinstance(e, _TRANSPORT_ERROR_TYPES_SHARED_WITH_OTHER_HOSTS):
        return True
    return any(
        _raised_by_database_client(link)
        for link in exception_chain(e)
        if link is e or isinstance(link, asyncio.CancelledError)
    )


def _batch_postgres_sqlstate(e: Exception) -> str | None:
    """The SQLSTATE a batched statement failed with: prisma reports those without a
    ``meta`` payload and only prints the connector error into the message."""
    match: Final = _BATCH_POSTGRES_ERROR_CODE.search(str(e))
    return match.group(1) if match is not None else None


def _exception_types(*candidates: object) -> tuple[type[BaseException], ...]:
    """Keep only the real exception classes among ``candidates``.

    The predicates below resolve prisma's error classes at call time, so a test
    that swaps ``sys.modules["prisma"]`` for a ``MagicMock`` hands them mocks,
    and ``isinstance`` against a mock raises ``TypeError`` instead of answering
    False. Dropping the non-types lets the call fall through to the other checks.
    """
    return tuple(c for c in candidates if isinstance(c, type) and issubclass(c, BaseException))


class _CodedError(Protocol):
    @property
    def code(self) -> object: ...


def _error_code(error: _CodedError) -> object:
    return error.code


class _FrameGlobals(Protocol):
    @property
    def f_globals(self) -> Mapping[str, object]: ...


class _PrefixMatchable(Protocol):
    def startswith(self, prefix: str | tuple[str, ...], /) -> bool: ...


def _frame_module_name(frame: _FrameGlobals) -> _PrefixMatchable:
    return require_attributes(frame.f_globals.get("__name__", ""), _PrefixMatchable, "startswith")


def _prisma_error_code(e: Exception) -> str | None:
    import prisma.engine.errors

    if isinstance(e, _exception_types(prisma.errors.DataError)):
        code: Final[object] = getattr(e, "code", None)
        return code if isinstance(code, str) else None
    if not isinstance(e, _exception_types(prisma.engine.errors.EngineRequestError)):
        return None
    try:
        body: Final = _DATABASE_ERROR_META.validate_json(str(e).partition(": ")[2])
    except ValidationError:
        return None
    engine_code: Final = body.get("error_code")
    return engine_code if isinstance(engine_code, str) else None


def _is_transaction_start_timeout(e: Exception) -> bool:
    """The query engine could not get a connection to start a transaction in time, which a database
    that is down or out of connections causes and which clears once it is back."""
    return _prisma_error_code(e) == "P2028" and _TRANSACTION_START_TIMEOUT in str(e)


_COMMIT_REFUSED: Final = re.compile(
    r"Error querying the database: ERROR: (?:"
    r"canceling statement due to (?:lock timeout|statement timeout|user request)"
    r"|could not .*(?:No space left on device|: wrote only \d+ of \d+ bytes))"
)


class PrismaDBExceptionHandler:
    """
    Class to handle DB Exceptions or Connection Errors
    """

    @staticmethod
    def should_allow_request_on_db_unavailable() -> bool:
        """
        Returns True if the request should be allowed to proceed despite the DB connection error
        """
        from litellm.proxy.proxy_server import general_settings

        _allow_requests_on_db_unavailable: bool | str = general_settings.get("allow_requests_on_db_unavailable", False)
        if isinstance(_allow_requests_on_db_unavailable, bool):
            return _allow_requests_on_db_unavailable
        if str_to_bool(_allow_requests_on_db_unavailable) is True:
            return True
        return False

    @staticmethod
    def is_database_connection_error(e: Exception) -> bool:
        """True only for a database that is temporarily unreachable and is
        expected to come back on its own.

        This is the gate for ``allow_requests_on_db_unavailable``, which lets
        the proxy keep serving, and issue fallback identities, without a
        verified database. Only a transient outage justifies that. A fault that
        will never resolve by itself, such as a query engine that is missing or
        version-skewed, a malformed query the client library built, or a
        transaction used incorrectly, must surface rather than be absorbed into
        an indefinite degraded mode.

        Membership is an allowlist, so an unrecognized failure is treated as
        permanent. A genuine outage reaches the caller as one of
        ``DB_CONNECTION_ERROR_TYPES``: the engine is a local HTTP server, and an
        unreachable database surfaces as a transport error against it rather
        than as a prisma type.

        Reporting decisions want the opposite breadth; use
        ``is_database_infrastructure_error`` for those.
        """
        if isinstance(e, RustDatabaseFailure):
            return e.unavailable
        if isinstance(e, (*DB_CONNECTION_ERROR_TYPES, DBLookupDeadlineExceeded)):
            return True
        if isinstance(e, ProxyException) and e.type == ProxyErrorTypes.no_db_connection:
            return True
        try:
            import prisma.engine.errors
        except ImportError:
            return False

        if isinstance(e, _exception_types(prisma.engine.errors.EngineConnectionError)):
            return True
        if PrismaDBExceptionHandler.is_database_capacity_error(e):
            return True
        return PrismaDBExceptionHandler.is_database_not_accepting_connections_error(e)

    @staticmethod
    def is_database_infrastructure_error(e: Exception) -> bool:
        """True when the failure came from the database or its query engine
        rather than from the caller's request.

        This answers a reporting question, not a serving one: should the caller
        be told the service is at fault, or that their request was. It stays
        deliberately broad, because a permanently faulted engine is still a
        service problem, and reporting one as a credential failure sends an
        operator looking in the wrong place. Widening it can only change which
        error a caller sees; it never grants access.

        Known data-layer PrismaError subclasses (``UniqueViolationError``,
        ``RecordNotFoundError``, etc.) are excluded — the DB IS reachable and
        the request itself is what failed.
        """
        if isinstance(e, DB_CONNECTION_ERROR_TYPES):
            return True
        if isinstance(e, ProxyException) and e.type == ProxyErrorTypes.no_db_connection:
            return True
        try:
            import prisma
        except ImportError:
            return False

        data_layer_errors: Final = _exception_types(
            prisma.errors.DataError,
            prisma.errors.UniqueViolationError,
            prisma.errors.ForeignKeyViolationError,
            prisma.errors.MissingRequiredValueError,
            prisma.errors.RawQueryError,
            prisma.errors.TableNotFoundError,
            prisma.errors.RecordNotFoundError,
        )
        if isinstance(e, data_layer_errors):
            return False
        return isinstance(e, _exception_types(prisma.errors.PrismaError))

    @staticmethod
    def is_prisma_data_error(e: Exception) -> bool:
        """True iff ``e`` is a base prisma ``DataError``: the database processed
        the statement and refused the data itself (e.g. ``invalid byte sequence
        for encoding "UTF8": 0x00``), as opposed to a connectivity failure.

        Matched by exact type, not ``isinstance``: the specific data-layer
        subclasses (``UniqueViolationError``, ``TableNotFoundError``,
        ``MissingRequiredValueError`` ...) all derive from ``DataError`` but
        carry their own semantics, and a systemic one like a missing table must
        not be mistaken for a single poison row and bisected away. A raw
        Postgres execution error with no prisma P-code surfaces as the base
        ``DataError``.

        prisma also wraps the P1001 "can't reach database server" outage as a
        base ``DataError``, so a caller that must not treat an outage as a
        per-row data rejection has to additionally consult
        ``is_database_service_unavailable_error`` before acting on a True here.
        """
        try:
            import prisma
        except ImportError:
            return False

        return type(e) is prisma.errors.DataError

    @staticmethod
    def is_rejected_row_error(e: Exception) -> bool:
        """True iff Postgres refused the rows themselves: a base ``DataError``, or a raw query failing with a data
        exception (SQLSTATE class 22), integrity violation (class 23) or a value too large for an index (class 54). Systemic raw failures such as a missing
        table (42P01) or a deadlock (40P01) stay False so the batch is retried instead of dropped."""
        try:
            import prisma
        except ImportError:
            return False

        if PrismaDBExceptionHandler.is_prisma_data_error(e):
            return True
        if not isinstance(e, _exception_types(prisma.errors.RawQueryError)):
            return False
        sqlstate: Final = PrismaDBExceptionHandler.postgres_sqlstate(e)
        return sqlstate is not None and sqlstate[:2] in _REJECTED_ROW_SQLSTATE_CLASSES

    @staticmethod
    def is_database_transport_error(e: Exception) -> bool:
        """
        Returns True only for transport/connectivity failures where a reconnect
        attempt makes sense (e.g. DB is unreachable, connection dropped).

        Use this for reconnect logic — data-layer errors like UniqueViolationError
        mean the DB IS reachable, so reconnecting would be pointless.
        """
        if isinstance(e, DB_CONNECTION_ERROR_TYPES):
            return True
        if isinstance(e, ProxyException) and e.type == ProxyErrorTypes.no_db_connection:
            return True
        try:
            import prisma
        except ImportError:
            return False

        if isinstance(
            e,
            _exception_types(
                prisma.errors.ClientNotConnectedError,
                prisma.errors.HTTPClientClosedError,
            ),
        ):
            return True
        if PrismaDBExceptionHandler.is_database_capacity_error(e):
            return False
        if _prisma_error_code(e) == "P1017":
            return True
        if isinstance(e, _exception_types(prisma.errors.PrismaError)):
            error_message: Final = str(e).lower()
            connection_keywords: Final = (
                "can't reach database server",
                "cannot reach database server",
                "can't connect",
                "cannot connect",
                "connection error",
                "connection closed",
                "timed out",
                "timeout",
                "connection refused",
                "network is unreachable",
                "no route to host",
                "broken pipe",
            )
            if any(keyword in error_message for keyword in connection_keywords):
                return True
        return False

    @staticmethod
    def is_prisma_error(e: Exception) -> bool:
        try:
            import prisma
        except ImportError:
            return False

        return isinstance(e, _exception_types(prisma.errors.PrismaError))

    @staticmethod
    def is_deadlock_error(e: Exception) -> bool:
        """True iff ``e`` is a Postgres deadlock (P2034 / 40P01) surfaced through prisma."""
        try:
            import prisma
        except ImportError:
            return False

        if not isinstance(e, _exception_types(prisma.errors.PrismaError)):
            return False
        if getattr(e, "code", None) == "P2034":
            return True
        error_message = str(e).lower()
        return (
            "deadlock detected" in error_message
            or "40p01" in error_message
            or "write conflict or a deadlock" in error_message
        )

    @staticmethod
    def is_database_capacity_error(e: Exception) -> bool:
        """True iff Postgres refused the pool a new connection (SQLSTATE 53300:
        ``too many clients already``, a reserved slot, or a per-role limit) or
        prisma's own pool timed out handing one over (P2024). The server is up
        but full, so the failure is neither a transport error (which would tear
        the engine down and open yet more connections against it) nor a
        rejection of the rows being written."""
        try:
            import prisma
        except ImportError:
            return False

        if not isinstance(e, _exception_types(prisma.errors.PrismaError)):
            return False
        if isinstance(e, prisma.errors.DataError) and _error_code(e) == _PRISMA_POOL_TIMEOUT_CODE:
            return True
        if PrismaDBExceptionHandler.postgres_sqlstate(e) == "53300":
            return True
        error_message: Final = str(e).lower()
        return any(phrase in error_message for phrase in _CONNECTION_CAPACITY_PHRASES)

    @staticmethod
    def is_database_not_accepting_connections_error(e: Exception) -> bool:
        """True iff Postgres refused the connection because it is starting up, shutting
        down or in crash recovery (SQLSTATE 57P03). The refusal comes before any statement
        runs, so nothing the write carried was applied."""
        try:
            import prisma
        except ImportError:
            return False

        if not isinstance(e, _exception_types(prisma.errors.PrismaError)):
            return False
        if PrismaDBExceptionHandler.postgres_sqlstate(e) == _NOT_ACCEPTING_CONNECTIONS_SQLSTATE:
            return True
        error_message: Final = str(e).lower()
        return any(phrase in error_message for phrase in _NOT_ACCEPTING_CONNECTIONS_PHRASES)

    @staticmethod
    def is_database_lifecycle_error(e: Exception) -> bool:
        """True iff Postgres failed the statement because of a server lifecycle event:
        a refused connection during startup, shutdown or recovery (57P03), or a session
        the server terminated (57P01, 57P02, 57P05). The server comes back on its own,
        so the rows are not at fault. A terminated session may have committed before it
        was cut, so only ``is_database_not_accepting_connections_error`` proves a
        non-idempotent write never applied."""
        try:
            import prisma
        except ImportError:
            return False

        if PrismaDBExceptionHandler.is_database_not_accepting_connections_error(e):
            return True
        if not isinstance(e, _exception_types(prisma.errors.PrismaError)):
            return False
        if PrismaDBExceptionHandler.postgres_sqlstate(e) in _SERVER_TERMINATED_SQLSTATES:
            return True
        error_message: Final = str(e).lower()
        return any(phrase in error_message for phrase in _SERVER_TERMINATED_PHRASES)

    @staticmethod
    def is_lock_timeout_error(e: Exception) -> bool:
        """True iff Postgres cancelled a statement for exceeding ``lock_timeout``
        (SQLSTATE 55P03). The statement never acquired its lock, so it never
        applied and the transaction rolled back: the rows it carried are safe to
        re-send, and the pooled connection is free again rather than pinned
        behind the holder."""
        try:
            import prisma
        except ImportError:
            return False

        if not isinstance(e, _exception_types(prisma.errors.PrismaError)):
            return False
        if PrismaDBExceptionHandler.postgres_sqlstate(e) == _LOCK_TIMEOUT_SQLSTATE:
            return True
        return _LOCK_TIMEOUT_PHRASE in str(e).lower()

    @staticmethod
    def is_transaction_expired_error(e: Exception) -> bool:
        """True iff Prisma rolled back an interactive transaction that outlived its timeout, so nothing it wrote
        was committed."""
        try:
            import prisma
        except ImportError:
            return False

        return isinstance(e, _exception_types(prisma.errors.TransactionExpiredError))

    @staticmethod
    def is_statement_timeout_error(e: Exception) -> bool:
        """True iff Postgres cancelled a statement for exceeding ``statement_timeout`` (SQLSTATE 57014)."""
        try:
            import prisma
        except ImportError:
            return False

        if not isinstance(e, _exception_types(prisma.errors.PrismaError)):
            return False
        if PrismaDBExceptionHandler.postgres_sqlstate(e) == _STATEMENT_TIMEOUT_SQLSTATE:
            return True
        return _STATEMENT_TIMEOUT_PHRASE in str(e).lower()

    @staticmethod
    def postgres_sqlstate(e: Exception) -> str | None:
        """The SQLSTATE Postgres attached to a failed statement, as prisma surfaces it, or None."""
        try:
            import prisma
        except ImportError:
            return None

        if not isinstance(e, _exception_types(prisma.errors.DataError)):
            return None
        try:
            meta: Final = _DATABASE_ERROR_META.validate_python(getattr(e, "meta", None))
        except ValidationError:
            return _batch_postgres_sqlstate(e)
        code: Final = meta.get("code")
        return code if isinstance(code, str) else _batch_postgres_sqlstate(e)

    @staticmethod
    def is_read_only_transaction_error(e: Exception) -> bool:
        """True iff ``e`` is Postgres SQLSTATE 25006 surfaced through prisma: the
        pooled session answers reads but rejects writes, so the connection is
        poisoned until the client is recreated."""
        try:
            import prisma
        except ImportError:
            return False

        if not isinstance(e, _exception_types(prisma.errors.PrismaError)):
            return False
        error_message: Final = str(e).lower()
        return '"25006"' in error_message or "read-only transaction" in error_message

    @staticmethod
    def is_prisma_engine_internal_error(e: Exception) -> bool:
        """True iff ``e`` is a non-``PrismaError`` exception raised from inside
        prisma-client-py's query-engine layer.

        During the instant a DB connection is torn down, the query engine can
        return a malformed error payload (``user_facing_error.meta`` is
        ``null``). prisma-client-py's ``handle_response_errors`` then crashes
        with ``AttributeError: 'NoneType' object has no attribute 'get'``
        before it can raise the proper P1001 "can't reach database server"
        error. That AttributeError carries no connection keyword, so it can't
        be matched by message; identify it by its ``prisma.engine`` origin
        instead.

        Recognized ``PrismaError`` subclasses are excluded: connectivity ones
        are already classified by type/keyword above, and data-layer ones
        (the DB IS reachable) must stay 401.
        """
        try:
            import prisma
        except ImportError:
            return False

        if isinstance(e, _exception_types(prisma.errors.PrismaError)):
            return False
        tb = e.__traceback__ if hasattr(e, "__traceback__") else None
        while tb is not None:
            if _frame_module_name(tb.tb_frame).startswith("prisma.engine"):
                return True
            tb = tb.tb_next
        return False

    @staticmethod
    def is_database_service_unavailable_error(e: Exception) -> bool:
        """True iff the exception means the database could not answer at the
        infrastructure level (connection refused, socket/interface failure,
        timeout) rather than a genuine auth failure (key not found) or a
        data-layer error (the DB IS reachable and rejected the data).

        Auth must answer 401 only for a key the DB confirms is invalid. When
        the DB itself is unreachable, the request has to surface as 503 so
        callers retry instead of treating valid keys as invalid during an
        outage.

        Note: prisma-client-py mislabels the P1001 "can't reach database
        server" connectivity failure as a ``DataError`` (a data-layer type),
        so a type-only check misses real outages. ``is_database_transport_error``
        keyword-matches the connection message and catches that masquerade,
        while genuine data errors (no connection keyword) correctly stay 401.

        The Postgres "cached plan must not change result type" error is matched
        here, not in ``is_database_transport_error``: it is a transient stale-DB-
        state condition (not an invalid key), but the connection is healthy so it
        must not trigger a reconnect.

        A non-``PrismaError`` raised from inside the prisma query engine (e.g.
        the ``AttributeError`` from ``handle_response_errors`` when the engine
        returns a malformed error payload mid-tear-down) is also treated as
        unavailable; see ``is_prisma_engine_internal_error``.
        """
        import asyncio

        if PrismaDBExceptionHandler.is_database_infrastructure_error(e):
            return True
        if PrismaDBExceptionHandler.is_database_transport_error(e):
            return True
        if PrismaDBExceptionHandler.is_database_capacity_error(e):
            return True
        if PrismaDBExceptionHandler.is_database_lifecycle_error(e):
            return True
        if PrismaDBExceptionHandler.is_prisma_engine_internal_error(e):
            return True
        if "cached plan must not change result type" in str(e).lower():
            return True

        # OSError already covers ConnectionError and (Py3.3+) TimeoutError.
        # asyncio.TimeoutError is a distinct class before Py3.11.
        if isinstance(e, (OSError, asyncio.TimeoutError)):
            return True

        try:
            import asyncpg
        except ImportError:
            return False

        return isinstance(
            e,
            (
                asyncpg.exceptions.PostgresConnectionError,
                asyncpg.exceptions.InterfaceError,
            ),
        )

    @staticmethod
    def is_permanent_database_fault(e: Exception) -> bool:
        """True for a service-unavailable failure that will not clear on its
        own: an engine-layer ``PrismaError`` (missing or version-skewed engine
        binary, engine error status, misused transaction) that is neither the
        transient ``EngineConnectionError`` nor a reconnectable transport failure.

        Picks only the wording of a 503, never whether one is sent;
        ``is_database_service_unavailable_error`` stays the status gate.
        """
        if PrismaDBExceptionHandler.is_database_connection_error(e):
            return False
        if PrismaDBExceptionHandler.is_database_transport_error(e):
            return False
        return PrismaDBExceptionHandler.is_database_infrastructure_error(e)

    @staticmethod
    def database_unavailable_message(e: Exception) -> str:
        """The 503 detail for a service-unavailable database failure: retry
        guidance for a transient outage, a pointer at the deployment for a
        fault that retrying cannot fix. A permanent fault anywhere in the
        exception chain wins, since the transport error that surfaced it is
        not what blocks recovery."""
        fault: Final = PrismaDBExceptionHandler.find_database_service_unavailable_error_in_chain(e) or e
        if not PrismaDBExceptionHandler.is_permanent_database_fault(fault) or _is_transaction_start_timeout(fault):
            return _TRANSIENT_DB_UNAVAILABLE_MESSAGE
        return (
            "Service Unavailable, the authentication database query engine reported "
            f"{type(fault).__name__}, which is not a transient outage and will not clear by retrying. "
            "The proxy deployment needs attention."
        )

    @staticmethod
    def service_unavailable_proxy_exception(e: Exception) -> ProxyException:
        return ProxyException(
            message=PrismaDBExceptionHandler.database_unavailable_message(e),
            type=ProxyErrorTypes.no_db_connection,
            param=None,
            code=HTTPStatus.SERVICE_UNAVAILABLE.value,
        )

    @staticmethod
    def find_database_service_unavailable_error_in_chain(e: BaseException) -> Exception | None:
        """The exception in the ``__cause__`` / ``__context__`` chain that
        ``is_database_service_unavailable_error`` accepts, or ``None``. Callers
        that word a response by the kind of outage need the wrapped database
        error itself, not just the fact that one is present. A permanent fault
        outranks a transient one wherever it sits in the chain: a reconnect that
        dies on a missing engine binary raises the transport error last, but the
        binary is what keeps the database down."""
        outages: Final = _database_service_unavailable_errors(e)
        permanent: Final = next(filter(PrismaDBExceptionHandler.is_permanent_database_fault, outages), None)
        return permanent if permanent is not None else next(iter(outages), None)

    @staticmethod
    def is_database_service_unavailable_error_in_chain(e: BaseException) -> bool:
        """Like ``is_database_service_unavailable_error`` but also walks the
        ``__cause__`` / ``__context__`` chain.

        ``is_database_service_unavailable_error`` classifies a single exception
        by type, which a caller that catches a raw DB failure and re-raises a
        domain exception of a different type defeats. A type check on the
        wrapper misses the outage, so the caller would mistake an
        infrastructure fault for an auth failure. Walking the chain recovers the
        real signal, which is the PEP 3134 way to inspect a wrapped cause.

        The walk is depth-bounded, which also makes it cycle-safe.
        """
        return PrismaDBExceptionHandler.find_database_service_unavailable_error_in_chain(e) is not None

    @staticmethod
    def is_database_outage_in_chain(e: BaseException) -> bool:
        """``is_database_service_unavailable_error_in_chain`` for a caller that
        does not know a database call raised. An ``OSError``, a timeout or an
        httpx transport error counts only when the database client raised it,
        since a missing file or an unreachable guardrail, IdP or provider host
        raises the same types."""
        return any(isinstance(link, Exception) and _is_database_outage(link) for link in exception_chain(e))

    @staticmethod
    def handle_db_exception(e: Exception):
        """
        Primary handler for `allow_requests_on_db_unavailable` flag. Decides whether to raise a DB Exception or not based on the flag.

        - If exception is a DB Connection Error, and `allow_requests_on_db_unavailable` is True,
            - Do not raise an exception, return None
        - Else, raise the exception
        """
        if (
            PrismaDBExceptionHandler.is_database_connection_error(e)
            and PrismaDBExceptionHandler.should_allow_request_on_db_unavailable()
        ):
            return
        raise e


# Default fallback timeouts when neither the caller nor the prisma_client
# expose `_db_auth_reconnect_timeout_seconds` / `_db_auth_reconnect_lock_timeout_seconds`.
# Match the auth path's existing defaults so behavior is uniform across read paths.
_DEFAULT_RECONNECT_TIMEOUT_SECONDS: Final = 2.0
_DEFAULT_RECONNECT_LOCK_TIMEOUT_SECONDS: Final = 0.1


def _coerce_timeout(value: object, fallback: float) -> float:
    """Return `value` if it is a real int/float, else `fallback`. Guards
    against tests that mock `prisma_client` and leave the timeout slots as
    MagicMock instances."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return fallback


_ReadResultT = TypeVar("_ReadResultT")


class _DBReconnectClient(Protocol):
    """The one method `call_with_db_reconnect_retry` needs from a Prisma client."""

    async def attempt_db_reconnect(
        self,
        *,
        reason: str,
        timeout_seconds: float | None = None,
        lock_timeout_seconds: float | None = None,
    ) -> bool: ...


async def call_with_db_reconnect_retry(
    prisma_client: _DBReconnectClient,
    coro_factory: Callable[[], Awaitable[_ReadResultT]],
    *,
    reason: str,
    retry_safe_error_types: tuple[type[Exception], ...] | None = None,
    timeout_seconds: float | None = None,
    lock_timeout_seconds: float | None = None,
) -> _ReadResultT:
    """Run a Prisma read coroutine with one transport-reconnect-and-retry.

    The canonical "self-heal a transient DB transport blip" wrapper used by
    `PrismaClient.get_generic_data` and other read paths. Mirrors the inline
    pattern in `auth_checks._fetch_key_object_from_db_with_reconnect` so we
    have a single implementation rather than three drifting copies.

    Behavior:
      1. Await `coro_factory()`. On success, return its value.
      2. On exception, if it is NOT a transport error (per
         `is_database_transport_error`), re-raise — data-layer errors like
         `UniqueViolationError` mean the DB is reachable, reconnect would be
         pointless. Transport errors outside `retry_safe_error_types` are
         re-raised too.
      3. If `prisma_client` does not expose `attempt_db_reconnect`, re-raise.
         This guards against partial stand-ins / older clients in tests.
      4. Call `prisma_client.attempt_db_reconnect(reason=...)`. If it returns
         False (cooldown / lock contention / reconnect failure), re-raise.
      5. Otherwise await `coro_factory()` a second time and return / propagate
         its result. At-most-one retry by construction — no infinite loop.

    `coro_factory` MUST be a zero-arg callable that returns a fresh awaitable
    on each call. Passing an already-awaited coroutine would fail on retry
    with `RuntimeError: cannot reuse already awaited coroutine`.

    `reason` should follow `<subsystem>_<operation>_<table>_failure` so
    telemetry distinguishes between fan-out callers (e.g.
    `_update_config_from_db` issues four concurrent reads).

    Args:
        prisma_client: The `PrismaClient` (or stand-in) that owns
            `attempt_db_reconnect` and the `_db_auth_reconnect_*` defaults.
        coro_factory: Zero-arg callable returning the read awaitable.
        reason: Telemetry tag forwarded to `attempt_db_reconnect`.
        retry_safe_error_types: Which transport errors may be replayed, or
            None for every transport error. A non-idempotent write must narrow
            this to `DB_RETRY_SAFE_ERROR_TYPES`, where the statements provably
            never reached the database.
        timeout_seconds: Optional override for the reconnect cycle timeout.
            Defaults to `prisma_client._db_auth_reconnect_timeout_seconds`,
            then to 2.0s.
        lock_timeout_seconds: Optional override for how long the helper will
            wait to acquire the reconnect lock. Defaults to
            `prisma_client._db_auth_reconnect_lock_timeout_seconds`, then to
            0.1s.

    Returns:
        Whatever `coro_factory()` returns (on first or second attempt).

    Raises:
        Whatever `coro_factory()` raises if the failure is not a transport
        error, or if the reconnect attempt does not succeed, or if the retry
        also fails.
    """
    try:
        return await coro_factory()
    except Exception as first_exc:
        if not PrismaDBExceptionHandler.is_database_transport_error(first_exc):
            raise
        if retry_safe_error_types is not None and not isinstance(first_exc, retry_safe_error_types):
            raise
        if not hasattr(prisma_client, "attempt_db_reconnect"):
            raise

        resolved_timeout: Final = _coerce_timeout(
            (
                timeout_seconds
                if timeout_seconds is not None
                else getattr(prisma_client, "_db_auth_reconnect_timeout_seconds", None)
            ),
            _DEFAULT_RECONNECT_TIMEOUT_SECONDS,
        )
        resolved_lock_timeout: Final = _coerce_timeout(
            (
                lock_timeout_seconds
                if lock_timeout_seconds is not None
                else getattr(prisma_client, "_db_auth_reconnect_lock_timeout_seconds", None)
            ),
            _DEFAULT_RECONNECT_LOCK_TIMEOUT_SECONDS,
        )

        verbose_db_logger.warning(
            "DB transport error on read; attempting reconnect-and-retry. reason=%s error=%s",
            reason,
            first_exc,
        )

        # Preserve the original transport error in telemetry. If
        # `attempt_db_reconnect` itself raises (e.g. lock cancellation, timer
        # error, unexpected internal failure), surfacing that exception
        # instead of `first_exc` would mask the actual DB transport problem
        # in `failure_handler` / `db_exceptions` alerts. Chain the reconnect
        # error as the cause for debuggability without losing the original.
        try:
            did_reconnect: Final = await prisma_client.attempt_db_reconnect(
                reason=reason,
                timeout_seconds=resolved_timeout,
                lock_timeout_seconds=resolved_lock_timeout,
            )
        except Exception as reconnect_exc:
            verbose_db_logger.warning(
                "DB reconnect attempt raised; preserving original transport error. reason=%s reconnect_error=%s",
                reason,
                reconnect_exc,
            )
            raise first_exc from reconnect_exc
        if not did_reconnect:
            raise

        # At most one retry. If the retry also raises a transport error, we
        # propagate — repeated reconnect-loops are the watchdog's job, not
        # this helper's.
        return await coro_factory()


class CommitOutcomeUnknownError(Exception):
    """COMMIT failed without proof of a rollback, so the transaction may have applied."""


_TransactionT = TypeVar("_TransactionT")


def _commit_was_rolled_back(e: Exception) -> bool:
    """Whether the failed COMMIT provably applied nothing: it never reached Postgres, Postgres answered with a write
    conflict or a deadlock, or prisma had already closed the expired transaction, which it answers with a bare 422.

    A full disk (53100), a lock timeout (55P03) and a cancelled statement (57014) also prove a rollback, since Postgres
    raises them as ERROR only before it writes the commit record. Prisma drops the SQLSTATE of a failed COMMIT, so they
    are told by Postgres' own wording. ERROR alone is no proof, because some poolers use it for a lost server."""
    import prisma.engine.errors

    return (
        db_write_never_sent(e)
        or PrismaDBExceptionHandler.is_deadlock_error(e)
        or _COMMIT_REFUSED.search(str(e)) is not None
        or isinstance(e, _exception_types(prisma.engine.errors.UnprocessableEntityError))
    )


@asynccontextmanager
async def transaction_reporting_lost_commits(
    transaction_manager: AbstractAsyncContextManager[_TransactionT],
) -> AsyncGenerator[_TransactionT]:
    """``transaction_manager``, raising ``CommitOutcomeUnknownError`` when COMMIT fails without proof of a rollback.

    Prisma reports a session lost mid-statement and one lost mid-COMMIT with the same P1017, yet only the first
    proves a rollback, so the phase has to be recorded here. A pooler adds its own wordings for a lost server, so any
    failure not known to be a rollback counts as unknown."""
    committing = False  # rebind-ok: flips once the caller's statements have all been answered
    try:
        async with transaction_manager as transaction:
            yield transaction
            committing = True  # rebind-ok: the body ended without raising, so only COMMIT is left
    except Exception as e:
        if committing and not _commit_was_rolled_back(e):
            raise CommitOutcomeUnknownError(f"COMMIT may have applied: {e}") from e
        raise


def db_write_failure_is_requeue_safe(e: Exception) -> bool:
    """Whether a failed write provably never applied, so its rows can be sent again without double counting."""
    if isinstance(e, CommitOutcomeUnknownError):
        return False
    if isinstance(e, RustDatabaseFailure):
        return e.requeue_safe
    if isinstance(e, DB_CONNECTION_ERROR_TYPES):
        return isinstance(e, DB_RETRY_SAFE_ERROR_TYPES)
    sqlstate: Final = PrismaDBExceptionHandler.postgres_sqlstate(e)
    return sqlstate is None or sqlstate[:2] not in _REJECTED_ROW_SQLSTATE_CLASSES


def db_write_never_sent(e: Exception) -> bool:
    """Whether the database could not take the write at all, because the client had no query engine to send it
    to (ClientNotConnectedError, NotConnectedError, ConnectError), it was unreachable (P1001), refusing connections
    (57P03) or full (53300, P2024), so even a non-idempotent write can be sent again."""
    if isinstance(e, DB_RETRY_SAFE_ERROR_TYPES):
        return True
    try:
        import prisma.engine.errors
    except ImportError:
        return False

    unsent_types: Final = _exception_types(
        prisma.errors.ClientNotConnectedError, prisma.engine.errors.NotConnectedError
    )
    if isinstance(e, unsent_types):
        return True
    if PrismaDBExceptionHandler.is_database_not_accepting_connections_error(e):
        return True
    if PrismaDBExceptionHandler.is_database_capacity_error(e):
        return True
    if _prisma_error_code(e) == _UNREACHABLE_PRISMA_CODE:
        return True
    if not PrismaDBExceptionHandler.is_prisma_error(e):
        return False
    error_message: Final = str(e).lower()
    return any(phrase in error_message for phrase in _UNREACHABLE_PHRASES)


def db_write_refused(e: Exception) -> bool:
    """Whether Postgres answered the write with an error that rolled it back: bad data (22), a constraint (23), a
    read-only transaction (25), a missing column or privilege (42), no resources (53), a program limit (54) or a held
    lock (55)."""
    sqlstate: Final = PrismaDBExceptionHandler.postgres_sqlstate(e)
    return sqlstate is not None and sqlstate[:2] in _REFUSED_WRITE_SQLSTATE_CLASSES
