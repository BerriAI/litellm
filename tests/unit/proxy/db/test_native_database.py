import asyncio
import datetime as dt
from collections.abc import Awaitable, Callable, Mapping
from contextvars import Context, copy_context
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import BestAvailableEncryption, load_pem_private_key, pkcs12
from cryptography.x509.oid import NameOID
from pydantic import TypeAdapter

from litellm._internal_context import (
    current_request_parent_otel_span,
    service_call_for,
    set_request_parent_otel_span,
)
from litellm._service_logger import ServiceLogging, ServiceTypes
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, db_write_failure_is_requeue_safe
from litellm.proxy.db.native_database import (
    ServiceLoggingEvents,
    TokenRotation,
    client_identity,
    keep_token_fresh,
    reader_token_rotation,
    writer_token_rotation,
)
from litellm.proxy.db.pgbouncer import PGBOUNCER_POOLED_ENV_VAR
from litellm.proxy.db.token_auth import IAMEndpoint, RdsIamTokenAuth
from litellm.rust_bridge._rust import (
    DatabaseEndpoint,
    RustDatabase,
    RustDatabaseFailure,
    RustJwtKeyMappingRepository,
    RustKeyRepository,
    RustModelAccessGroupRepository,
)

NOW: Final = datetime(2026, 11, 3, 12, 0, 0)
_ADDRESS: Final = TypeAdapter(tuple[str, int])


def _rds_token(issued: datetime, lifetime_seconds: int) -> str:
    return (
        "db.internal:5432/?Action=connect&DBUser=litellm"
        f"&X-Amz-Date={issued:%Y%m%dT%H%M%SZ}&X-Amz-Expires={lifetime_seconds}&X-Amz-Signature=abc"
    )


def _identity(password: bytes) -> tuple[bytes, ec.EllipticCurvePrivateKey, x509.Certificate]:
    key: Final = ec.generate_private_key(ec.SECP256R1())
    name: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "litellm")])
    cert: Final = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc))
        .not_valid_after(dt.datetime(2027, 1, 1, tzinfo=dt.timezone.utc))
        .sign(key, hashes.SHA256())
    )
    bundle: Final = pkcs12.serialize_key_and_certificates(
        b"litellm", key, cert, None, BestAvailableEncryption(password)
    )
    return bundle, key, cert


def test_client_identity_hands_over_the_pkcs12_identity_as_pem() -> None:
    bundle, key, cert = _identity(b"s3cret")
    read: Final = {Path("/certs/client.p12"): bundle}

    identity: Final = client_identity(
        "postgresql://u@db/proxy?sslmode=require&sslidentity=/certs/client.p12&sslpassword=s3cret",
        read_file=read.__getitem__,
    )

    assert identity is not None
    assert x509.load_pem_x509_certificate(identity["cert_pem"].encode()) == cert
    assert load_pem_private_key(identity["key_pem"].encode(), None).public_key() == key.public_key()


def test_client_identity_rejects_a_wrong_pkcs12_password() -> None:
    bundle, _, _ = _identity(b"s3cret")

    with pytest.raises(ValueError, match=r"Invalid password or PKCS12 data|Could not deserialize PKCS12 data"):
        client_identity(
            "postgresql://u@db/proxy?sslidentity=/certs/client.p12&sslpassword=wrong",
            read_file=lambda _path: bundle,
        )


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("postgresql://u@db/proxy?sslmode=require", id="no_identity_named"),
        pytest.param("postgresql://u@db/proxy?sslmode=disable&sslidentity=/certs/missing.p12", id="tls_disabled"),
    ],
)
def test_client_identity_reads_no_file_it_will_not_send(url: str) -> None:
    read: Final[dict[Path, bytes]] = {}

    assert client_identity(url, read_file=read.__getitem__) is None


def test_writer_token_rotation_follows_token_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    url: Final = "postgresql://litellm:tok@db.internal:5432/proxy?schema=s"
    monkeypatch.delenv("AZURE_POSTGRESQL_AUTH", raising=False)
    monkeypatch.delenv(PGBOUNCER_POOLED_ENV_VAR, raising=False)
    monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "false")
    assert writer_token_rotation(url) is None

    monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "true")
    monkeypatch.setenv("AWS_RDS_REGION", "us-west-2")
    assert writer_token_rotation(url) == TokenRotation(
        auth=RdsIamTokenAuth(region="us-west-2"),
        endpoint=IAMEndpoint(host="db.internal", port="5432", user="litellm", name="proxy", schema="s"),
    )


def test_reader_token_rotation_uses_the_reader_region_even_when_the_writer_is_pooled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url: Final = "postgresql://reader:tok@replica.internal:5433/proxy"
    monkeypatch.delenv("AZURE_POSTGRESQL_AUTH", raising=False)
    monkeypatch.setenv(PGBOUNCER_POOLED_ENV_VAR, "true")
    monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "false")
    assert reader_token_rotation(url) is None

    monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "true")
    monkeypatch.setenv("AWS_RDS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_RDS_READ_REPLICA_REGION", "eu-west-1")
    assert reader_token_rotation(url) == TokenRotation(
        auth=RdsIamTokenAuth(region="eu-west-1"),
        endpoint=IAMEndpoint(host="replica.internal", port="5433", user="reader", name="proxy"),
    )


def test_pooled_writer_needs_no_token_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "true")
    monkeypatch.setenv(PGBOUNCER_POOLED_ENV_VAR, "true")

    assert writer_token_rotation("postgresql://litellm:local@127.0.0.1:6432/proxy") is None


@pytest.mark.parametrize(
    "token, expected_seconds",
    [
        pytest.param(_rds_token(NOW, 900), 720.0, id="refreshes_buffer_before_expiry"),
        pytest.param(_rds_token(NOW - timedelta(seconds=890), 900), 30.0, id="never_sooner_than_retry_floor"),
        pytest.param("opaque", 600.0, id="unreadable_expiry_uses_fallback"),
    ],
)
def test_token_rotation_schedules_the_next_refresh(token: str, expected_seconds: float) -> None:
    rotation: Final = TokenRotation(
        auth=RdsIamTokenAuth(), endpoint=IAMEndpoint(host="db", port="5432", user="u", name="n")
    )

    assert rotation.seconds_until_refresh(token, NOW) == expected_seconds


class _Sink:
    def __init__(self, wanted: int) -> None:
        self.passwords: tuple[str, ...] = ()
        self._wanted: Final = wanted
        self.done: Final = asyncio.Event()

    def install(self, password: str) -> None:
        self.passwords = (*self.passwords, password)
        if len(self.passwords) >= self._wanted:
            self.done.set()


class _Schedule:
    def __init__(self) -> None:
        self.delays: tuple[float, ...] = ()

    async def sleep(self, seconds: float) -> None:
        self.delays = (*self.delays, seconds)
        await asyncio.sleep(0)


def _minting(*outcomes: str | Exception) -> TokenRotation:
    remaining: Final = iter(outcomes)

    def mint(_auth: object, _endpoint: object) -> str:
        outcome: Final = next(remaining)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return TokenRotation(
        auth=RdsIamTokenAuth(), endpoint=IAMEndpoint(host="db", port="5432", user="u", name="n"), mint_token=mint
    )


async def _run_until(sink: _Sink, rotation: TokenRotation, schedule: _Schedule) -> None:
    task: Final = asyncio.create_task(
        keep_token_fresh(sink.install, rotation, "opaque", now=lambda: NOW, sleep=schedule.sleep)
    )
    await asyncio.wait_for(sink.done.wait(), timeout=5)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_keep_token_fresh_installs_each_minted_token() -> None:
    sink: Final = _Sink(wanted=2)
    schedule: Final = _Schedule()

    await _run_until(sink, _minting("first%2Ftoken", _rds_token(NOW, 900)), schedule)

    assert sink.passwords == ("first/token", _rds_token(NOW, 900))
    assert schedule.delays[:2] == (600.0, 600.0)


@pytest.mark.asyncio
async def test_keep_token_fresh_retries_a_failed_mint() -> None:
    sink: Final = _Sink(wanted=1)
    schedule: Final = _Schedule()

    await _run_until(sink, _minting(RuntimeError("sts down"), "recovered"), schedule)

    assert sink.passwords == ("recovered",)
    assert schedule.delays[:2] == (600.0, 30.0)


class _RecordingServiceLogging(ServiceLogging):
    def __init__(self) -> None:
        super().__init__(mock_testing=True)
        self.events: tuple[tuple[str, str, float, Mapping[str, str] | None, str | None], ...] = ()
        self.parents: tuple[object, ...] = ()
        self.ambient_parents: tuple[object, ...] = ()
        self.traces_only: tuple[bool, ...] = ()
        self.arrived: Final = asyncio.Event()

    async def async_service_success_hook(
        self,
        service: ServiceTypes,
        call_type: str,
        duration: float,
        parent_otel_span: object = None,
        start_time: datetime | float | None = None,
        end_time: datetime | float | None = None,
        event_metadata: dict[str, str] | None = None,
        caller: str | None = None,
        *,
        traces_only: bool = False,
    ) -> None:
        self.traces_only = (*self.traces_only, traces_only)
        self.ambient_parents = (*self.ambient_parents, current_request_parent_otel_span())
        self.events = (*self.events, (service.value, call_type, duration, event_metadata, None))
        self.parents = (*self.parents, parent_otel_span)
        self.arrived.set()

    async def async_service_failure_hook(
        self,
        service: ServiceTypes,
        duration: float,
        error: str | Exception,
        call_type: str,
        parent_otel_span: object = None,
        start_time: datetime | float | None = None,
        end_time: datetime | float | None = None,
        event_metadata: dict[str, str] | None = None,
        caller: str | None = None,
        *,
        traces_only: bool = False,
    ) -> None:
        self.traces_only = (*self.traces_only, traces_only)
        self.ambient_parents = (*self.ambient_parents, current_request_parent_otel_span())
        self.events = (*self.events, (service.value, call_type, duration, event_metadata, str(error)))
        self.parents = (*self.parents, parent_otel_span)
        self.arrived.set()


@pytest.mark.asyncio
async def test_service_logging_events_reach_the_loop_from_another_thread() -> None:
    logging: Final = _RecordingServiceLogging()
    events: Final = ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=lambda: logging)

    await asyncio.to_thread(
        events.record, "add_key_spend", "LiteLLM_VerificationToken", "update", NOW.timestamp(), 0.25, None
    )
    await asyncio.wait_for(logging.arrived.wait(), timeout=5)
    logging.arrived.clear()
    await asyncio.to_thread(events.record, "health_check", None, None, NOW.timestamp(), 1.5, "pool timed out")
    await asyncio.wait_for(logging.arrived.wait(), timeout=5)

    assert logging.events == (
        (
            "postgres",
            "add_key_spend",
            0.25,
            {"table_name": "LiteLLM_VerificationToken", "db_operation": "update"},
            None,
        ),
        ("postgres", "health_check", 1.5, {}, "pool timed out"),
    )


@pytest.mark.asyncio
async def test_native_health_check_failure_reports_a_db_event() -> None:
    logging: Final = _RecordingServiceLogging()
    native: Final = await RustDatabase.connect(
        ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=lambda: logging),
        await DatabaseEndpoint.resolve("postgresql://litellm:secret@127.0.0.1:1/proxy?pool_timeout=1", 2),
    )

    with pytest.raises(RustDatabaseFailure, match="database query failed"):
        await native.health_check()
    await asyncio.wait_for(logging.arrived.wait(), timeout=5)
    await native.close()

    assert len(logging.events) == 1
    service, call_type, duration, metadata, failure = logging.events[0]
    assert (service, call_type, metadata) == ("postgres", "health_check", {})
    assert duration > 0
    assert failure is not None and "database query failed" in failure


@pytest.mark.asyncio
async def test_service_logging_events_parent_under_the_recording_contexts_request_span() -> None:
    logging: Final = _RecordingServiceLogging()
    events: Final = ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=lambda: logging)
    request_span: Final = object()

    async def record_in_request() -> None:
        set_request_parent_otel_span(request_span)  # pyright: ignore[reportArgumentType]  # a sentinel stands in for the OTel span
        await asyncio.to_thread(events.record, "get_data", None, None, NOW.timestamp(), 0.1, None)

    await asyncio.create_task(record_in_request())
    await asyncio.wait_for(logging.arrived.wait(), timeout=5)

    assert logging.parents == (request_span,)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "pool timed out"])
async def test_a_call_made_for_several_requests_is_counted_once_and_traced_in_each_of_them(failure: str | None) -> None:
    logging: Final = _RecordingServiceLogging()
    events: Final = ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=lambda: logging)
    spans: Final = (object(), object(), object())

    async def request_context(span: object) -> Context:
        set_request_parent_otel_span(span)  # pyright: ignore[reportArgumentType]  # a sentinel stands in for the OTel span
        return copy_context()

    requests: Final = tuple([await asyncio.create_task(request_context(span)) for span in spans])
    with service_call_for(requests):
        await asyncio.to_thread(events.record, "insert", None, None, NOW.timestamp(), 0.1, failure)
    await asyncio.wait_for(logging.arrived.wait(), timeout=5)
    await asyncio.sleep(0)

    assert logging.parents == spans
    assert logging.ambient_parents == spans
    assert logging.traces_only == (False, True, True)
    assert logging.events == (("postgres", "insert", 0.1, {}, failure),) * 3


async def _key_find(native: RustDatabase) -> object:
    return await RustKeyRepository(native).find("hashed")


async def _jwt_mapped_token(native: RustDatabase) -> object:
    return await RustJwtKeyMappingRepository(native).mapped_token("sub", "user", None)


async def _model_access_group_names(native: RustDatabase) -> object:
    return await RustModelAccessGroupRepository(native).find_names(10)


@pytest.mark.asyncio
@pytest.mark.parametrize("read", [_key_find, _jwt_mapped_token, _model_access_group_names])
@pytest.mark.parametrize("in_request", [True, False])
async def test_auth_repository_reads_report_their_db_event_under_the_callers_request_span(
    read: Callable[[RustDatabase], Awaitable[object]], in_request: bool
) -> None:
    logging: Final = _RecordingServiceLogging()
    native: Final = await RustDatabase.connect(
        ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=lambda: logging),
        await DatabaseEndpoint.resolve("postgresql://litellm:secret@127.0.0.1:1/proxy?pool_timeout=1", 2),
    )
    request_span: Final = object()

    async def read_in_request() -> None:
        if in_request:
            set_request_parent_otel_span(request_span)  # pyright: ignore[reportArgumentType]  # a sentinel stands in for the OTel span
        with pytest.raises(RustDatabaseFailure):
            await read(native)

    try:
        await asyncio.create_task(read_in_request())
        await asyncio.wait_for(logging.arrived.wait(), timeout=5)
    finally:
        await native.close()

    assert logging.parents == ((request_span,) if in_request else (None,))


async def _native_failure(url: str) -> RustDatabaseFailure:
    native: Final = await RustDatabase.connect(
        ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=lambda: None),
        await DatabaseEndpoint.resolve(url, 2),
    )
    try:
        with pytest.raises(RustDatabaseFailure) as raised:
            await native.health_check()
    finally:
        await native.close()
    return raised.value


async def _drop_connection(_: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    writer.close()


@pytest.mark.asyncio
async def test_refused_connection_is_unavailable_and_safe_to_requeue() -> None:
    error: Final = await _native_failure("postgresql://litellm@127.0.0.1:1/proxy?pool_timeout=1")

    assert error.kind == "unreachable"
    assert PrismaDBExceptionHandler.is_database_connection_error(error)
    assert db_write_failure_is_requeue_safe(error)


@pytest.mark.asyncio
async def test_native_dropped_connection_is_unavailable_but_not_requeue_safe() -> None:
    server: Final = await asyncio.start_server(_drop_connection, "127.0.0.1", 0)
    _, port = _ADDRESS.validate_python(server.sockets[0].getsockname())
    try:
        error: Final = await _native_failure(
            f"postgresql://litellm:secret@127.0.0.1:{port}/proxy?pool_timeout=5&sslmode=disable"
        )
    finally:
        server.close()
        await server.wait_closed()

    assert error.kind == "unreachable"
    assert PrismaDBExceptionHandler.is_database_connection_error(error)
    assert not db_write_failure_is_requeue_safe(error)
