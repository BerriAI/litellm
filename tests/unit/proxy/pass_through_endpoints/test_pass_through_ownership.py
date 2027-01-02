import asyncio
import logging
import secrets
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final

import httpx
import pytest
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient

import litellm
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth, hash_token
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    InitPassThroughEndpointHelpers,
    _registered_pass_through_routes,
)
from litellm.proxy.pass_through_endpoints.pass_through_ownership import (
    Nobody,
    PassThroughOwnership,
    Recorded,
    Unread,
    Verdict,
    may_touch,
)
from litellm.repositories.pass_through_object_owner_repository import Owner, PassThroughObjectOwnerRepository

_KEY_COLUMNS: Final = ("provider", "provider_account", "kind", "object_id")
Row = Mapping[str, object]


@dataclass
class _OwnerTable:
    rows: dict[tuple[object, ...], Row] = field(default_factory=dict)
    failures: int = 0
    reads: int = 0
    seconds_per_write: float = 0.0

    def _maybe_fail(self) -> None:
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionError("database unavailable")

    async def create_many(self, data: Sequence[Row], *, skip_duplicates: bool | None = None) -> int:
        self._maybe_fail()
        for row in data:
            key = tuple(row[column] for column in _KEY_COLUMNS)
            if key in self.rows and not skip_duplicates:
                raise ValueError("unique constraint")
            self.rows.setdefault(key, {"created_at": datetime.now(timezone.utc), **row})
        return len(data)

    async def find_unique(self, where: Mapping[str, Row]) -> SimpleNamespace | None:
        self.reads += 1
        self._maybe_fail()
        wanted: Final = where["_".join(_KEY_COLUMNS)]
        row: Final = self.rows.get(tuple(wanted[column] for column in _KEY_COLUMNS))
        return None if row is None else SimpleNamespace(**row)

    async def update_many(self, data: Row, where: Row) -> int:
        await asyncio.sleep(self.seconds_per_write)
        self._maybe_fail()
        matching: Final = [key for key, row in self.rows.items() if all(row[k] == v for k, v in where.items())]
        self.rows.update({key: {**self.rows[key], **data} for key in matching})
        return len(matching)

    async def delete_many(self, where: Mapping[str, Mapping[str, datetime]]) -> int:
        await asyncio.sleep(self.seconds_per_write)
        self._maybe_fail()
        cutoff: Final = where["created_at"]["lt"]
        expired: Final = [key for key, row in self.rows.items() if row["created_at"] < cutoff]
        for key in expired:
            del self.rows[key]
        return len(expired)


@dataclass
class _Proxy:
    table: _OwnerTable = field(default_factory=_OwnerTable)
    queued: list[Coroutine[object, None, None]] = field(default_factory=list)
    slept: list[float] = field(default_factory=list)
    now: float = 0.0
    connected: bool = True

    def __post_init__(self) -> None:
        async def sleep(seconds: float) -> None:
            self.slept.append(seconds)

        repository: Final = PassThroughObjectOwnerRepository(
            SimpleNamespace(db=SimpleNamespace(litellm_passthroughobjectowner=self.table))
        )
        self.ownership = PassThroughOwnership(
            repository=lambda: repository if self.connected else None,
            enqueue=self.queued.append,
            sleep=sleep,
            checked=InMemoryCache(default_ttl=600, clock=lambda: self.now),
        )

    def run_queued(self) -> None:
        async def run() -> None:
            while self.queued:
                await self.queued.pop(0)

        asyncio.run(run())


def _hash(character: str) -> str:
    return character * 64


def _virtual_key(key_hash: str, user_id: str | None = None, team_id: str | None = None) -> UserAPIKeyAuth:
    key: Final = UserAPIKeyAuth(api_key=key_hash, user_id=user_id, team_id=team_id)
    key.via_virtual_key = True
    return key


def _custom_auth(**fields: str) -> UserAPIKeyAuth:
    caller: Final = UserAPIKeyAuth(**fields)
    caller.authenticated_by_custom_auth = True
    return caller


ALICE: Final = _virtual_key(_hash("a"), "alice", "red")
BOB: Final = _virtual_key(_hash("b"), "bob", "blue")
ADMIN: Final = UserAPIKeyAuth(api_key=_hash("c"), user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)
JOB_ID: Final = "0d4f1c5e-aaaa-bbbb-cccc-1234567890ab"


@dataclass(frozen=True)
class _Provider:
    create: str
    upstream_create: str
    reply_id: str
    uses: tuple[tuple[str, str, str], ...]


PROVIDERS: Final = {
    "fal": _Provider(
        create="/fal_ai/fal-ai/trellis-2",
        upstream_create="https://queue.fal.run/fal-ai/trellis-2",
        reply_id="request_id",
        uses=tuple(
            (
                method,
                f"/fal_ai/fal-ai/trellis-2/requests/{JOB_ID}{tail}",
                f"https://queue.fal.run/fal-ai/trellis-2/requests/{JOB_ID}{tail}",
            )
            for method, tail in (("GET", ""), ("GET", "/status"), ("PUT", "/cancel"))
        ),
    ),
    "assemblyai": _Provider(
        create="/assemblyai/v2/transcript",
        upstream_create="https://api.assemblyai.com/v2/transcript",
        reply_id="id",
        uses=tuple(
            (
                method,
                f"/assemblyai/v2/transcript/{JOB_ID}{tail}",
                f"https://api.assemblyai.com/v2/transcript/{JOB_ID}{tail}",
            )
            for method, tail in (("GET", ""), ("GET", "/sentences"), ("DELETE", ""))
        ),
    ),
    "tinyfish": _Provider(
        create="/tinyfish/v1/automation/run-async",
        upstream_create="https://agent.tinyfish.ai/v1/automation/run-async",
        reply_id="run_id",
        uses=tuple(
            (method, f"/tinyfish/v1/runs/{JOB_ID}{tail}", f"https://agent.tinyfish.ai/v1/runs/{JOB_ID}{tail}")
            for method, tail in (("GET", ""), ("POST", "/cancel"))
        ),
    ),
    "anthropic": _Provider(
        create="/anthropic/v1/messages/batches",
        upstream_create="https://gateway.example/base/v1/messages/batches",
        reply_id="id",
        uses=tuple(
            (
                method,
                f"/anthropic/v1/messages/batches/{JOB_ID}{tail}",
                f"https://gateway.example/base/v1/messages/batches/{JOB_ID}{tail}",
            )
            for method, tail in (("GET", ""), ("GET", "/results"), ("POST", "/cancel"), ("DELETE", ""))
        ),
    ),
}
USES: Final = tuple(
    pytest.param(provider, use, id=f"{name}-{use[0]}-{use[1].rsplit('/', 1)[-1]}")
    for name, provider in PROVIDERS.items()
    for use in provider.uses
)


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch) -> _Proxy:
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints

    started: Final = _Proxy()
    monkeypatch.setattr(pass_through_endpoints, "pass_through_ownership", started.ownership)
    return started


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from litellm.proxy.proxy_server import app

    for name in ("FAL_AI", "ASSEMBLYAI", "TINYFISH", "ANTHROPIC"):
        monkeypatch.setenv(f"{name}_API_KEY", "provider-test-key")
    monkeypatch.setenv("ANTHROPIC_API_BASE", "https://gateway.example/base")
    for name in ("FAL_AI_QUEUE_API_BASE", "TINYFISH_AGENT_API_BASE", "SERVER_ROOT_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield TestClient(app)
    app.dependency_overrides.pop(user_api_key_auth, None)


def _call(client: TestClient, caller: UserAPIKeyAuth, method: str, path: str, upstream: str, answer: httpx.Response):
    from litellm.proxy.proxy_server import app

    app.dependency_overrides[user_api_key_auth] = lambda: caller
    with respx.mock(assert_all_called=True) as provider:
        provider.route(method=method, url=upstream).mock(return_value=answer)
        return client.request(method, path, json={"input": "x"} if method == "POST" else None)


def _create(client: TestClient, proxy: _Proxy, provider: _Provider, caller: UserAPIKeyAuth) -> None:
    answer: Final = httpx.Response(200, json={provider.reply_id: JOB_ID})
    created: Final = _call(client, caller, "POST", provider.create, provider.upstream_create, answer)
    assert created.status_code == 200, created.text
    assert created.json() == {provider.reply_id: JOB_ID}
    proxy.run_queued()


def _warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING and "Pass-through" in record.getMessage()
    )


@pytest.mark.parametrize(("provider", "use"), USES)
def test_each_job_records_its_creator_and_logs_only_another_callers_use(
    client: TestClient,
    proxy: _Proxy,
    caplog: pytest.LogCaptureFixture,
    provider: _Provider,
    use: tuple[str, str, str],
) -> None:
    _create(client, proxy, provider, ALICE)
    assert [
        (row["object_id"], row["user_id"], row["team_id"], row["key_hash"]) for row in proxy.table.rows.values()
    ] == [(JOB_ID, "alice", "red", _hash("a"))]
    recorded: Final = dict(proxy.table.rows)

    logged_for: Final[dict[str, tuple[str, ...]]] = {}
    for name, caller in (("alice", ALICE), ("admin", ADMIN), ("bob", BOB)):
        caplog.clear()
        answer = _call(client, caller, *use, httpx.Response(200, json={"id": JOB_ID, "status": "done"}))
        proxy.run_queued()
        assert (answer.status_code, answer.json()) == (200, {"id": JOB_ID, "status": "done"})
        logged_for[name] = _warnings(caplog)

    assert (logged_for["alice"], logged_for["admin"], len(logged_for["bob"])) == ((), (), 1)
    assert JOB_ID not in logged_for["bob"][0]
    assert _hash("b") not in logged_for["bob"][0]
    assert proxy.table.rows == recorded


@pytest.mark.usefixtures("client")
def test_an_admin_defined_endpoint_on_a_provider_path_is_not_that_provider(proxy: _Proxy) -> None:
    saved_registry: Final = dict(_registered_pass_through_routes)
    app: Final = FastAPI()
    app.dependency_overrides[user_api_key_auth] = lambda: ALICE
    try:
        InitPassThroughEndpointHelpers.add_subpath_route(
            app=app,
            path="/tinyfish",
            target="https://operator.example",
            custom_headers=None,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=None,
            endpoint_id="operator-tinyfish",
            methods=["POST"],
        )
        with respx.mock(assert_all_called=True) as upstream:
            upstream.post("https://operator.example/v1/automation/run").respond(200, json={"run_id": JOB_ID})
            created: Final = TestClient(app).post("/tinyfish/v1/automation/run", json={"goal": "x"})
    finally:
        _registered_pass_through_routes.clear()
        _registered_pass_through_routes.update(saved_registry)
    proxy.run_queued()
    assert (created.status_code, created.json()) == (200, {"run_id": JOB_ID})
    assert proxy.table.rows == {}


@pytest.mark.parametrize(
    ("caller", "recorded", "verdict"),
    (
        (Owner("alice", None, "k2"), Owner("alice", "red", "k1"), Verdict.OWN),
        (Owner("bob", "red", "k2"), Owner("alice", "red", "k1"), Verdict.OWN),
        (Owner(None, None, "k1"), Owner(None, None, "k1"), Verdict.OWN),
        (Owner("bob", "blue", "k2"), Owner("alice", "red", "k1"), Verdict.ANOTHER_CALLERS),
        (Owner(None, None, "k2"), Owner(None, None, "k1"), Verdict.ANOTHER_CALLERS),
        (Owner("red", "alice", "k2"), Owner("alice", "red", "k1"), Verdict.ANOTHER_CALLERS),
        (Owner(None, None, None), Owner(None, None, None), Verdict.ANOTHER_CALLERS),
        (Owner("bob", None, "k2"), Nobody(), Verdict.UNKNOWN),
        (Owner("bob", None, "k2"), Unread(), Verdict.UNKNOWN),
    ),
)
def test_a_job_is_shared_by_the_same_user_the_same_team_or_the_same_key(
    caller: Owner, recorded: Recorded, verdict: Verdict
) -> None:
    assert may_touch(caller, recorded) is verdict


BATCHES: Final = httpx.URL("https://api.anthropic.com/v1/messages/batches")


def _reply(proxy: _Proxy, caller: UserAPIKeyAuth = ALICE, object_id: object = JOB_ID, url: httpx.URL = BATCHES) -> None:
    proxy.ownership.on_reply("/anthropic/v1/messages/batches", "POST", url, 200, {"id": object_id}, caller)
    proxy.run_queued()


def _use(proxy: _Proxy, caller: UserAPIKeyAuth, path: str = f"/v1/messages/batches/{JOB_ID}") -> None:
    proxy.ownership.on_request(f"/anthropic{path}", httpx.URL(f"https://api.anthropic.com{path}"), caller)
    proxy.run_queued()


@pytest.mark.parametrize(
    ("route", "method", "url", "status", "reply"),
    (
        ("/anthropic/v1/messages/batches", "POST", str(BATCHES), 400, {"id": JOB_ID}),
        ("/anthropic/v1/messages/batches", "GET", str(BATCHES), 200, {"id": JOB_ID}),
        ("/anthropic/v1/messages/batches", "POST", str(BATCHES), 200, {"id": None}),
        ("/anthropic/v1/messages/batches", "POST", str(BATCHES), 200, {"id": "x" * 10_000}),
        ("/anthropic/v1/messages/batches", "POST", str(BATCHES), 200, None),
        ("/anthropic/v1/messages", "POST", "https://api.anthropic.com/v1/messages", 200, {"id": "msg_1"}),
        ("/anthropic/x", "POST", f"{BATCHES}/{JOB_ID}/cancel", 200, {"id": JOB_ID}),
        ("/fal_ai/x", "POST", f"https://queue.fal.run/a/b/requests/{JOB_ID}/cancel", 200, {"request_id": JOB_ID}),
        ("/mistral/v1/messages/batches", "POST", str(BATCHES), 200, {"id": JOB_ID}),
    ),
)
def test_only_a_successful_create_reply_records_an_owner(
    route: str, method: str, url: str, status: int, reply: object
) -> None:
    proxy: Final = _Proxy()
    proxy.ownership.on_reply(route, method, httpx.URL(url), status, reply, ALICE)
    proxy.run_queued()
    assert proxy.table.rows == {}


def test_the_first_recorded_owner_is_kept_and_a_second_create_is_not_a_failure() -> None:
    proxy: Final = _Proxy()
    _reply(proxy, ALICE)
    _reply(proxy, BOB)
    assert [row["user_id"] for row in proxy.table.rows.values()] == ["alice"]
    assert proxy.slept == []


def test_the_same_id_at_another_upstream_is_another_job() -> None:
    proxy: Final = _Proxy()
    _reply(proxy, ALICE)
    _reply(proxy, BOB, url=httpx.URL("https://other.example/v1/messages/batches"))
    assert [row["user_id"] for row in proxy.table.rows.values()] == ["alice", "bob"]


def test_nothing_is_queued_without_a_database() -> None:
    proxy: Final = _Proxy(connected=False)
    proxy.ownership.on_reply("/anthropic/v1/messages/batches", "POST", BATCHES, 200, {"id": JOB_ID}, ALICE)
    proxy.ownership.on_request("/anthropic/x", httpx.URL(f"{BATCHES}/{JOB_ID}"), BOB)
    asyncio.run(proxy.ownership.key_regenerated(_hash("a"), _hash("d")))
    asyncio.run(proxy.ownership.prune())
    assert proxy.queued == []


def test_a_caller_with_no_identity_owns_nothing() -> None:
    proxy: Final = _Proxy()
    _reply(proxy, UserAPIKeyAuth())
    assert proxy.table.rows == {}


@pytest.mark.parametrize("as_caller", (_custom_auth, UserAPIKeyAuth), ids=("custom-auth", "no-master-key"))
@pytest.mark.parametrize("new_key", (lambda: secrets.token_hex(32), lambda: f"custom-{secrets.token_hex(8)}"))
def test_a_key_the_proxy_did_not_hash_is_stored_and_logged_only_as_a_hash(
    new_key: Callable[[], str], as_caller: Callable[..., UserAPIKeyAuth], caplog: pytest.LogCaptureFixture
) -> None:
    proxy: Final = _Proxy()
    creator, reader = new_key(), new_key()
    _reply(proxy, as_caller(api_key=creator))
    _use(proxy, as_caller(api_key=creator))
    assert _warnings(caplog) == ()
    _use(proxy, as_caller(api_key=reader))
    assert [row["key_hash"] for row in proxy.table.rows.values()] == [hash_token(creator)]
    assert len(_warnings(caplog)) == 1
    assert reader[:6] not in _warnings(caplog)[0]


@pytest.mark.parametrize("field", ("api_key", "token"))
def test_a_custom_auth_key_beside_its_claims_is_still_hashed(field: str) -> None:
    proxy: Final = _Proxy()
    key: Final = secrets.token_hex(32)
    caller: Final = _custom_auth(**{field: key})
    caller.jwt_claims = {"sub": "alice"}
    _reply(proxy, caller)
    assert key not in repr(proxy.table.rows)


def _auto_registered_for_a_jwt() -> UserAPIKeyAuth:
    caller: Final = UserAPIKeyAuth(api_key=_hash("a"))
    caller.jwt_claims = {"sub": "alice"}
    return caller


@pytest.mark.parametrize(
    "caller",
    (_virtual_key(_hash("a")), _auto_registered_for_a_jwt()),
    ids=("virtual-key", "auto-registered-for-a-jwt"),
)
def test_a_stored_key_is_recorded_under_the_hash_regeneration_moves(caller: UserAPIKeyAuth) -> None:
    proxy: Final = _Proxy()
    _reply(proxy, caller)
    asyncio.run(proxy.ownership.key_regenerated(_hash("a"), _hash("d")))
    assert [row["key_hash"] for row in proxy.table.rows.values()] == [_hash("d")]


def test_two_dashboard_sessions_are_not_teammates(caplog: pytest.LogCaptureFixture) -> None:
    proxy: Final = _Proxy()
    _reply(proxy, UserAPIKeyAuth(api_key=_hash("1"), user_id="alice", team_id="litellm-dashboard"))
    _use(proxy, UserAPIKeyAuth(api_key=_hash("2"), user_id="bob", team_id="litellm-dashboard"))
    assert len(_warnings(caplog)) == 1


def test_a_user_id_taken_from_a_request_header_does_not_make_the_caller_the_owner(
    caplog: pytest.LogCaptureFixture,
) -> None:
    proxy: Final = _Proxy()
    _reply(proxy, ALICE)
    service: Final = _virtual_key(_hash("e"))
    service.apply_user_attribution("alice")
    _use(proxy, service)
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize(
    "path",
    (
        "/v1/messages/batches/%30" + JOB_ID[1:],
        f"/v1/messages/batches//{JOB_ID}/",
        f"/v1/messages/batches/other/%2e%2e/{JOB_ID}",
    ),
)
def test_a_respelled_path_still_finds_the_job(path: str, caplog: pytest.LogCaptureFixture) -> None:
    proxy: Final = _Proxy()
    _reply(proxy, ALICE)
    _use(proxy, BOB, path)
    assert len(_warnings(caplog)) == 1


def test_polling_reads_and_logs_once_per_caller_until_the_check_expires(caplog: pytest.LogCaptureFixture) -> None:
    proxy: Final = _Proxy()
    _reply(proxy, ALICE)
    for _ in range(5):
        _use(proxy, BOB)
    assert (proxy.table.reads, len(_warnings(caplog))) == (1, 1)
    proxy.now = 601.0
    _use(proxy, BOB)
    assert (proxy.table.reads, len(_warnings(caplog))) == (2, 2)


def test_a_failed_read_is_silent_and_the_next_use_reads_again(caplog: pytest.LogCaptureFixture) -> None:
    proxy: Final = _Proxy()
    _reply(proxy, ALICE)
    proxy.table.failures = 1
    _use(proxy, BOB)
    assert _warnings(caplog) == ()
    _use(proxy, BOB)
    assert len(_warnings(caplog)) == 1


def test_a_record_is_retried_and_a_lasting_failure_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    proxy: Final = _Proxy()
    proxy.table.failures = 2
    _reply(proxy, ALICE)
    assert (len(proxy.table.rows), len(proxy.slept)) == (1, 2)

    down: Final = _Proxy()
    down.table.failures = 100
    caplog.clear()
    _reply(down, ALICE)
    warnings: Final = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert (down.table.rows, len(warnings)) == ({}, 1)
    assert JOB_ID not in warnings[0]


def test_a_regenerated_key_keeps_its_jobs(caplog: pytest.LogCaptureFixture) -> None:
    proxy: Final = _Proxy()
    _reply(proxy, _virtual_key(_hash("a")))
    _reply(proxy, BOB, object_id="another-callers-job-id")
    asyncio.run(proxy.ownership.key_regenerated(_hash("a"), _hash("d")))
    _use(proxy, _virtual_key(_hash("d")))
    assert _warnings(caplog) == ()
    assert [row["key_hash"] for row in proxy.table.rows.values()] == [_hash("d"), _hash("b")]


def test_a_rotated_key_in_its_grace_period_is_the_new_key(caplog: pytest.LogCaptureFixture) -> None:
    proxy: Final = _Proxy()
    presented_old_key: Final = _virtual_key(_hash("a"))
    presented_old_key.token = _hash("d")
    _reply(proxy, presented_old_key)
    _use(proxy, _virtual_key(_hash("d")))
    assert _warnings(caplog) == ()


def test_a_database_failure_never_reaches_key_regeneration_or_the_prune_loop() -> None:
    proxy: Final = _Proxy()
    proxy.table.failures = 2
    asyncio.run(proxy.ownership.key_regenerated(_hash("a"), _hash("d")))
    asyncio.run(proxy.ownership.prune())
    assert proxy.table.failures == 0


def test_prune_deletes_only_rows_past_the_retention() -> None:
    proxy: Final = _Proxy()
    _reply(proxy, object_id="old-job")
    _reply(proxy, object_id="new-job")
    now: Final = datetime.now(timezone.utc)
    proxy.table.rows = {
        key: {**row, "created_at": now - timedelta(days=31 if row["object_id"] == "old-job" else 29)}
        for key, row in proxy.table.rows.items()
    }
    asyncio.run(proxy.ownership.prune())
    assert [row["object_id"] for row in proxy.table.rows.values()] == ["new-job"]


def test_a_long_prune_finishes_while_a_long_key_move_is_given_up(caplog: pytest.LogCaptureFixture) -> None:
    proxy: Final = _Proxy()
    _reply(proxy)
    proxy.table.rows = {
        key: {**row, "created_at": datetime.now(timezone.utc) - timedelta(days=31)}
        for key, row in proxy.table.rows.items()
    }
    proxy.table.seconds_per_write = 2.3

    async def both() -> None:
        await asyncio.gather(proxy.ownership.prune(), proxy.ownership.key_regenerated(_hash("a"), _hash("d")))

    asyncio.run(both())
    failures: Final = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert proxy.table.rows == {}
    assert len(failures) == 1
    assert "move" in failures[0]
