import asyncio
import time
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import MagicMock

import httpx
import jwt
import pytest
import time_machine
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Request

import litellm
from litellm import Router
from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm_enterprise.enterprise_callbacks.send_emails.smtp_email import SMTPEmailLogger
from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_batch import request_redis_batch_scope
from litellm.caching.redis_cache import RedisCache, RedisCircuitBreakerOpenError
from litellm.llms.custom_httpx.httpx_handler import HTTPHandler
from litellm.models.team import LiteLLM_TeamTableCachedObj, Member
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_JWTAuth, LiteLLM_TeamTable
from litellm.proxy.auth import core
from litellm.proxy.auth import denial as auth_denial
from litellm.proxy.auth import jwt as proxy_jwt
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from litellm.proxy.auth.host.facts import (
    AliasMissing,
    EndUserRow,
    FetchUnreachable,
    FoundTeam,
    RegisteredAgentFacts,
    TeamMissing,
)
from litellm.proxy.auth.host.python import AgentLookup, HttpCall, NoRegisteredAgents, PythonAuthHost, SharedFetches
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.auth.host import identity as auth_identity
from litellm.proxy.hooks.model_max_budget_limiter import (
    PROXY_VirtualKeyModelMaxBudgetLimiter,
    model_budget_spend_cache_key,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters import SpendCounterStore
from litellm.redis.stores.router_cooldowns import RouterCooldownStore
from litellm.router_utils.cooldown_cache import CooldownCache
from litellm.rust_bridge._rust import RustAuth, RustAuthSettings, RustDenial, RustIdentity
from litellm.types.agents import AgentResponse
from litellm.types.integrations.slack_alerting import Litellm_EntityType
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from tests.unit.caching.redis_batch_double import FakeNatives, fake_send
from tests.unit.proxy.auth import test_budget_refusal_alert as refusal_tests
from tests.unit.proxy.rust_auth_stores import FakeTeamStore, RustAuthStores, install_rust_auth_stores
from tests.unit.redis.stores.auth_cache_double import shared_cache
from tests.unit.redis.stores.test_router_cooldowns import FakeCooldowns

JWKS_URL: Final = "https://idp.example/jwks"
JWT_AUTH: Final = LiteLLM_JWTAuth(user_id_jwt_field="sub")
SIGNING_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
ROTATED_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
store: Final = refusal_tests.store


def _request(path: str) -> Request:
    return Request({"type": "http", "method": "POST", "path": path, "headers": [], "query_string": b""})


def _host(
    *,
    route: str = "/chat/completions",
    request_data: dict[str, object] | None = None,  # mutable-ok: the host takes the request body it rewrites
    cache: UserApiKeyCache | None = None,
    jwks_cache: DualCache | None = None,
    jwks_refresh_cache: DualCache | None = None,
    http_handler: HTTPHandler | None = None,
    shared_fetches: SharedFetches | None = None,
    api_key: str | None = None,
    with_request: bool = True,
    agent_lookup: AgentLookup | None = None,
    prisma_client: PrismaClient | None = None,
) -> PythonAuthHost:
    user_api_key_cache: Final = cache or UserApiKeyCache()
    return PythonAuthHost(
        route=route,
        parent_otel_span=None,
        http=HttpCall(
            request=_request(route),
            request_data=request_data or {},
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        if with_request
        else None,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        jwks_cache=jwks_cache or DualCache(),
        jwks_refresh_cache=jwks_refresh_cache or DualCache(),
        proxy_logging_obj=ProxyLogging(user_api_key_cache=user_api_key_cache),
        llm_router=None,
        llm_model_list=None,
        model_max_budget_limiter=PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache()),
        litellm_proxy_admin_name="default_user_id",
        litellm_jwtauth=JWT_AUTH,
        agent_lookup=agent_lookup or NoRegisteredAgents(),
        http_handler=http_handler or HTTPHandler(),
        shared_fetches=shared_fetches or SharedFetches(),
        api_key=api_key,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cached,spent,inference,threshold,soft,owners", [
    (0, 100, True, "100", None, 1),
    (0, 100, True, "50", None, 2),
    (0, 85, True, None, None, 1),
    (0, 79, True, None, None, 0),
    (85, 100, False, None, None, 1),
    (0, 100, True, None, None, 1),
    (60, 60, True, None, 50, 1),
    (85, 85, True, None, 50, 2),
])
async def test_key_budget_dispatch_preserves_spend_and_one_sender_per_email_event(
    store: SpendCounterStore, monkeypatch: pytest.MonkeyPatch, cached: float, spent: float,
    inference: bool, threshold: str | None, soft: float | None, owners: int,
) -> None:
    smtp: Final = MagicMock()
    send_message: Final = smtp.return_value.__enter__.return_value.send_message
    monkeypatch.setattr("smtplib.SMTP", smtp)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SMTP_SENDER_EMAIL", "alerts@example.test")
    monkeypatch.setenv("SMTP_TLS", "False")
    monkeypatch.setattr(litellm, "default_key_max_budget_alert_emails", None)
    store.set_local("spend:key:budget-key", spent)
    host: Final = _host()
    sender: Final = SlackAlerting(alerting=["email"])
    sender.periodic_started = True
    host.proxy_logging_obj.alerting = ["email"]
    host.proxy_logging_obj.slack_alerting_instance = sender
    host.proxy_logging_obj.email_logging_instance = SMTPEmailLogger()
    key: Final = UserAPIKeyAuth(
        token="budget-key", spend=cached, max_budget=100, soft_budget=soft,
        metadata={"max_budget_alert_emails": {threshold: ["configured@example.test"]}} if threshold else {},
    )
    refused: Final = inference and spent >= 100
    with pytest.raises(litellm.BudgetExceededError) if refused else nullcontext():
        await host.key_budgets(key, LiteLLM_UserTable(user_id="owner", user_email="owner@example.test"), inference)
    for coroutine in ("ProxyLogging.budget_alerts", "send_email"):
        await asyncio.gather(*(task for task in asyncio.all_tasks() if task.get_coro().__qualname__ == coroutine))
    messages: Final = send_message.call_args_list
    assert sorted(call.kwargs["to_addrs"] for call in messages) == (
        ["configured@example.test"] * bool(threshold) + ["owner@example.test"] * owners
    )
    bodies: Final = tuple(call.kwargs["msg"].get_payload()[0].get_payload(decode=True).decode() for call in messages)
    assert sum("API requests will be rejected until" in body for body in bodies) == int(refused and threshold != "100")
    expected_spend: Final = f"<b>Current Spend:</b> ${spent if inference else cached}"
    assert all(expected_spend in body for body in bodies if "<b>Current Spend:" in body)
    assert key.spend == cached


@pytest.mark.asyncio
@pytest.mark.parametrize("spent,refused", [(50, False), (110, True)])
async def test_malformed_percentage_alert_config_never_changes_key_admission(
    store: SpendCounterStore, monkeypatch: pytest.MonkeyPatch, spent: float, refused: bool
) -> None:
    monkeypatch.setattr(litellm, "default_key_max_budget_alert_emails", None)
    store.set_local("spend:key:budget-key", spent)
    key: Final = UserAPIKeyAuth(
        token="budget-key", spend=0, max_budget=100, metadata={"max_budget_alert_emails": "ops@example.test"}
    )
    with pytest.raises(litellm.BudgetExceededError) if refused else nullcontext():
        await _host().key_budgets(key, None, True)


@pytest.mark.asyncio
async def test_end_user_row_carries_the_id_it_was_asked_for_not_the_request_bodys() -> None:
    end_user: Final = await _host(request_data={"user": "from-body"}).end_user("from-key")

    assert (end_user.end_user_id, dict(end_user.params)) == ("from-key", {"end_user_id": "from-key"})


@pytest.mark.asyncio
async def test_a_role_change_is_stored_and_the_stored_user_is_cached_and_returned(
    rust_auth_stores: RustAuthStores,
) -> None:
    rust_auth_stores.user.rows["u1"] = {
        "user_id": "u1",
        "user_role": "internal_user",
        "user_email": "stored@example.com",
    }
    cache: Final = UserApiKeyCache()
    stale: Final = LiteLLM_UserTable(user_id="u1", user_role="internal_user", user_email="stale@example.com")

    updated: Final = await _host(cache=cache, prisma_client=MagicMock(spec=PrismaClient)).set_user_role(
        stale, "proxy_admin"
    )

    cached: Final = await cache.async_get_cache(key=AuthObject.user("u1"), model_type=LiteLLM_UserTable)
    assert rust_auth_stores.user.rows["u1"]["user_role"] == "proxy_admin"
    assert (updated.user_role, updated.user_email) == ("proxy_admin", "stored@example.com")
    assert cached == updated


@pytest.mark.asyncio
@pytest.mark.parametrize("user_role", ["proxy_admin", "internal_user"])
async def test_a_session_token_carries_the_email_on_its_user_row(
    rust_auth_stores: RustAuthStores, monkeypatch: pytest.MonkeyPatch, user_role: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-salt-session-email")
    rust_auth_stores.user.rows["u1"] = {"user_id": "u1", "user_role": user_role, "user_email": "stored@example.com"}
    minted: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user_info=LiteLLM_UserTable(user_id="u1", user_role=user_role)
    )

    key: Final = await _host(prisma_client=MagicMock(spec=PrismaClient)).ui_key(minted)

    assert key is not None
    assert (key.user_id, key.user_role, key.user_email) == ("u1", user_role, "stored@example.com")


@pytest.mark.asyncio
async def test_an_end_user_id_is_kept_when_no_database_can_validate_it() -> None:
    assert await _host().validated_end_user_id("from-body") == "from-body"


@pytest.mark.asyncio
async def test_without_an_end_user_no_limits_are_stamped() -> None:
    end_user: Final = await _host().end_user(None)

    assert (end_user.end_user_id, end_user.end_user, dict(end_user.params)) == (None, None, {})


@pytest.mark.asyncio
async def test_newer_cached_team_values_replace_the_keys_copy() -> None:
    key: Final = UserAPIKeyAuth(token="hashed", team_id="t", team_models=["old"], team_max_budget=1.0)
    team: Final = LiteLLM_TeamTableCachedObj(team_id="t", models=["new"], max_budget=5.0)

    token: Final = await _host().with_team(key, team)

    assert (token.token, token.team_id, token.team_models, token.team_max_budget) == ("hashed", "t", ["new"], 5.0)


def _host_whose_team_read_fails(monkeypatch: pytest.MonkeyPatch, error: Exception) -> PythonAuthHost:
    install_rust_auth_stores(monkeypatch, RustAuthStores(team=FakeTeamStore(rows={"team-a": error})))
    return replace(_host(), prisma_client=SimpleNamespace())  # pyright: ignore[reportArgumentType]  # the team read goes through the repository


@pytest.mark.asyncio
async def test_a_team_read_the_database_cannot_serve_raises_the_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outage: Final = httpx.ConnectError("connection refused")

    with pytest.raises(httpx.ConnectError) as raised:
        await _host_whose_team_read_fails(monkeypatch, outage).team("team-a", upsert=False)

    assert raised.value is outage


@pytest.mark.asyncio
async def test_a_team_read_that_fails_for_another_reason_reads_as_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    read: Final = await _host_whose_team_read_fails(monkeypatch, ValueError("row does not validate")).team(
        "team-a", upsert=False
    )

    assert read is TeamMissing.UNREADABLE


@pytest.mark.asyncio
async def test_object_permission_is_not_read_without_a_database() -> None:
    assert await _host().object_permission("op-1") is None


class _Jwks:
    """Serves the signing key's JWKS and counts fetches. A fetch suspends once like a real request, so
    concurrent callers interleave."""

    def __init__(self, status: int = 200) -> None:
        self.fetches = 0
        self.status: Final = status

    async def get(self, url: str, params: object = None, headers: object = None) -> httpx.Response:
        self.fetches += 1
        await asyncio.sleep(0)
        key: Final = jwt.algorithms.RSAAlgorithm.to_jwk(SIGNING_KEY.public_key(), as_dict=True)
        return httpx.Response(self.status, json={"keys": [{**key, "kid": "k1"}]}, request=httpx.Request("GET", url))


def _token(claims: dict[str, object]) -> str:
    return jwt.encode({"exp": int(time.time()) + 600, **claims}, SIGNING_KEY, algorithm="RS256", headers={"kid": "k1"})


async def _authorize(
    token: str,
    route: str,
    cache: UserApiKeyCache,
    jwks: _Jwks,
    shared_fetches: SharedFetches | None = None,
    jwks_cache: DualCache | None = None,
    jwks_refresh_cache: DualCache | None = None,
):
    settings: Final = RustAuthSettings(
        {"enable_jwt_auth": True},
        JWT_AUTH,
        core.HostFacts(master_key=None, premium=True, has_db=False),
    )
    host: Final = _host(
        route=route,
        cache=cache,
        jwks_cache=jwks_cache,
        jwks_refresh_cache=jwks_refresh_cache,
        http_handler=jwks,  # pyright: ignore[reportArgumentType]  # serves only the GET the host makes
        shared_fetches=shared_fetches,
        api_key=token,
        with_request=False,
    )
    return await core.drive(
        RustAuth.authorize_jwt(core.request(token, route, "POST"), settings, provisioning=True), host
    )


@pytest.fixture(autouse=True)
def _jwks_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", JWKS_URL)


@pytest.mark.asyncio
async def test_admin_scope_authorizes_a_proxy_admin_from_the_fetched_jwks() -> None:
    jwks: Final = _Jwks()

    outcome: Final = await _authorize(
        _token({"sub": "admin-1", "scope": "litellm_proxy_admin"}), "/key/generate", UserApiKeyCache(), jwks
    )

    assert not outcome.is_denied
    identity: Final = outcome.identity
    assert isinstance(identity, RustIdentity.Jwt)
    assert identity.is_proxy_admin is True
    assert proxy_jwt.auth_from_result(proxy_jwt.jwt_result(identity, None)).user_role == LitellmUserRoles.PROXY_ADMIN
    assert jwks.fetches == 1


@pytest.mark.asyncio
async def test_a_cached_jwks_is_not_fetched_again() -> None:
    jwks: Final = _Jwks()
    cache: Final = UserApiKeyCache()
    jwks_cache: Final = DualCache()
    token: Final = _token({"sub": "admin-1", "scope": "litellm_proxy_admin"})

    _ = await _authorize(token, "/key/generate", cache, jwks, jwks_cache=jwks_cache)
    _ = await _authorize(token, "/key/generate", cache, jwks, jwks_cache=jwks_cache)

    assert jwks.fetches == 1


@pytest.mark.asyncio
async def test_a_document_rewritten_to_replace_its_ttl_outlives_the_first_writes_expiry() -> None:
    host: Final = _host(jwks_cache=DualCache(in_memory_cache=InMemoryCache()))
    with time_machine.travel(0, tick=False) as traveller:
        await host.cache_document("marker", 0, 16, replace_ttl=False)
        traveller.shift(10)
        await host.cache_document("marker", 10, 16, replace_ttl=True)
        traveller.shift(10)

        assert await host.cached_document("marker", shared=False) == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("state_key", ["litellm_jwks_refreshing_jwks", "litellm_jwks_refused_jwks"])
async def test_a_refresh_marker_or_refusal_written_beside_a_full_jwks_cache_never_evicts_the_stale_copy(
    state_key: str,
) -> None:
    host: Final = _host(jwks_cache=DualCache(in_memory_cache=InMemoryCache(max_size_in_memory=2)))
    await host.cache_document("litellm_stale_jwks", [{"kid": "k"}], 60, replace_ttl=False)
    await host.cache_document("litellm_stale_written_at_jwks", 1.0, 60, replace_ttl=False)

    await host.cache_document(state_key, True, 10, replace_ttl=False)

    assert (
        await host.cached_document("litellm_stale_jwks", shared=False),
        await host.cached_document("litellm_stale_written_at_jwks", shared=False),
        await host.cached_document(state_key, shared=False),
    ) == ([{"kid": "k"}], 1.0, True)


class _SharedRedis(RedisCache):
    """The Redis every worker of a test writes to and reads from."""

    def __init__(self) -> None:
        self.held: dict[str, object] = {}  # mutable-ok: the shared store the workers write through

    async def async_set_cache(self, key: str | None, value: object, **kwargs: object) -> None:
        self.held[str(key)] = value

    async def async_get_cache(  # pyright: ignore[reportIncompatibleMethodOverride]  # a dict stands in for the server
        self, key: str, parent_otel_span: object = None, **kwargs: object
    ) -> object:
        return self.held.get(key)


@pytest.mark.asyncio
async def test_a_shared_document_read_returns_another_workers_newer_write_and_falls_back_to_its_own() -> None:
    redis: Final = _SharedRedis()
    worker: Final = _host(jwks_cache=DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis))
    other_worker: Final = _host(jwks_cache=DualCache(in_memory_cache=InMemoryCache(), redis_cache=redis))
    await worker.cache_document("refused", 1.0, 600, replace_ttl=True)
    await other_worker.cache_document("refused", 2.0, 600, replace_ttl=True)

    own: Final = await worker.cached_document("refused", shared=False)
    newest: Final = await worker.cached_document("refused", shared=True)
    redis.held.clear()
    after_redis_lost_it: Final = await worker.cached_document("refused", shared=True)

    assert (own, newest, after_redis_lost_it) == (1.0, 2.0, 1.0)


class _TrippedRedis(_SharedRedis):
    async def async_get_cache(self, key: str, parent_otel_span: object = None, **kwargs: object) -> object:
        raise RedisCircuitBreakerOpenError("Redis circuit breaker is open")


@pytest.mark.asyncio
async def test_a_shared_document_read_answers_from_the_workers_own_copy_while_the_redis_breaker_is_open() -> None:
    worker: Final = _host(jwks_cache=DualCache(in_memory_cache=InMemoryCache(), redis_cache=_TrippedRedis()))
    await worker.cache_document("refused", 1.0, 600, replace_ttl=True)

    assert await worker.cached_document("refused", shared=True) == 1.0


_KEYS_KEY: Final = f"litellm_jwt_auth_keys_{JWKS_URL}"
_STALE_KEY: Final = f"litellm_stale_{_KEYS_KEY}"
_STALE_WRITTEN_AT_KEY: Final = f"litellm_stale_written_at_{_KEYS_KEY}"
_UNREACHABLE_KEY: Final = f"litellm_jwks_unreachable_{_KEYS_KEY}"


@dataclass(frozen=True, slots=True)
class _Hold:
    """Stops one Redis reply on its way to a worker, before or after Redis runs the command."""

    key: str
    after_redis_ran_it: bool
    reached: asyncio.Event = field(default_factory=asyncio.Event)
    released: asyncio.Event = field(default_factory=asyncio.Event)

    async def wait(self) -> None:
        self.reached.set()
        await self.released.wait()


class _WorkersRedis(_SharedRedis):
    """One worker's connection to the shared Redis, which can hold a reply back or stop answering."""

    def __init__(self, server: _SharedRedis) -> None:
        self.held = server.held
        self.hold: _Hold | None = None
        self.write_hold: _Hold | None = None
        self.answers = True

    async def async_set_cache(self, key: str | None, value: object, **kwargs: object) -> None:
        await super().async_set_cache(key, value, **kwargs)
        if self.write_hold is not None and self.write_hold.key == key:
            await self.write_hold.wait()

    async def async_get_cache(self, key: str, parent_otel_span: object = None, **kwargs: object) -> object:
        if not self.answers:
            raise RedisCircuitBreakerOpenError("Redis circuit breaker is open")
        hold: Final = self.hold if self.hold is not None and self.hold.key == key else None
        if hold is None:
            return self.held.get(key)
        self.hold = None
        if not hold.after_redis_ran_it:
            await hold.wait()
            return self.held.get(key)
        value: Final = self.held.get(key)
        await hold.wait()
        return value


class _RotatingIdp:
    """Serves the JWKS of one signing key at a time, or a failure status, once `answering` is set."""

    def __init__(self) -> None:
        self.kid = "old"
        self.status = 200
        self.asked: Final = asyncio.Event()
        self.answering: Final = asyncio.Event()
        self.answering.set()

    async def get(self, url: str, params: object = None, headers: object = None) -> httpx.Response:
        self.asked.set()
        await self.answering.wait()
        public_key: Final = _KEYS_BY_KID[self.kid].public_key()
        jwk: Final = {**jwt.algorithms.RSAAlgorithm.to_jwk(public_key, as_dict=True), "kid": self.kid}
        return httpx.Response(self.status, json={"keys": [jwk]}, request=httpx.Request("GET", url))


_KEYS_BY_KID: Final = {"old": SIGNING_KEY, "new": ROTATED_KEY}
_EXPIRES_IN_2100: Final = 4_102_444_800


class _Worker:
    """A proxy worker with its own memory, on the Redis and the IdP it shares with its peers."""

    def __init__(self, server: _SharedRedis, idp: _RotatingIdp) -> None:
        self.redis: Final = _WorkersRedis(server)
        self.idp: Final = idp
        self.documents: Final = DualCache(in_memory_cache=InMemoryCache(), redis_cache=self.redis)
        self.refresh_state: Final = DualCache(in_memory_cache=InMemoryCache(), redis_cache=self.redis)
        self.fetches: Final = SharedFetches()

    async def accepts(self, kid: str) -> bool:
        claims: Final = {"exp": _EXPIRES_IN_2100, "sub": "admin-1", "scope": "litellm_proxy_admin"}
        outcome: Final = await _authorize(
            jwt.encode(claims, _KEYS_BY_KID[kid], algorithm="RS256", headers={"kid": kid}),
            "/key/generate",
            UserApiKeyCache(),
            self.idp,  # pyright: ignore[reportArgumentType]  # serves only the GET the host makes
            self.fetches,
            self.documents,
            self.refresh_state,
        )
        return not outcome.is_denied


def _expire(key: str, *workers: _Worker) -> None:
    for worker in workers:
        worker.redis.held.pop(key, None)
        worker.documents.in_memory_cache.delete_cache(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("held_key", [_STALE_KEY, _STALE_WRITTEN_AT_KEY], ids=["keys", "copy_time"])
@pytest.mark.parametrize("after_redis_ran_it", [True, False], ids=["reply_late", "request_late"])
@pytest.mark.parametrize("refresh_ended", [True, False], ids=["after_the_refresh", "between_its_two_writes"])
@pytest.mark.parametrize(
    ("refreshed_by_itself", "redis_answers_in_the_outage"),
    [(True, True), (True, False), (False, True)],
    ids=["own_refresh", "own_refresh_then_redis_down", "peer_refresh"],
)
async def test_a_stale_copy_read_that_overlaps_a_rotating_refresh_never_brings_the_removed_key_back(
    held_key: str,
    after_redis_ran_it: bool,
    refresh_ended: bool,
    refreshed_by_itself: bool,
    redis_answers_in_the_outage: bool,
) -> None:
    server: Final = _SharedRedis()
    idp: Final = _RotatingIdp()
    peer: Final = _Worker(server, idp)
    worker: Final = _Worker(server, idp)
    assert await peer.accepts("old")
    _expire(_KEYS_KEY, peer, worker)

    idp.kid = "new"
    idp.asked.clear()
    idp.answering.clear()
    refresher: Final = worker if refreshed_by_itself else peer
    first_write: Final = _Hold(_STALE_KEY, after_redis_ran_it=True)
    refresher.redis.write_hold = first_write
    refresh: Final = asyncio.create_task(refresher.accepts("new"))
    await idp.asked.wait()
    hold: Final = _Hold(held_key, after_redis_ran_it)
    worker.redis.hold = hold
    overlapping: Final = asyncio.create_task(worker.accepts("old"))
    await hold.reached.wait()
    idp.answering.set()
    await first_write.reached.wait()
    if refresh_ended:
        first_write.released.set()
        assert await refresh
    hold.released.set()
    _ = await overlapping
    first_write.released.set()
    assert await refresh

    _expire(_KEYS_KEY, peer, worker)
    idp.status = 503
    worker.redis.answers = redis_answers_in_the_outage

    assert (await worker.accepts("new"), await worker.accepts("old")) == (True, False)


async def _worker_serving_a_copy_it_read_from_redis(idp: _RotatingIdp) -> _Worker:
    server: Final = _SharedRedis()
    peer: Final = _Worker(server, idp)
    worker: Final = _Worker(server, idp)
    assert await peer.accepts("old")
    _expire(_KEYS_KEY, peer, worker)
    idp.status = 503
    assert await worker.accepts("old")
    worker.redis.answers = False
    return worker


@pytest.mark.asyncio
async def test_an_outage_still_serves_the_copy_a_worker_read_from_redis_once_redis_stops_answering() -> None:
    worker: Final = await _worker_serving_a_copy_it_read_from_redis(_RotatingIdp())

    assert await worker.accepts("old")


@pytest.mark.asyncio
async def test_a_workers_own_refresh_replaces_the_copy_it_read_from_redis_once_redis_stops_answering() -> None:
    idp: Final = _RotatingIdp()
    worker: Final = await _worker_serving_a_copy_it_read_from_redis(idp)
    _expire(_UNREACHABLE_KEY, worker)
    idp.kid = "new"
    idp.status = 200
    assert await worker.accepts("new")

    _expire(_KEYS_KEY, worker)
    idp.status = 503

    assert (await worker.accepts("new"), await worker.accepts("old")) == (True, False)


@pytest.mark.asyncio
async def test_a_refusal_ends_the_grace_of_a_copy_read_from_redis_once_redis_stops_answering() -> None:
    idp: Final = _RotatingIdp()
    worker: Final = await _worker_serving_a_copy_it_read_from_redis(idp)
    _expire(_UNREACHABLE_KEY, worker)
    idp.status = 404
    with pytest.raises(Exception, match="returned status 404"):
        _ = await worker.accepts("old")

    idp.asked.clear()
    idp.answering.clear()
    refresh: Final = asyncio.create_task(worker.accepts("old"))
    await idp.asked.wait()
    during_refresh: Final = asyncio.create_task(worker.accepts("old"))
    idp.answering.set()

    outcomes: Final = await asyncio.gather(refresh, during_refresh, return_exceptions=True)
    assert all("returned status 404" in str(outcome) for outcome in outcomes)


@pytest.mark.asyncio
async def test_concurrent_requests_share_one_jwks_fetch() -> None:
    jwks: Final = _Jwks()
    cache: Final = UserApiKeyCache()
    shared_fetches: Final = SharedFetches()
    token: Final = _token({"sub": "admin-1", "scope": "litellm_proxy_admin"})

    outcomes: Final = await asyncio.gather(
        _authorize(token, "/key/generate", cache, jwks, shared_fetches),
        _authorize(token, "/key/generate", cache, jwks, shared_fetches),
    )

    assert not any(outcome.is_denied for outcome in outcomes)
    assert jwks.fetches == 1


@pytest.mark.asyncio
async def test_concurrent_requests_share_a_failed_jwks_fetch_and_the_next_one_fetches_again() -> None:
    jwks: Final = _Jwks(status=404)
    cache: Final = UserApiKeyCache()
    shared_fetches: Final = SharedFetches()
    token: Final = _token({"sub": "admin-1", "scope": "litellm_proxy_admin"})

    failures: Final = await asyncio.gather(
        _authorize(token, "/key/generate", cache, jwks, shared_fetches),
        _authorize(token, "/key/generate", cache, jwks, shared_fetches),
        return_exceptions=True,
    )

    assert all(
        str(failure).startswith(f"JWT Auth: JWKS endpoint {JWKS_URL} returned status 404") for failure in failures
    )
    assert jwks.fetches == 1
    with pytest.raises(Exception, match="returned status 404"):
        _ = await _authorize(token, "/key/generate", cache, jwks, shared_fetches)
    assert jwks.fetches == 2


@pytest.mark.asyncio
async def test_a_jwks_5xx_with_nothing_cached_is_a_503_naming_the_status_and_is_fetched_once() -> None:
    jwks: Final = _Jwks(status=503)
    cache: Final = UserApiKeyCache()
    jwks_cache: Final = DualCache()
    token: Final = _token({"sub": "admin-1", "scope": "litellm_proxy_admin"})

    outcomes: Final = (
        await _authorize(token, "/key/generate", cache, jwks, jwks_cache=jwks_cache),
        await _authorize(token, "/key/generate", cache, jwks, jwks_cache=jwks_cache),
    )

    reason: Final = f"Error: JWT Auth: JWKS endpoint {JWKS_URL} returned status 503"
    assert [
        (denial.status, denial.message.endswith(reason))
        for outcome in outcomes
        if isinstance(denial := outcome.denial, RustDenial.Proxy)
    ] == [(503, True), (503, True)]
    assert jwks.fetches == 1


class _ParkedFetch:
    """A fetch that waits to be released and counts its calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.release: Final = asyncio.Event()

    async def __call__(self, url: str) -> object:
        self.calls += 1
        _ = await self.release.wait()
        return {"keys": []}


@pytest.mark.asyncio
async def test_a_caller_sharing_a_cancelled_fetch_takes_it_over() -> None:
    shared_fetches: Final = SharedFetches()
    fetch: Final = _ParkedFetch()
    first: Final = asyncio.create_task(shared_fetches.fetch(JWKS_URL, fetch))
    second: Final = asyncio.create_task(shared_fetches.fetch(JWKS_URL, fetch))
    await asyncio.sleep(0)

    _ = first.cancel()
    fetch.release.set()

    assert await asyncio.wait_for(second, timeout=1) == {"keys": []}
    assert first.cancelled()
    assert fetch.calls == 2


@pytest.mark.asyncio
async def test_a_user_token_takes_its_role_from_the_user_row_the_core_returns() -> None:
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("user-1"),
        value=LiteLLM_UserTable(user_id="user-1", user_role="internal_user_viewer"),
        model_type=LiteLLM_UserTable,
    )
    jwt_token: Final = _token({"sub": "user-1"})

    outcome: Final = await _authorize(jwt_token, "/chat/completions", cache, _Jwks())

    identity: Final = outcome.identity
    assert isinstance(identity, RustIdentity.Jwt)
    assert (identity.is_proxy_admin, identity.user_id) == (False, "user-1")
    assert identity.user is not None and identity.user.user_id == "user-1"
    result: Final = proxy_jwt.jwt_result(identity, jwt_token)
    assert result["token"] == jwt_token
    assert proxy_jwt.auth_from_result(result).user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY


@pytest.mark.asyncio
async def test_a_token_signed_by_another_key_is_denied_with_the_proxy_message() -> None:
    other: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged: Final = jwt.encode(
        {"sub": "admin-1", "scope": "litellm_proxy_admin", "exp": int(time.time()) + 600},
        other,
        algorithm="RS256",
        headers={"kid": "k1"},
    )

    outcome: Final = await _authorize(forged, "/key/generate", UserApiKeyCache(), _Jwks())

    assert outcome.is_denied
    with pytest.raises(Exception, match="Validation fails"):
        auth_denial.raise_denial(outcome)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "error_class", "message"),
    [
        ({"kid": "rotated-away"}, auth_denial.NoMatchingJWTPublicKeyError, "kid=rotated-away"),
        (
            {"kid": "k1", "typ": "oauth-id-jag+jwt"},
            auth_denial.IdJagIsNotABearerTokenError,
            "an ID-JAG is an authorization grant, not a bearer token",
        ),
    ],
    ids=["unknown_kid", "id_jag_as_bearer"],
)
async def test_a_refused_jwt_is_raised_as_the_error_class_its_failure_row_records(
    headers: dict[str, str], error_class: type[Exception], message: str
) -> None:
    token: Final = jwt.encode({"sub": "admin-1"}, SIGNING_KEY, algorithm="RS256", headers=headers)

    outcome: Final = await _authorize(token, "/key/generate", UserApiKeyCache(), _Jwks())

    assert outcome.denial is not None
    error: Final = auth_denial.denial_error(outcome.denial)
    assert type(error) is error_class
    assert message in str(error)


class _ScriptedHttp:
    """Answers each GET with the next scripted reply, raising it when it is an exception, and records the
    headers it was sent."""

    def __init__(self, *replies: httpx.Response | Exception) -> None:
        self.replies: Final = list(replies)  # mutable-ok: consumed one reply per GET
        self.headers: Final[list[object]] = []  # mutable-ok: records each GET's headers

    async def get(self, url: str, params: object = None, headers: object = None) -> httpx.Response:
        self.headers.append(headers)
        reply: Final = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _reply(status: int, url: str, *, json: object = None, text: str | None = None) -> httpx.Response:
    request: Final = httpx.Request("GET", url)
    if text is not None:
        return httpx.Response(status, text=text, request=request)
    return httpx.Response(status, json=json, request=request)


def _scripted_host(http: _ScriptedHttp) -> PythonAuthHost:
    return _host(http_handler=http)  # pyright: ignore[reportArgumentType]  # serves only the GETs the host makes


@pytest.mark.asyncio
async def test_a_jwks_fetch_retries_transport_errors_until_one_answers() -> None:
    http: Final = _ScriptedHttp(
        httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), _reply(200, JWKS_URL, json={"keys": []})
    )

    assert await _scripted_host(http).fetch_json(JWKS_URL) == {"keys": []}
    assert http.replies == []


@pytest.mark.asyncio
async def test_a_jwks_fetch_that_never_connects_reads_as_no_document() -> None:
    http: Final = _ScriptedHttp(httpx.ConnectError("1"), httpx.ConnectError("2"), httpx.ConnectError("3"))

    assert await _scripted_host(http).fetch_json(JWKS_URL) is None
    assert http.replies == []


DISCOVERY_URL: Final = "https://idp.example/.well-known/openid-configuration"


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [JWKS_URL, DISCOVERY_URL], ids=["jwks", "discovery"])
@pytest.mark.parametrize("status", [500, 503, 429])
async def test_a_jwt_endpoint_answering_5xx_or_429_is_unreachable_with_its_status_and_is_not_retried(
    url: str, status: int
) -> None:
    http: Final = _ScriptedHttp(_reply(status, url, text="down"), _reply(200, url, json={"keys": []}))

    assert await _scripted_host(http).fetch_json(url) == FetchUnreachable(status=status)
    assert len(http.replies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "reply", "message"),
    [
        (
            DISCOVERY_URL,
            _reply(404, DISCOVERY_URL, text="gone"),
            f"JWT Auth: OIDC discovery endpoint {DISCOVERY_URL} returned status 404: gone",
        ),
        (JWKS_URL, _reply(404, JWKS_URL, text="gone"), f"JWT Auth: JWKS endpoint {JWKS_URL} returned status 404: gone"),
        (DISCOVERY_URL, _reply(200, DISCOVERY_URL, text="<html>"), "Failed to parse OIDC discovery document"),
        (JWKS_URL, _reply(200, JWKS_URL, text="<html>"), "Error parsing response"),
    ],
    ids=["discovery-status", "jwks-status", "discovery-not-json", "jwks-not-json"],
)
async def test_an_unusable_jwt_endpoint_reply_names_the_endpoint(url: str, reply: httpx.Response, message: str) -> None:
    with pytest.raises(Exception, match=message):
        _ = await _scripted_host(_ScriptedHttp(reply)).fetch_json(url)


USERINFO_URL: Final = "https://idp.example/userinfo"


@pytest.mark.asyncio
async def test_userinfo_is_fetched_with_the_callers_token() -> None:
    http: Final = _ScriptedHttp(_reply(200, USERINFO_URL, json={"sub": "user-1"}))

    assert await _scripted_host(http).fetch_userinfo(USERINFO_URL, "opaque-token") == {"sub": "user-1"}
    assert http.headers == [{"Authorization": "Bearer opaque-token", "Accept": "application/json"}]


@pytest.mark.asyncio
async def test_a_refused_userinfo_call_fails_with_the_endpoints_status() -> None:
    http: Final = _ScriptedHttp(_reply(401, USERINFO_URL, text="bad token"))

    with pytest.raises(Exception, match="Failed to fetch OIDC UserInfo: OIDC UserInfo endpoint returned status 401"):
        _ = await _scripted_host(http).fetch_userinfo(USERINFO_URL, "opaque-token")


@pytest.mark.asyncio
async def test_a_team_alias_cannot_be_resolved_without_a_database() -> None:
    assert await _host().team_by_alias("platform") == AliasMissing.NO_DB


@pytest.mark.asyncio
@pytest.mark.parametrize("by_alias", [False, True], ids=["team-id", "team-alias"])
async def test_jwt_projects_only_the_effective_member_from_the_team_it_read(by_alias: bool) -> None:
    cache: Final = UserApiKeyCache()
    key: Final = AuthObject.team_alias("platform") if by_alias else AuthObject.team("team-a")
    caller: Final = Member(user_id="canonical-user", role="admin")
    roster: Final = [Member(user_id="claim-subject", role="user"), caller]
    team: Final = LiteLLM_TeamTableCachedObj(team_id="team-a", team_alias="platform", members_with_roles=roster)
    await cache.async_set_cache(key, team, model_type=LiteLLM_TeamTableCachedObj)
    host: Final = _host(cache=cache, prisma_client=MagicMock(spec=PrismaClient))

    result: Final = await host.team_by_alias("platform") if by_alias else await host.team("team-a", upsert=False)
    assert isinstance(result, FoundTeam)
    assert (result.row.members_with_roles, result.facts.members) == ([], ())
    assert result.facts.roster is not None
    cache.delete_local(key.key)
    replacement: Final = team.model_copy(update={"members_with_roles": roster[:1]})
    await cache.async_set_cache(key, replacement, model_type=LiteLLM_TeamTableCachedObj)

    first: Final = await host.bind_team_member(result.row, result.facts.roster, "canonical-user")
    assert (first.row.members_with_roles, first.facts.members) == ([caller], ("canonical-user",))
    first.row.members_with_roles[0].role = "user"
    second: Final = await host.bind_team_member(result.row, result.facts.roster, "canonical-user")
    missing: Final = await host.bind_team_member(result.row, result.facts.roster, "nonmember")
    assert second.row.members_with_roles == [caller]
    assert missing.facts.members == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "allowed"), [("gpt-4o", True), ("claude-opus", False)])
async def test_team_model_access_follows_the_teams_model_list(model: str, allowed: bool) -> None:
    team: Final = LiteLLM_TeamTable(team_id="t", models=["gpt-4o"])

    assert await _host().team_model_access(team, model) is allowed


class _OneAgent:
    def __init__(self, agent: AgentResponse) -> None:
        self.agent: Final = agent

    def get_agent_by_id(self, agent_id: str) -> AgentResponse | None:
        return None

    def get_agent_by_name(self, agent_name: str) -> AgentResponse | None:
        return self.agent if agent_name == self.agent.agent_name else None


@pytest.mark.asyncio
async def test_a_registered_agent_is_found_by_name_when_no_id_matches() -> None:
    agent: Final = AgentResponse(agent_id="a-1", agent_name="billing-bot", agent_card_params={}, identity_managed=True)
    host: Final = _host(agent_lookup=_OneAgent(agent))

    assert await host.registered_agent("billing-bot") == RegisteredAgentFacts(
        agent_id="a-1", identity_managed=True, has_identity=False, has_legacy_identity=False
    )
    assert await host.registered_agent("someone-else") is None
    assert await _host().registered_agent("billing-bot") is None


def _router_recording_cooldown_reads() -> tuple[Router, FakeCooldowns]:
    handle: Final = FakeCooldowns(has_redis=True)
    router: Final = Router(
        model_list=[
            {"model_name": "claude", "litellm_params": {"model": "anthropic/claude-x"}, "model_info": {"id": "dep-a"}},
            {"model_name": "other", "litellm_params": {"model": "anthropic/other"}, "model_info": {"id": "dep-other"}},
        ]
    )
    router.cooldown_cache = CooldownCache(store=RouterCooldownStore(handle), default_cooldown_time=60)
    return router, handle


async def _identity_prefetch(host: PythonAuthHost) -> None:
    await host.prefetch_identity("sk-test", None)


async def _auth_object_prefetch(host: PythonAuthHost) -> None:
    await host.prefetch_auth_objects(
        UserAPIKeyAuth(token="hashed-key", user_id="user-1"), EndUserRow(end_user_id=None, end_user=None, params={})
    )


_PREFETCHES: Final = pytest.mark.parametrize(
    "prefetch", [_identity_prefetch, _auth_object_prefetch], ids=["identity", "auth_objects"]
)


async def _run(prefetch: Callable[[PythonAuthHost], Awaitable[None]], host: PythonAuthHost) -> None:
    with request_redis_batch_scope(native_factory=FakeNatives(), native_send_factory=fake_send):  # pyright: ignore[reportArgumentType]  # test double
        await prefetch(host)


def _declared(handle: FakeCooldowns) -> list[frozenset[str]]:
    return [frozenset(ids) for ids in handle.declared]


@pytest.mark.asyncio
@_PREFETCHES
@pytest.mark.parametrize(
    ("request_data", "reads"),
    [
        pytest.param({"model": "claude"}, [frozenset({"dep-a"})], id="requested_model"),
        pytest.param({}, [frozenset({"dep-a", "dep-other"})], id="no_model"),
        pytest.param({"model": []}, [frozenset({"dep-a", "dep-other"})], id="non_string_model"),
    ],
)
async def test_the_auth_prefetch_reads_the_cooldowns_of_the_deployments_the_requested_model_may_route_to(
    monkeypatch: pytest.MonkeyPatch,
    prefetch: Callable[[PythonAuthHost], Awaitable[None]],
    request_data: dict[str, object],  # mutable-ok: the host takes the request body it rewrites
    reads: list[frozenset[str]],
) -> None:
    router, handle = _router_recording_cooldown_reads()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    cache, _ = shared_cache()

    await _run(prefetch, _host(request_data=request_data, cache=cache))

    assert _declared(handle) == reads


@pytest.mark.asyncio
@_PREFETCHES
async def test_the_auth_prefetch_reads_no_cooldowns_without_a_proxy_router(
    monkeypatch: pytest.MonkeyPatch, prefetch: Callable[[PythonAuthHost], Awaitable[None]]
) -> None:
    captured, handle = _router_recording_cooldown_reads()
    monkeypatch.setattr(proxy_server, "llm_router", None)
    cache, _ = shared_cache()

    await _run(prefetch, replace(_host(request_data={"model": "claude"}, cache=cache), llm_router=captured))

    assert _declared(handle) == []


@pytest.mark.asyncio
@_PREFETCHES
async def test_the_auth_prefetch_reads_from_the_proxy_router_current_when_it_reads_not_the_one_the_host_captured(
    monkeypatch: pytest.MonkeyPatch, prefetch: Callable[[PythonAuthHost], Awaitable[None]]
) -> None:
    captured, captured_handle = _router_recording_cooldown_reads()
    current, current_handle = _router_recording_cooldown_reads()
    monkeypatch.setattr(proxy_server, "llm_router", current)
    cache, _ = shared_cache()

    await _run(prefetch, replace(_host(request_data={"model": "claude"}, cache=cache), llm_router=captured))

    assert (_declared(captured_handle), _declared(current_handle)) == ([], [frozenset({"dep-a"})])


_MODEL_BUDGET: Final = {"gpt-a": {"budget_limit": 1.0, "time_period": "1mo"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("spend", "price", "refused"),
    [(5.0, 1e-6, True), (0.25, 1e-6, False), (5.0, 0.0, False)],
    ids=["over_budget", "within_budget", "over_budget_on_a_free_model"],
)
async def test_a_jwt_user_over_its_model_budget_is_refused_and_one_within_it_carries_the_budget(
    spend: float, price: float, refused: bool
) -> None:
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("u1"),
        value=LiteLLM_UserTable(user_id="u1", user_role="internal_user", model_max_budget=_MODEL_BUDGET),
        model_type=LiteLLM_UserTable,
    )
    limiter: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    await limiter.dual_cache.async_set_cache(
        key=model_budget_spend_cache_key(Litellm_EntityType.USER, "u1", "gpt-a", "1mo"), value=spend, ttl=600
    )
    token: Final = _token({"sub": "u1"})
    host: Final = replace(
        _host(request_data={"model": "gpt-a"}, cache=cache, http_handler=_Jwks(), api_key=token),  # pyright: ignore[reportArgumentType]  # serves only the GET the host makes
        model_max_budget_limiter=limiter,
        llm_router=Router(
            model_list=[
                {
                    "model_name": "gpt-a",
                    "litellm_params": {
                        "model": "openai/gpt-a",
                        "input_cost_per_token": price,
                        "output_cost_per_token": price,
                    },
                }
            ]
        ),
    )
    settings: Final = RustAuthSettings(
        {"enable_jwt_auth": True}, JWT_AUTH, core.HostFacts(master_key=None, premium=True, has_db=True)
    )

    outcome: Final = await core.drive(
        RustAuth.authenticate_jwt(core.request(token, "/chat/completions", "POST", model="gpt-a"), settings), host
    )

    if refused:
        assert isinstance(outcome.denial, RustDenial.BudgetExceeded)
        assert (outcome.denial.entity_type, outcome.denial.entity_id) == ("user", "u1")
        return
    projected: Final = await auth_identity.project(outcome, host)
    assert (projected.user_id, projected.user_model_max_budget) == ("u1", _MODEL_BUDGET)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url_model", "body_model", "expected_denied"),
    [
        ("forbidden-url-model", "allowed-model", True),
        ("allowed-model", "other-body-model", False),
    ],
    ids=["forbidden_url_model_rejected", "allowed_url_model_accepted"],
)
async def test_jwt_core_outcome_checks_dispatched_url_model_against_allowed_models(
    monkeypatch: pytest.MonkeyPatch,
    url_model: str,
    body_model: str,
    expected_denied: bool,
) -> None:
    from types import SimpleNamespace

    from fastapi import Request

    import litellm
    from litellm.proxy.auth.user_api_key_auth import _core_outcome
    from litellm.proxy.proxy_server import chat_completion
    from litellm.rust_bridge._rust import RustPlan

    from litellm.proxy._types import ScopeMapping

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    jwt_auth: Final = LiteLLM_JWTAuth(
        user_id_jwt_field="sub",
        enforce_scope_based_access=True,
        scope_mappings=[ScopeMapping(scope="read", models=["allowed-model"])],
    )
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("u-jwt-url"),
        value=LiteLLM_UserTable(user_id="u-jwt-url", user_role="internal_user"),
        model_type=LiteLLM_UserTable,
    )
    token: Final = _token({"sub": "u-jwt-url", "scope": "read"})
    http_request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": f"/openai/deployments/{url_model}/chat/completions",
            "headers": [],
            "query_string": b"",
            "path_params": {"model": url_model},
            "endpoint": chat_completion,
            "route": SimpleNamespace(param_convertors={"model": object()}),
        }
    )
    host: Final = replace(
        _host(
            request_data={"model": body_model},
            cache=cache,
            prisma_client=MagicMock(spec=PrismaClient),
            http_handler=_Jwks(),  # pyright: ignore[reportArgumentType]  # serves only the GET the host makes
            api_key=token,
        ),
        litellm_jwtauth=jwt_auth,
        llm_router=Router(
            model_list=[
                {"model_name": "allowed-model", "litellm_params": {"model": "openai/gpt-4o-mini"}},
                {"model_name": "forbidden-url-model", "litellm_params": {"model": "openai/gpt-4o"}},
            ]
        ),
    )
    settings: Final = RustAuthSettings(
        {"enable_jwt_auth": True}, jwt_auth, core.HostFacts(master_key=None, premium=True, has_db=True)
    )
    auth_req: Final = core.request(
        token, f"/openai/deployments/{url_model}/chat/completions", "POST", model=body_model
    )
    outcome: Final = await _core_outcome(
        RustPlan.Jwt,
        auth_req,
        token,
        settings,
        host,
        http_request,
        {"model": body_model},
        None,
    )
    if expected_denied:
        assert outcome.denial is not None
    else:
        assert outcome.denial is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("granted_models", "request_data", "expected_denied"),
    [
        (["opus-pinned"], {"model": "opus-latest"}, True),
        (["opus-latest"], {"model": "opus-latest", "user_config": {"model_list": []}}, False),
    ],
    ids=["denies_pinned_only_grant_when_dispatch_uses_url_group", "allows_url_model_with_user_config"],
)
async def test_jwt_core_outcome_checks_unrewritten_url_group_not_shared_latest_target(
    monkeypatch: pytest.MonkeyPatch,
    granted_models: list[str],
    request_data: dict[str, object],
    expected_denied: bool,
) -> None:
    from types import SimpleNamespace

    from fastapi import Request

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy._types import ScopeMapping
    from litellm.proxy.auth.user_api_key_auth import _core_outcome
    from litellm.proxy.common_utils.http_parsing_utils import safe_set_request_parsed_body
    from litellm.rust_bridge._rust import RustPlan

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    router: Final = Router(
        model_list=[
            {"model_name": "opus-latest", "litellm_params": {"model": "openai/gpt-4o"}},
            {"model_name": "opus-pinned", "litellm_params": {"model": "openai/gpt-4o-2024-08-06"}},
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        "litellm.proxy.auth.user_api_key_auth.latest_alias_versioned_models",
        lambda requested, _router, _team_id: ("opus-pinned",) if requested == "opus-latest" else (),
    )
    jwt_auth: Final = LiteLLM_JWTAuth(
        user_id_jwt_field="sub",
        enforce_scope_based_access=True,
        scope_mappings=[ScopeMapping(scope="read", models=granted_models)],
    )
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("u-jwt-latest"),
        value=LiteLLM_UserTable(user_id="u-jwt-latest", user_role="internal_user"),
        model_type=LiteLLM_UserTable,
    )
    token: Final = _token({"sub": "u-jwt-latest", "scope": "read"})
    async def _json_body_receive() -> dict[str, object]:
        return {"type": "http.request", "body": b'{"model":"opus-latest"}', "more_body": False}

    http_request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai/deployments/opus-latest/chat/completions",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "path_params": {"model": "opus-latest"},
            "endpoint": proxy_server.chat_completion,
            "route": SimpleNamespace(param_convertors={"model": object()}),
        },
        receive=_json_body_receive,
    )
    safe_set_request_parsed_body(http_request, dict(request_data))
    host: Final = replace(
        _host(
            request_data=request_data,
            cache=cache,
            prisma_client=MagicMock(spec=PrismaClient),
            http_handler=_Jwks(),  # pyright: ignore[reportArgumentType]  # serves only the GET the host makes
            api_key=token,
        ),
        litellm_jwtauth=jwt_auth,
        llm_router=router,
    )
    settings: Final = RustAuthSettings(
        {"enable_jwt_auth": True}, jwt_auth, core.HostFacts(master_key=None, premium=True, has_db=True)
    )
    auth_req: Final = core.request(
        token, "/openai/deployments/opus-latest/chat/completions", "POST", model="opus-latest"
    )
    outcome: Final = await _core_outcome(
        RustPlan.Jwt,
        auth_req,
        token,
        settings,
        host,
        http_request,
        dict(request_data),
        None,
    )
    assert (outcome.denial is not None) is expected_denied


@pytest.mark.asyncio
async def test_jwt_core_outcome_keeps_rewritten_google_native_latest_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from fastapi import Request

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy._types import ScopeMapping
    from litellm.proxy.auth.user_api_key_auth import _core_outcome
    from litellm.proxy.common_utils.http_parsing_utils import safe_set_request_parsed_body
    from litellm.proxy.google_endpoints.endpoints import google_generate_content
    from litellm.rust_bridge._rust import RustPlan

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    router: Final = Router(
        model_list=[
            {"model_name": "gemini-latest", "litellm_params": {"model": "gemini/gemini-2.5-pro"}},
            {"model_name": "gemini-2.5-pro", "litellm_params": {"model": "gemini/gemini-2.5-pro"}},
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        "litellm.proxy.auth.user_api_key_auth.latest_alias_versioned_models",
        lambda requested, _router, _team_id: ("gemini-2.5-pro",) if requested == "gemini-latest" else (),
    )
    jwt_auth: Final = LiteLLM_JWTAuth(
        user_id_jwt_field="sub",
        enforce_scope_based_access=True,
        scope_mappings=[ScopeMapping(scope="read", models=["gemini-2.5-pro"])],
    )
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("u-jwt-google"),
        value=LiteLLM_UserTable(user_id="u-jwt-google", user_role="internal_user"),
        model_type=LiteLLM_UserTable,
    )
    token: Final = _token({"sub": "u-jwt-google", "scope": "read"})
    async def _empty_json_receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"{}", "more_body": False}

    http_request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/models/gemini-latest:generateContent",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "path_params": {"model_name": "gemini-latest"},
            "endpoint": google_generate_content,
            "route": SimpleNamespace(param_convertors={"model_name": object()}),
        },
        receive=_empty_json_receive,
    )
    safe_set_request_parsed_body(http_request, {})
    host: Final = replace(
        _host(
            request_data={},
            cache=cache,
            prisma_client=MagicMock(spec=PrismaClient),
            http_handler=_Jwks(),  # pyright: ignore[reportArgumentType]  # serves only the GET the host makes
            api_key=token,
        ),
        litellm_jwtauth=jwt_auth,
        llm_router=router,
    )
    settings: Final = RustAuthSettings(
        {"enable_jwt_auth": True}, jwt_auth, core.HostFacts(master_key=None, premium=True, has_db=True)
    )
    auth_req: Final = core.request(
        token, "/models/gemini-latest:generateContent", "POST", model="gemini-latest"
    )
    outcome: Final = await _core_outcome(
        RustPlan.Jwt,
        auth_req,
        token,
        settings,
        host,
        http_request,
        {},
        None,
    )
    assert outcome.denial is None
    assert http_request.path_params["model_name"] == "gemini-2.5-pro"
