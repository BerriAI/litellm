import uuid
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.database import scratch_database
from integration._support.mcp_profile_matrix import (
    ALPHA,
    BRAVO,
    DEFAULT_CREDENTIAL,
    DEFAULT_TENANT,
    SECRET_MARK,
    CallerKind,
    Carriers,
    Credential,
    Entry,
    Kind,
    Observation,
    ProfileFixture,
    ProfilePeer,
    Rig,
    Seen,
    assert_clean,
    build_callers,
    hold_next_call,
    profile_fixture,
    profile_peer,
    register_profiled_server,
    run_entry,
    seeded,
)
from integration._support.oauth_server import AuthorizationServer, oauth_server
from integration._support.process import owned_proxy_process
from integration._support.redis_process import OwnedRedis, owned_redis

from litellm.constants import PROXY_CONFIG_RELOAD_INTERVAL_SECONDS

CONVERGENCE_SECONDS: Final = 2 * PROXY_CONFIG_RELOAD_INTERVAL_SECONDS
OUTAGE_CONVERGENCE_SECONDS: Final = 60
REDIS_SOCKET_TIMEOUT_SECONDS: Final = 2
TOKEN_LIFETIME_SECONDS: Final = 5


@dataclass(frozen=True, slots=True)
class Replicas:
    first: Gateway
    second: Gateway
    redis: OwnedRedis
    issuer: AuthorizationServer
    short_lived_issuer: AuthorizationServer


def _token(grant: str) -> str:
    return f"{SECRET_MARK}-token-{uuid.uuid4().hex}"


@pytest.fixture(scope="module")
def replicas(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Replicas]:
    directory: Final = tmp_path_factory.mktemp("profile-replicas")
    results: Final = directory / "results"
    results.mkdir()
    with (
        pytest.MonkeyPatch.context() as environment,
        gateway_from_environment() as seed,
        owned_redis(directory) as redis,
        scratch_database() as database_url,
        oauth_server(mint=_token) as issuer,
        oauth_server(mint=_token, expires_in=TOKEN_LIFETIME_SECONDS) as short_lived_issuer,
    ):
        environment.setenv("DATABASE_URL", database_url)
        environment.setenv("INTEGRATION_RESULTS_DIR", str(results))
        config: Final = directory / "proxy.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [],
                    "general_settings": {
                        "master_key": seed.key,
                        "store_model_in_db": True,
                        "coordination_redis": {
                            "host": redis.host,
                            "port": redis.port,
                            "socket_timeout": REDIS_SOCKET_TIMEOUT_SECONDS,
                        },
                    },
                }
            )
        )
        shared: Final = {"DATABASE_URL": database_url, "LITELLM_SALT_KEY": "profile-replicas-salt"}
        options: Final = {
            "config": config,
            "remove_environment": ("DATABASE_URL_READ_REPLICA", "LITELLM_LICENSE", "LITELLM_LICENSE_PATH"),
        }
        with (
            owned_proxy_process(seed, directory / "first", shared, **options) as first,
            owned_proxy_process(
                seed, directory / "second", {**shared, "DISABLE_SCHEMA_UPDATE": "true"}, database_setup=(), **options
            ) as second,
        ):
            yield Replicas(first.gateway, second.gateway, redis, issuer, short_lived_issuer)
    for log in results.glob("owned-proxy-*.log"):
        assert_clean(log.read_text(errors="replace"))


@dataclass(frozen=True, slots=True)
class Served:
    server_id: str
    alias: str
    key: str
    peer: ProfilePeer
    alpha: ProfileFixture
    bravo: ProfileFixture

    def with_key(self, key: str) -> "Served":
        return Served(self.server_id, self.alias, key, self.peer, self.alpha, self.bravo)


def _serve(
    scenario: Scenario,
    peer: ProfilePeer,
    *,
    kind: Kind = Kind.BEARER,
    issuer: AuthorizationServer | None = None,
    fields: dict[str, object] | None = None,
) -> Served:
    alpha: Final = profile_fixture(kind, ALPHA, issuer)
    bravo: Final = profile_fixture(Kind.BEARER, BRAVO)
    alias: Final = "o1" + uuid.uuid4().hex[:8]
    server_id: Final = register_profiled_server(scenario, peer.url, alias, (alpha, bravo), fields=fields)
    key: Final = scenario.key(object_permission={"mcp_servers": [server_id], "mcp_auth_profiles": {server_id: ALPHA}})
    return Served(server_id, alias, key, peer, alpha, bravo)


def _call(gateway: Gateway, served: Served) -> tuple[Observation, tuple[Seen, ...]]:
    (observed,) = run_entry(Rig(gateway, served.server_id, served.alias, served.peer, served.key, {}), Entry.REST_CALL)
    return observed, served.peer.drain()


def _grant(gateway: Gateway, served: Served, profile_id: str) -> None:
    updated: Final = gateway.request(
        "POST",
        "/key/update",
        {
            "key": served.key,
            "object_permission": {
                "mcp_servers": [served.server_id],
                "mcp_auth_profiles": {served.server_id: profile_id},
            },
        },
    )
    assert updated.status_code == 200, updated.text


def _edit_profiles(gateway: Gateway, served: Served, profiles: Sequence[dict[str, object]]) -> None:
    edited: Final = gateway.request(
        "PUT", "/v1/mcp/server", {"server_id": served.server_id, "additional_auth": list(profiles)}
    )
    assert edited.status_code == 202, edited.text


def _keep_stored_secret(profile_id: str) -> dict[str, object]:
    return {"id": profile_id, "auth_type": "bearer_token"}


def _converges_to(
    gateway: Gateway, served: Served, accepts: Callable[[Credential], bool], *, seconds: float = CONVERGENCE_SECONDS
) -> tuple[Seen, ...]:
    history: Final[list[Seen]] = []  # mutable-ok: every request seen while waiting is checked for the default

    def converged() -> bool:
        observed, seen = _call(gateway, served)
        history.extend(seen)
        return not observed.is_error and bool(seen) and all(accepts(request.credential) for request in seen)

    eventually(converged, bool, seconds=seconds)
    assert all(request.credential != DEFAULT_CREDENTIAL and request.tenant == DEFAULT_TENANT for request in history), history
    return tuple(history)


def _assert_only(seen: Sequence[Seen], accepts: Callable[[Credential], bool]) -> None:
    assert seen and all(accepts(request.credential) and request.tenant == DEFAULT_TENANT for request in seen), seen


def _oauth_default(issuer: AuthorizationServer) -> dict[str, object]:
    client_id: Final = seeded("default-client")
    secret: Final = seeded("default-client-secret")
    with issuer.lock:
        issuer.clients[client_id] = secret
    return {
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "token_url": issuer.issuer + "/token",
        "credentials": {"client_id": client_id, "client_secret": secret},
    }


def test_a_rotated_profile_secret_reaches_the_other_worker(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer)
        _assert_only(_call(replicas.second, served)[1], served.alpha.accepts)
        rotated: Final = profile_fixture(Kind.BEARER, ALPHA)

        _edit_profiles(replicas.first, served, [rotated.submitted, _keep_stored_secret(BRAVO)])

        _converges_to(replicas.second, served, rotated.accepts)
        _assert_only(_call(replicas.second, served)[1], rotated.accepts)


def test_a_switched_grant_reaches_the_other_worker(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer)
        _assert_only(_call(replicas.second, served)[1], served.alpha.accepts)

        _grant(replicas.first, served, BRAVO)

        _converges_to(replicas.second, served, served.bravo.accepts)


def test_a_grant_set_to_default_reaches_the_other_worker_as_the_default_credential(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer)
        _call(replicas.second, served)

        _grant(replicas.first, served, "default")

        def default_served() -> bool:
            observed, seen = _call(replicas.second, served)
            return (
                not observed.is_error
                and bool(seen)
                and all(r.credential == DEFAULT_CREDENTIAL and r.tenant == DEFAULT_TENANT for r in seen)
            )

        eventually(default_served, bool, seconds=CONVERGENCE_SECONDS)


def test_a_profile_added_and_granted_on_one_worker_is_used_on_the_other(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer)
        added: Final = profile_fixture(Kind.BEARER, "Charlie")

        _edit_profiles(
            replicas.first, served, [_keep_stored_secret(ALPHA), _keep_stored_secret(BRAVO), added.submitted]
        )
        _grant(replicas.first, served, "Charlie")

        _converges_to(replicas.second, served, added.accepts)


@pytest.mark.parametrize("edit", ["rotate-secret", "switch-grant"])
def test_on_one_worker_an_accepted_edit_applies_to_the_next_request(replicas: Replicas, edit: str) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer)
        _assert_only(_call(replicas.first, served)[1], served.alpha.accepts)
        rotated: Final = profile_fixture(Kind.BEARER, ALPHA)

        if edit == "rotate-secret":
            _edit_profiles(replicas.first, served, [rotated.submitted, _keep_stored_secret(BRAVO)])
        else:
            _grant(replicas.first, served, BRAVO)

        observed, after = _call(replicas.first, served)
        assert not observed.is_error
        _assert_only(after, rotated.accepts if edit == "rotate-secret" else served.bravo.accepts)


@pytest.mark.parametrize("replacement", [BRAVO, "default"])
def test_a_call_in_flight_finishes_with_its_own_credential_while_new_calls_take_the_new_grant(
    replicas: Replicas, replacement: str
) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario, ThreadPoolExecutor(max_workers=1) as pool:
        served: Final = _serve(scenario, peer)
        _call(replicas.second, served)
        with hold_next_call(peer) as held:
            in_flight: Final = pool.submit(_call, replicas.second, served)
            assert held.arrived.wait(30)

            _grant(replicas.first, served, replacement)
            if replacement == BRAVO:
                _converges_to(replicas.second, served, served.bravo.accepts)
            else:
                eventually(
                    lambda: any(r.credential == DEFAULT_CREDENTIAL for r in _call(replicas.second, served)[1]),
                    bool,
                    seconds=CONVERGENCE_SECONDS,
                )
            held.release.set()
            observed, _ = in_flight.result(timeout=60)

        assert not observed.is_error, observed
        assert peer.held_index is not None
        assert served.alpha.accepts(peer.calls[peer.held_index].credential), peer.calls


def test_removing_the_granted_profile_is_refused_and_the_call_in_flight_is_untouched(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario, ThreadPoolExecutor(max_workers=1) as pool:
        served: Final = _serve(scenario, peer)
        _call(replicas.second, served)
        with hold_next_call(peer) as held:
            in_flight: Final = pool.submit(_call, replicas.second, served)
            assert held.arrived.wait(30)

            removal: Final = replicas.first.request(
                "PUT",
                "/v1/mcp/server",
                {"server_id": served.server_id, "additional_auth": [_keep_stored_secret(BRAVO)]},
            )
            held.release.set()
            observed, _ = in_flight.result(timeout=60)

        assert removal.status_code == 409, removal.text
        assert not observed.is_error, observed
        assert peer.held_index is not None
        assert served.alpha.accepts(peer.calls[peer.held_index].credential), peer.calls
        _assert_only(_call(replicas.second, served)[1], served.alpha.accepts)


def test_a_rejected_token_is_refetched_with_the_credentials_the_call_started_with(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario, ThreadPoolExecutor(max_workers=1) as pool:
        served: Final = _serve(scenario, peer, kind=Kind.OAUTH2_CLIENT_CREDENTIALS, issuer=replicas.issuer)
        replacement: Final = profile_fixture(Kind.OAUTH2_CLIENT_CREDENTIALS, ALPHA, replicas.issuer)
        _call(replicas.second, served)
        with hold_next_call(peer, then_reject=True) as held:
            in_flight: Final = pool.submit(_call, replicas.second, served)
            assert held.arrived.wait(30)

            _edit_profiles(replicas.first, served, [replacement.submitted, _keep_stored_secret(BRAVO)])
            _converges_to(replicas.second, served, replacement.accepts)
            held.release.set()
            observed, _ = in_flight.result(timeout=60)

        assert not observed.is_error, observed
        assert peer.held_index is not None
        started_with, retried_with = peer.calls[peer.held_index], peer.calls[-1]
        assert served.alpha.accepts(started_with.credential) and served.alpha.accepts(retried_with.credential)
        assert retried_with.credential != started_with.credential
        _assert_only(_call(replicas.second, served)[1], replacement.accepts)


def test_a_token_is_cached_for_its_profile_until_it_lapses_and_then_replaced(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer, kind=Kind.OAUTH2_CLIENT_CREDENTIALS, issuer=replicas.short_lived_issuer)
        replicas.short_lived_issuer.drain()
        first_round: Final = tuple(_call(replicas.first, served)[1] for _ in range(2))
        minted_while_cached: Final = len(replicas.short_lived_issuer.token_requests())
        first_tags: Final = {request.credential.tag for seen in first_round for request in seen}

        replaced: Final = eventually(
            lambda: {request.credential.tag for request in _call(replicas.first, served)[1]},
            lambda tags: tags.isdisjoint(first_tags),
            seconds=4 * TOKEN_LIFETIME_SECONDS,
        )

        assert len(first_tags) == 1 and minted_while_cached == 1
        assert len(replaced) == 1


def test_a_lapsed_token_is_never_handed_to_another_profile_or_to_the_default(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(
            scenario,
            peer,
            kind=Kind.OAUTH2_CLIENT_CREDENTIALS,
            issuer=replicas.short_lived_issuer,
            fields=_oauth_default(replicas.short_lived_issuer),
        )
        bravo_key: Final = scenario.key(
            object_permission={"mcp_servers": [served.server_id], "mcp_auth_profiles": {served.server_id: BRAVO}}
        )
        default_key, _ = build_callers(scenario, served.server_id, CallerKind.KEY, Carriers())
        callers: Final = {
            "alpha": served,
            "bravo": served.with_key(bravo_key),
            "default": served.with_key(str(default_key)),
        }
        tags_by_caller: Final[dict[str, set[str]]] = {name: set() for name in callers}  # mutable-ok: per-caller log

        def a_round() -> int:
            for name, caller in callers.items():
                tags_by_caller[name].update(request.credential.tag for request in _call(replicas.first, caller)[1])
            return len(tags_by_caller["alpha"])

        eventually(a_round, lambda distinct: distinct >= 2, seconds=4 * TOKEN_LIFETIME_SECONDS)

        alpha_tags, bravo_tags, default_tags = tags_by_caller.values()
        assert alpha_tags.isdisjoint(bravo_tags) and alpha_tags.isdisjoint(default_tags)
        assert bravo_tags.isdisjoint(default_tags)


def test_each_worker_fetches_tokens_only_for_the_granted_profile(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer, kind=Kind.OAUTH2_CLIENT_CREDENTIALS, issuer=replicas.issuer)
        replicas.issuer.drain()

        from_first: Final = _call(replicas.first, served)[1]
        from_second: Final = _call(replicas.second, served)[1]

        _assert_only(from_first, served.alpha.accepts)
        _assert_only(from_second, served.alpha.accepts)
        fetched_for: Final = {request["client_id"] for request in replicas.issuer.token_requests()}
        assert fetched_for == {served.alpha.submitted["client_id"]}


def test_a_static_profile_is_still_applied_while_redis_is_down(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer)
        with replicas.redis.paused():
            _converges_to(replicas.second, served, served.alpha.accepts, seconds=OUTAGE_CONVERGENCE_SECONDS)


def test_a_client_credentials_profile_fetches_its_own_token_while_redis_is_down(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer, kind=Kind.OAUTH2_CLIENT_CREDENTIALS, issuer=replicas.issuer)
        with replicas.redis.paused():
            _converges_to(replicas.second, served, served.alpha.accepts, seconds=OUTAGE_CONVERGENCE_SECONDS)


def test_an_edit_made_during_the_outage_reaches_the_other_worker_once_redis_is_back(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer)
        _call(replicas.second, served)
        either: Final = lambda credential: served.alpha.accepts(credential) or served.bravo.accepts(credential)  # noqa: E731

        with replicas.redis.paused():
            _grant(replicas.first, served, BRAVO)
            during: Final = tuple(request for _ in range(3) for request in _call(replicas.second, served)[1])
        after: Final = _converges_to(replicas.second, served, served.bravo.accepts)

        assert all(either(request.credential) and request.tenant == DEFAULT_TENANT for request in (*during, *after))


def test_calls_recover_on_both_workers_after_redis_returns(replicas: Replicas) -> None:
    with profile_peer() as peer, replicas.first.scenario() as scenario:
        served: Final = _serve(scenario, peer, kind=Kind.OAUTH2_CLIENT_CREDENTIALS, issuer=replicas.issuer)
        with replicas.redis.paused():
            _converges_to(replicas.first, served, served.alpha.accepts, seconds=OUTAGE_CONVERGENCE_SECONDS)
        replicas.issuer.drain()

        _assert_only(_call(replicas.first, served)[1], served.alpha.accepts)
        _assert_only(_call(replicas.second, served)[1], served.alpha.accepts)

        assert len(replicas.issuer.token_requests()) <= 2
