import os
import re
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import httpx2 as httpx
import psycopg
import pytest
from psycopg import sql
from pydantic import JsonValue
from redis import Redis
from redis.client import PubSub

from litellm.proxy.common_utils.cache_invalidation_pubsub import _BULK_EVICTION_WAIT_SECONDS
from tests.integration._support.budget import case_timeout_seconds
from tests.integration._support.client import JSON_OBJECT, Gateway, eventually, object_value, string_value
from tests.integration._support.database import read_rows
from tests.integration._support.process import owned_proxy_process
from tests.integration._support.redis_process import owned_redis

_USERS: Final = 60
_BURST: Final = 30
_WEDGED_PUBLISHES_PER_BURST_USER: Final = 2
_HANDLER_BUDGET_SECONDS: Final = 0.75
_BULK_BUDGET_SECONDS: Final = 2.0
_COORDINATION_SOCKET_TIMEOUT_SECONDS: Final = 5.0
_SHORTEST_REDIS_WAIT_SECONDS: Final = min(_BULK_EVICTION_WAIT_SECONDS, _COORDINATION_SOCKET_TIMEOUT_SECONDS)
_CHANNEL: Final = "litellm_proxy.auth_cache_invalidation"


def _timed_post(candidate: Gateway, path: str, body: Mapping[str, JsonValue], timeout: float = 15) -> float:
    started: Final = time.monotonic()
    response: Final = candidate.client.request(
        "POST",
        path,
        json=body,
        headers={"Authorization": f"Bearer {candidate.key}"},
        timeout=timeout,
    )
    elapsed: Final = time.monotonic() - started
    assert response.status_code == 200, f"POST {path}: {response.status_code} {response.text} after {elapsed:.3f}s"
    return elapsed


def _received(pubsub: PubSub) -> tuple[dict[str, JsonValue], ...]:
    messages: list[dict[str, JsonValue]] = []
    while True:
        message = pubsub.get_message(ignore_subscribe_messages=True, timeout=0)
        if message is None:
            return tuple(messages)
        data = message.get("data")
        if isinstance(data, (bytes, str)):
            messages.append(JSON_OBJECT.validate_json(data))


def _burst_call(
    index: int, users: tuple[str, ...], key: str, team_id: str, customer_id: str
) -> tuple[str, dict[str, JsonValue]]:
    match index % 5:
        case 0:
            return "/user/update", {"user_id": users[index], "max_budget": 200.0 + index}
        case 1:
            return "/user/update", {"user_id": users[index], "tpm_limit": 1000 + index}
        case 2:
            return "/key/update", {"key": key, "max_budget": 7.0 + index}
        case 3:
            return "/team/update", {"team_id": team_id, "max_budget": 7.0 + index}
        case _:
            return "/customer/update", {"user_id": customer_id, "max_budget": 7.0 + index}


@pytest.mark.timeout(case_timeout_seconds())
@pytest.mark.covers(
    "mgmt.user.update.budget_change_returns_promptly_with_wedged_coordination_redis",
    "mgmt.user.bulk_update.budget_change_returns_promptly_with_wedged_coordination_redis",
    "mgmt.customer.update.budget_change_returns_promptly_with_wedged_coordination_redis",
    "mgmt.key.reset_spend.returns_promptly_with_wedged_coordination_redis",
    "mgmt.cache_invalidation.publish_parked_by_short_redis_wedge_lands_after_recovery",
    "mgmt.cache_invalidation.burst_with_worker_kill_keeps_serving_while_redis_wedged",
)
def test_user_budget_updates_return_promptly_while_coordination_redis_is_wedged(
    gateway: Gateway, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    original: Final = os.environ["DATABASE_URL"]
    identity: Final = "integration_wedged_redis_" + uuid.uuid4().hex
    parsed: Final = urlsplit(original)
    database_url: Final = urlunsplit((parsed.scheme, parsed.netloc, "/" + identity, "", ""))
    timings: dict[str, float] = {}
    with psycopg.connect(original, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(identity)))
        try:
            results_dir: Final = Path(os.environ.get("INTEGRATION_RESULTS_DIR", str(tmp_path)))
            prior_logs: Final = frozenset(results_dir.glob("owned-proxy-*.log"))
            with (
                owned_redis(tmp_path) as coordination,
                owned_proxy_process(
                    gateway,
                    tmp_path,
                    {
                        "DATABASE_URL": database_url,
                        "REDIS_HOST": coordination.host,
                        "REDIS_PORT": str(coordination.port),
                        "COORDINATION_REDIS_SOCKET_TIMEOUT": str(_COORDINATION_SOCKET_TIMEOUT_SECONDS),
                    },
                    config=Path("tests/integration/coordination_redis_proxy_config.yaml"),
                    remove_environment=("DATABASE_URL_READ_REPLICA",),
                    workers=2,
                ) as owned,
                Redis(host=coordination.host, port=coordination.port, socket_timeout=1) as subscriber_client,
            ):
                candidate: Final = owned.gateway
                pubsub: Final = subscriber_client.pubsub()
                pubsub.subscribe(_CHANNEL)
                received: list[dict[str, JsonValue]] = []

                def drained() -> tuple[dict[str, JsonValue], ...]:
                    received.extend(_received(pubsub))
                    return tuple(received)

                eventually(
                    lambda: subscriber_client.pubsub_numsub(_CHANNEL)[0][1],
                    lambda count: count >= 3,
                    seconds=15,
                )
                users: Final = tuple(f"{identity}_u{index}" for index in range(_USERS))
                for user_id in users:
                    candidate.post("/user/new", {"user_id": user_id, "auto_create_key": False, "max_budget": 10.0})
                key: Final = string_value(
                    candidate.post("/key/generate", {"user_id": users[0], "max_budget": 5.0})["key"]
                )
                team_id: Final = string_value(
                    candidate.post("/team/new", {"team_alias": identity, "max_budget": 5.0})["team_id"]
                )
                customer_id: Final = identity + "_cust"
                candidate.post("/customer/new", {"user_id": customer_id, "max_budget": 5.0})
                drained()
                timings["h1_healthy"] = _timed_post(
                    candidate, "/user/update", {"user_id": users[0], "max_budget": 11.0}
                )
                assert timings["h1_healthy"] < _HANDLER_BUDGET_SECONDS, (
                    f"healthy /user/update took {timings['h1_healthy']:.3f}s"
                )
                eventually(
                    drained,
                    lambda messages: any(message.get("cache_key") == users[0] for message in messages),
                    seconds=10,
                )
                timings["h2_healthy_control"] = _timed_post(
                    candidate, "/user/update", {"user_id": users[0], "tpm_limit": 1000}
                )
                assert timings["h2_healthy_control"] < _HANDLER_BUDGET_SECONDS, (
                    f"healthy control update took {timings['h2_healthy_control']:.3f}s"
                )
                with owned.replacing_worker(min(owned.worker_pids())) as kill, coordination.paused():
                    kill()
                    timings["s2_wedged_control"] = _timed_post(
                        candidate, "/user/update", {"user_id": users[0], "tpm_limit": 1000}
                    )
                    assert timings["s2_wedged_control"] < _HANDLER_BUDGET_SECONDS, (
                        f"control update without a cache-relevant field took {timings['s2_wedged_control']:.3f}s"
                    )
                    timings["s1_user_update"] = _timed_post(
                        candidate, "/user/update", {"user_id": users[0], "max_budget": 98.0}
                    )
                    assert timings["s1_user_update"] < _HANDLER_BUDGET_SECONDS, (
                        f"/user/update with max_budget took {timings['s1_user_update']:.3f}s "
                        "with a wedged coordination Redis"
                    )
                    timings["s3_bulk_update"] = _timed_post(
                        candidate, "/user/bulk_update", {"all_users": True, "user_updates": {"max_budget": 79.0}}
                    )
                    assert timings["s3_bulk_update"] < _BULK_BUDGET_SECONDS, (
                        f"/user/bulk_update over {_USERS} users took {timings['s3_bulk_update']:.3f}s "
                        "with a wedged coordination Redis"
                    )
                    timings["s4_key_update"] = _timed_post(
                        candidate, "/key/update", {"key": key, "max_budget": 6.0}, timeout=60
                    )
                    assert timings["s4_key_update"] < 30, (
                        f"/key/update hung for {timings['s4_key_update']:.3f}s with a wedged coordination Redis"
                    )
                    timings["s5_team_update"] = _timed_post(
                        candidate, "/team/update", {"team_id": team_id, "max_budget": 6.0}, timeout=60
                    )
                    assert timings["s5_team_update"] < 30, (
                        f"/team/update hung for {timings['s5_team_update']:.3f}s with a wedged coordination Redis"
                    )
                    timings["s6_customer_update"] = _timed_post(
                        candidate, "/customer/update", {"user_id": customer_id, "max_budget": 6.0}
                    )
                    assert timings["s6_customer_update"] < _SHORTEST_REDIS_WAIT_SECONDS, (
                        f"/customer/update took {timings['s6_customer_update']:.3f}s, reaching the "
                        f"{_SHORTEST_REDIS_WAIT_SECONDS}s shortest wait the proxy puts on Redis, so it waited on the "
                        "wedged coordination Redis"
                    )
                    timings["s7_reset_spend"] = _timed_post(candidate, f"/key/{key}/reset_spend", {"reset_to": 0})
                    assert timings["s7_reset_spend"] < _HANDLER_BUDGET_SECONDS, (
                        f"/key/<key>/reset_spend took {timings['s7_reset_spend']:.3f}s with a wedged coordination Redis"
                    )
                    missing_started: Final = time.monotonic()
                    missing: Final = candidate.request(
                        "POST", "/user/update", {"user_id": users[0], "max_budget": "not-a-number"}
                    )
                    timings["s8_invalid_body"] = time.monotonic() - missing_started
                    assert missing.status_code // 100 == 4, (
                        f"/user/update with an invalid body returned {missing.status_code} "
                        f"in {timings['s8_invalid_body']:.3f}s"
                    )
                    assert timings["s8_invalid_body"] < _HANDLER_BUDGET_SECONDS, (
                        f"/user/update with an invalid body took {timings['s8_invalid_body']:.3f}s"
                    )

                    def burst_request(path: str, body: Mapping[str, JsonValue]) -> tuple[int, float]:
                        started: Final = time.monotonic()
                        response: Final = candidate.client.request(
                            "POST",
                            path,
                            json=body,
                            headers={"Authorization": f"Bearer {candidate.key}"},
                            timeout=60,
                        )
                        return response.status_code, time.monotonic() - started

                    with ThreadPoolExecutor(_BURST) as pool:
                        futures: Final = [
                            pool.submit(
                                burst_request,
                                *_burst_call(i, users, key, team_id, customer_id),
                            )
                            for i in range(_BURST)
                        ]
                        results: Final = [future.result() for future in futures]
                    failures: Final = [status for status, _elapsed in results if status != 200]
                    assert not failures, f"burst responses that were not 200: {failures}"
                    elapsed_sorted: Final = sorted(
                        elapsed for i, (status, elapsed) in enumerate(results) if i % 5 in (0, 1, 4) and status == 200
                    )
                    timings["c1_burst_p95"] = elapsed_sorted[int(len(elapsed_sorted) * 0.95) - 1]
                    assert timings["c1_burst_p95"] < _SHORTEST_REDIS_WAIT_SECONDS, (
                        f"burst p95 {timings['c1_burst_p95']:.3f}s reached the {_SHORTEST_REDIS_WAIT_SECONDS}s "
                        "shortest wait the proxy puts on Redis, so burst updates waited on the wedged Redis"
                    )
                    eventually(
                        lambda: candidate.request("GET", "/health/liveliness").status_code,
                        lambda status: status == 200,
                        seconds=15,
                    )
                    timings["c1_survivor"] = _timed_post(
                        candidate, "/user/update", {"user_id": users[0], "tpm_limit": 2000}
                    )
                    assert timings["c1_survivor"] < _HANDLER_BUDGET_SECONDS, (
                        f"control update on the surviving worker took {timings['c1_survivor']:.3f}s"
                    )
                    wedged_users: Final = {users[i] for i in range(_BURST) if i % 5 == 0 and i != 0}
                    wedged_team_keys: Final = {f"team_id:{team_id}", f"team_alias:{identity}"}
                    wedged_keys: Final = wedged_users | wedged_team_keys
                    wedged_team_updates: Final = 1 + sum(1 for i in range(_BURST) if i % 5 == 3)

                    def proxy_log() -> str:
                        return "".join(
                            path.read_text() for path in results_dir.glob("owned-proxy-*.log") if path not in prior_logs
                        )

                    eventually(
                        proxy_log,
                        lambda text: (
                            all(
                                text.count(f'publish for "{user}" failed') >= _WEDGED_PUBLISHES_PER_BURST_USER
                                for user in wedged_users
                            )
                            and all(
                                text.count(f'publish for "{team_key}" failed') >= wedged_team_updates
                                for team_key in wedged_team_keys
                            )
                        ),
                        seconds=45,
                    )
                marker: Final = len(received)
                drained()
                recovered_keys: Final = {str(message.get("cache_key")) for message in received[marker:]}
                assert recovered_keys.isdisjoint(wedged_keys), (
                    f"wedged publishes unexpectedly landed after recovery: {sorted(recovered_keys & wedged_keys)}"
                )
                with coordination.paused():
                    timings["r1b_short_wedge_a"] = _timed_post(
                        candidate, "/user/update", {"user_id": users[4], "max_budget": 15.0}
                    )
                    assert timings["r1b_short_wedge_a"] < _HANDLER_BUDGET_SECONDS, (
                        f"/user/update inside a short wedge took {timings['r1b_short_wedge_a']:.3f}s"
                    )
                    timings["r1b_short_wedge_b"] = _timed_post(
                        candidate, "/user/update", {"user_id": users[5], "max_budget": 16.0}
                    )
                    assert timings["r1b_short_wedge_b"] < _HANDLER_BUDGET_SECONDS, (
                        f"/user/update inside a short wedge took {timings['r1b_short_wedge_b']:.3f}s"
                    )
                eventually(
                    drained,
                    lambda messages: {str(message.get("cache_key")) for message in messages} >= {users[4], users[5]},
                    seconds=10,
                )
                timings["r2_resumed"] = _timed_post(
                    candidate, "/user/update", {"user_id": users[1], "max_budget": 12.0}
                )
                assert timings["r2_resumed"] < _HANDLER_BUDGET_SECONDS, (
                    f"post-recovery /user/update took {timings['r2_resumed']:.3f}s"
                )
                eventually(
                    drained,
                    lambda messages: any(message.get("cache_key") == users[1] for message in messages),
                    seconds=10,
                )
                coordination.stop()
                timings["f1_refused"] = _timed_post(
                    candidate, "/user/update", {"user_id": users[2], "max_budget": 13.0}
                )
                assert timings["f1_refused"] < _HANDLER_BUDGET_SECONDS, (
                    f"/user/update with refused coordination Redis took {timings['f1_refused']:.3f}s"
                )
                coordination.start()
                restarted_pubsub: Final = subscriber_client.pubsub()
                restarted_pubsub.subscribe(_CHANNEL)
                restarted_received: list[dict[str, JsonValue]] = []

                def drained_after_restart() -> tuple[dict[str, JsonValue], ...]:
                    restarted_received.extend(_received(restarted_pubsub))
                    return tuple(restarted_received)

                eventually(
                    lambda: subscriber_client.pubsub_numsub(_CHANNEL)[0][1],
                    lambda count: count >= 3,
                    seconds=30,
                )
                timings["f2_restarted"] = _timed_post(
                    candidate, "/user/update", {"user_id": users[3], "max_budget": 14.0}
                )
                assert timings["f2_restarted"] < _HANDLER_BUDGET_SECONDS, (
                    f"/user/update after Redis restart took {timings['f2_restarted']:.3f}s"
                )
                eventually(
                    drained_after_restart,
                    lambda messages: any(message.get("cache_key") == users[3] for message in messages),
                    seconds=10,
                )
                info_last: Final = object_value(candidate.get("/user/info", {"user_id": users[-1]})["user_info"])
                assert info_last["max_budget"] == 79.0, info_last
                info_user3: Final = object_value(candidate.get("/user/info", {"user_id": users[3]})["user_info"])
                assert info_user3["max_budget"] == 14.0, info_user3
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(identity)))
    record_property("cell_elapsed_seconds", timings)


_USER_BUDGET_REFUSAL: Final = re.compile(
    r"^ExceededBudget: User=(?P<user>\S+) over budget\. Spend=(?P<spend>[0-9.eE+-]+), Budget=(?P<budget>[0-9.eE+-]+)$"
)


def _observed(upstream: httpx.Client) -> list[dict[str, JsonValue]]:
    response: Final = upstream.get("/__observations")
    response.raise_for_status()
    requests: Final = response.json()["requests"]
    assert isinstance(requests, list)
    return requests


def _user_chat(proxy: Gateway, model: str, key: str, text: str) -> httpx.Response:
    return proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": text}]},
        key=key,
    )


def _chat_observation(text: str) -> dict[str, JsonValue]:
    return {
        "path": "/v1/chat/completions",
        "authorization": "Bearer integration-provider-key",
        "body": {"messages": [{"role": "user", "content": text}], "model": "gpt-4o-mini"},
        "method": "POST",
        "api_key": "",
    }


def _user_row(user_id: str) -> list[dict[str, JsonValue]]:
    return read_rows('SELECT models, max_budget, metadata FROM "LiteLLM_UserTable" WHERE user_id=%s', (user_id,))


def _partial_user_row(user_id: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        "SELECT models, max_budget, metadata, user_alias, rpm_limit, budget_duration, spend "
        'FROM "LiteLLM_UserTable" WHERE user_id=%s',
        (user_id,),
    )


def _assert_user_budget_refusal(response: httpx.Response, user_id: str) -> None:
    assert response.status_code == 422, response.text
    assert response.json()["error"]["type"] == "budget_exceeded", response.text
    match: Final = _USER_BUDGET_REFUSAL.match(response.json()["error"]["message"])
    assert match is not None, response.text
    assert match.group("user") == user_id, response.text
    assert float(match.group("spend")) > 0, response.text


def _user_model_denied_error(model: str) -> dict[str, JsonValue]:
    return {
        "error": {
            "message": f"The requested model '{model}' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",
            "type": "key_model_access_denied",
            "param": "model",
            "code": "403",
        }
    }


def _model_user(gateway: Gateway, model: str, max_budget: float = 10.0) -> str:
    created: Final = gateway.post(
        "/user/new",
        {
            "user_id": f"integration-{uuid.uuid4().hex}",
            "user_role": "internal_user",
            "auto_create_key": False,
            "max_budget": max_budget,
            "models": [model],
            "metadata": {"dept": "qa"},
        },
    )
    return string_value(created["user_id"])


def _wait_for_spend(user_id: str, spend: float) -> None:
    eventually(
        lambda: read_rows('SELECT spend FROM "LiteLLM_UserTable" WHERE user_id=%s', (user_id,)),
        lambda rows: bool(rows) and float(rows[0]["spend"]) >= spend,
        seconds=70,
    )


def test_user_budget_update_propagates_to_gateway_and_peer(gateway: Gateway, peer: Gateway) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        user_id: Final = _model_user(gateway, model)
        scenario.cleanups.callback(lambda: gateway.request("POST", "/user/delete", {"user_ids": [user_id]}))
        key: Final = string_value(gateway.post("/key/generate", {"user_id": user_id})["key"])

        assert _observed(upstream) == []
        for proxy in (gateway, peer):
            warm: Final = f"warm {uuid.uuid4().hex}"
            assert (
                eventually(
                    lambda p=proxy, t=warm: _user_chat(p, model, key, t),
                    lambda response: response.status_code == 200,
                    seconds=75,
                ).status_code
                == 200
            )
            assert _observed(upstream) == [_chat_observation(warm)]
            upstream.delete("/__observations").raise_for_status()
        _wait_for_spend(user_id, 0.11)

        admitted: list[dict[str, JsonValue]] = []

        def probe_peer() -> httpx.Response:
            text: Final = f"peer budget probe {uuid.uuid4().hex}"
            response: Final = _user_chat(peer, model, key, text)
            if response.status_code == 200:
                admitted.append(_chat_observation(text))
            return response

        shrink: Final = gateway.request("POST", "/user/update", {"user_id": user_id, "max_budget": 0.01})
        assert shrink.status_code == 200, shrink.text
        _assert_user_budget_refusal(_user_chat(gateway, model, key, f"denied {uuid.uuid4().hex}"), user_id)
        refusal: Final = eventually(probe_peer, lambda response: response.status_code != 200, seconds=10)
        _assert_user_budget_refusal(refusal, user_id)
        # Evictions reach the peer asynchronously. Only successful probes may reach the provider.
        assert _observed(upstream) == admitted
        upstream.delete("/__observations").raise_for_status()
        for proxy in (gateway, peer):
            _assert_user_budget_refusal(_user_chat(proxy, model, key, f"denied {uuid.uuid4().hex}"), user_id)
        assert _observed(upstream) == []

        restored: Final = gateway.request("POST", "/user/update", {"user_id": user_id, "max_budget": 100.0})
        assert restored.status_code == 200, restored.text
        for proxy in (gateway, peer):
            text: Final = f"restored {uuid.uuid4().hex}"
            assert (
                eventually(
                    lambda p=proxy, t=text: _user_chat(p, model, key, t),
                    lambda response: response.status_code == 200,
                    seconds=30,
                ).status_code
                == 200
            )
            assert _observed(upstream) == [_chat_observation(text)]
            upstream.delete("/__observations").raise_for_status()

        _wait_for_spend(user_id, 0.23)
        email: Final = f"{user_id}@integration.local"
        gateway.post("/user/update", {"user_id": user_id, "user_email": email})
        spelled: Final = gateway.request("POST", "/user/update", {"user_email": email, "max_budget": 0.01})
        assert spelled.status_code == 200, spelled.text
        _assert_user_budget_refusal(_user_chat(gateway, model, key, f"denied {uuid.uuid4().hex}"), user_id)
        assert _observed(upstream) == []


def test_user_models_update_with_metadata_propagates_to_gateway_and_peer(gateway: Gateway, peer: Gateway) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        user_id: Final = _model_user(gateway, model)
        scenario.cleanups.callback(lambda: gateway.request("POST", "/user/delete", {"user_ids": [user_id]}))
        key: Final = string_value(gateway.post("/key/generate", {"user_id": user_id})["key"])

        assert _observed(upstream) == []
        for proxy in (gateway, peer):
            warm: Final = f"warm {uuid.uuid4().hex}"
            assert (
                eventually(
                    lambda p=proxy, t=warm: _user_chat(p, model, key, t),
                    lambda response: response.status_code == 200,
                    seconds=75,
                ).status_code
                == 200
            )
            assert _observed(upstream) == [_chat_observation(warm)]
            upstream.delete("/__observations").raise_for_status()

        narrowed: Final = gateway.request(
            "POST",
            "/user/update",
            {"user_id": user_id, "models": ["no-default-models"], "metadata": {"dept": "restricted"}},
        )
        assert narrowed.status_code == 200, narrowed.text
        denied_gateway: Final = _user_chat(gateway, model, key, f"denied {uuid.uuid4().hex}")
        assert denied_gateway.status_code == 403, denied_gateway.text
        assert denied_gateway.json() == _user_model_denied_error(model), denied_gateway.text
        admitted: Final[list[dict[str, JsonValue]]] = []

        def probe_peer() -> httpx.Response:
            text: Final = f"peer probe {uuid.uuid4().hex}"
            response: Final = _user_chat(peer, model, key, text)
            if response.status_code == 200:
                admitted.append(_chat_observation(text))
            return response

        denied_peer: Final = eventually(probe_peer, lambda response: response.status_code != 200, seconds=30)
        assert denied_peer.status_code == 403, denied_peer.text
        assert denied_peer.json() == _user_model_denied_error(model), denied_peer.text
        assert _observed(upstream) == admitted
        upstream.delete("/__observations").raise_for_status()
        for proxy in (gateway, peer):
            denied_again: Final = _user_chat(proxy, model, key, f"denied {uuid.uuid4().hex}")
            assert denied_again.status_code == 403, denied_again.text
            assert denied_again.json() == _user_model_denied_error(model), denied_again.text
        assert _observed(upstream) == []

        restored: Final = gateway.request(
            "POST",
            "/user/update",
            {"user_id": user_id, "models": [model], "metadata": {"dept": "qa"}},
        )
        assert restored.status_code == 200, restored.text
        for proxy in (gateway, peer):
            text: Final = f"restored {uuid.uuid4().hex}"
            assert (
                eventually(
                    lambda p=proxy, t=text: _user_chat(p, model, key, t),
                    lambda response: response.status_code == 200,
                    seconds=75,
                ).status_code
                == 200
            )
            assert _observed(upstream) == [_chat_observation(text)]
            upstream.delete("/__observations").raise_for_status()


def test_partial_user_update_preserves_sibling_fields(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        user_id: Final = _model_user(gateway, model)
        scenario.cleanups.callback(lambda: gateway.request("POST", "/user/delete", {"user_ids": [user_id]}))

        initial: Final = gateway.request(
            "POST",
            "/user/update",
            {
                "user_id": user_id,
                "user_alias": "sibling-alias",
                "rpm_limit": 123,
                "budget_duration": "1d",
                "spend": 0.25,
            },
        )
        assert initial.status_code == 200, initial.text
        before: Final = _partial_user_row(user_id)
        assert float(str(before[0]["spend"])) == pytest.approx(0.25), before
        updated: Final = gateway.request("POST", "/user/update", {"user_id": user_id, "tpm_limit": 1234})
        assert updated.status_code == 200, updated.text
        after: Final = _partial_user_row(user_id)
        assert after == before
        info: Final = object_value(gateway.get("/user/info", {"user_id": user_id})["user_info"])
        assert info["models"] == [model], info
        assert info["max_budget"] == 10.0, info
        assert info["metadata"] == {"dept": "qa"}, info
        assert info["user_alias"] == "sibling-alias", info
        assert info["rpm_limit"] == 123, info
        assert info["budget_duration"] == "1d", info
        assert info["tpm_limit"] == 1234, info
        assert float(str(info["spend"])) == pytest.approx(0.25), info
        assert float(str(after[0]["spend"])) == pytest.approx(0.25), after


def test_user_models_only_update_is_enforced_on_the_gateway(gateway: Gateway) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        user_id: Final = _model_user(gateway, model, max_budget=100.0)
        scenario.cleanups.callback(lambda: gateway.request("POST", "/user/delete", {"user_ids": [user_id]}))
        key: Final = string_value(gateway.post("/key/generate", {"user_id": user_id})["key"])

        assert _observed(upstream) == []
        warm: Final = f"warm {uuid.uuid4().hex}"
        warmed: Final = _user_chat(gateway, model, key, warm)
        assert warmed.status_code == 200, warmed.text
        assert _observed(upstream) == [_chat_observation(warm)]
        upstream.delete("/__observations").raise_for_status()

        narrowed: Final = gateway.request("POST", "/user/update", {"user_id": user_id, "models": ["no-default-models"]})
        assert narrowed.status_code == 200, narrowed.text
        assert _observed(upstream) == []
        denied: Final = _user_chat(gateway, model, key, f"denied {uuid.uuid4().hex}")
        assert denied.status_code == 403, denied.text
        assert denied.json() == _user_model_denied_error(model), denied.text
        assert _observed(upstream) == []

        restored: Final = gateway.request("POST", "/user/update", {"user_id": user_id, "models": [model]})
        assert restored.status_code == 200, restored.text
        text: Final = f"restored {uuid.uuid4().hex}"
        served: Final = _user_chat(gateway, model, key, text)
        assert served.status_code == 200, served.text
        assert _observed(upstream) == [_chat_observation(text)]


def test_user_models_update_without_metadata_propagates_to_gateway_and_peer(gateway: Gateway, peer: Gateway) -> None:
    with (
        gateway.scenario() as scenario,
        httpx.Client(base_url=gateway.upstream_url, timeout=5, trust_env=False) as upstream,
    ):
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        user_id: Final = _model_user(gateway, model, max_budget=100.0)
        scenario.cleanups.callback(lambda: gateway.request("POST", "/user/delete", {"user_ids": [user_id]}))
        key: Final = string_value(gateway.post("/key/generate", {"user_id": user_id})["key"])

        upstream.delete("/__observations").raise_for_status()
        for proxy in (gateway, peer):
            warm: Final = f"warm {uuid.uuid4().hex}"
            warmed: Final = _user_chat(proxy, model, key, warm)
            assert warmed.status_code == 200, warmed.text
            assert _observed(upstream) == [_chat_observation(warm)]
            upstream.delete("/__observations").raise_for_status()

        narrowed: Final = gateway.request("POST", "/user/update", {"user_id": user_id, "models": ["no-default-models"]})
        assert narrowed.status_code == 200, narrowed.text
        denied_gateway: Final = _user_chat(gateway, model, key, f"denied {uuid.uuid4().hex}")
        assert denied_gateway.status_code == 403, denied_gateway.text
        assert denied_gateway.json() == _user_model_denied_error(model), denied_gateway.text
        admitted: Final[list[dict[str, JsonValue]]] = []

        def probe_peer() -> httpx.Response:
            text: Final = f"peer probe {uuid.uuid4().hex}"
            response: Final = _user_chat(peer, model, key, text)
            if response.status_code == 200:
                admitted.append(_chat_observation(text))
            return response

        denied_peer: Final = eventually(probe_peer, lambda response: response.status_code != 200, seconds=10)
        assert denied_peer.status_code == 403, denied_peer.text
        assert denied_peer.json() == _user_model_denied_error(model), denied_peer.text
        assert _observed(upstream) == admitted
        upstream.delete("/__observations").raise_for_status()
        for proxy in (gateway, peer):
            refused = _user_chat(proxy, model, key, f"denied {uuid.uuid4().hex}")
            assert refused.json() == _user_model_denied_error(model), refused.text
        assert _observed(upstream) == []
