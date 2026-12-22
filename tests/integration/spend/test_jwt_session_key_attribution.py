import json
import os
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Final

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.anthropic_sse import message_json
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment, object_value
from integration._support.database_relay import plaintext_database_url
from integration._support.mcp import mcp_peer, register_mcp
from integration._support.process import owned_proxy
from integration._support.redis_process import owned_redis
from integration._support.rust_forward import EntryPoint, forwarded_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

from litellm.proxy._types import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

pytestmark: Final = pytest.mark.shares_worker_state

KEY_ID: Final = "integration-jwt-signing-key"
UNREACHABLE_BASE: Final = "http://127.0.0.1:9/v1"
ANTHROPIC_PASS_THROUGH_MODEL: Final = "claude-sonnet-5-5"
RUST_SERVED_MODEL: Final = "claude-haiku-5-5"
ADMIN_ONLY_ENTRYPOINTS: Final = frozenset({"queue"})


@dataclass(frozen=True, slots=True)
class JwtProxy:
    gateway: Gateway
    signing_key: rsa.RSAPrivateKey
    provider: Wire

    def token(self, team_id: str, subject: str | None = None) -> str:
        return _signed_token(self.signing_key, team_id, subject)


def _signed_token(signing_key: rsa.RSAPrivateKey, team_id: str, subject: str | None) -> str:
    now: Final = int(time.time())
    return jwt.encode(
        {"team_id": team_id, "iat": now, "exp": now + 300, **({} if subject is None else {"sub": subject})},
        signing_key,
        algorithm="RS256",
        headers={"kid": KEY_ID},
    )


def _jwks_of(signing_key: rsa.RSAPrivateKey) -> Callable[[Request], Reply]:
    public_jwk: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key()))

    def jwks(request: Request) -> Reply:
        assert request.method == "GET", request
        return Reply(body=json.dumps({"keys": [{**public_jwk, "kid": KEY_ID}]}).encode())

    return jwks


def _chat_completion(marker: str) -> dict[str, JsonValue]:
    return {
        "id": f"chatcmpl-{marker}",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": marker}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def _chat_stream(marker: str) -> tuple[bytes, ...]:
    chunk: Final = {"id": f"chatcmpl-{marker}", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    events: Final = (
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": marker}}]},
        {
            **chunk,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        },
    )
    return (*(f"data: {json.dumps(event)}\n\n".encode() for event in events), b"data: [DONE]\n\n")


def _response(marker: str) -> dict[str, JsonValue]:
    return {
        "id": f"resp_{marker}",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [
            {
                "id": f"msg_{marker}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": marker, "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
    }


def _anthropic_message(marker: str) -> dict[str, JsonValue]:
    return {
        "id": f"msg_{marker}",
        "type": "message",
        "role": "assistant",
        "model": ANTHROPIC_PASS_THROUGH_MODEL,
        "content": [{"type": "text", "text": marker}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }


def _embedding() -> dict[str, JsonValue]:
    return {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }


def _provider(request: Request) -> Reply:
    if request.method == "GET":
        return Reply(body=json.dumps({"object": "list", "data": []}).encode())
    marker: Final = uuid.uuid4().hex
    path: Final = request.target.split("?", 1)[0]
    if path == "/v1/responses":
        return Reply(body=json.dumps(_response(marker)).encode())
    if path == "/v1/messages":
        return Reply(body=json.dumps(_anthropic_message(marker)).encode())
    if path == "/v1/embeddings":
        return Reply(body=json.dumps(_embedding()).encode())
    assert path == "/v1/chat/completions", request
    if object_value(json.loads(request.body)).get("stream") is True:
        return Reply(chunks=_chat_stream(marker), content_type="text/event-stream")
    return Reply(body=json.dumps(_chat_completion(marker)).encode())


@contextmanager
def _jwt_proxy(
    tmp_path_factory: pytest.TempPathFactory, general_settings: Mapping[str, JsonValue]
) -> Iterator[JwtProxy]:
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    directory: Final = tmp_path_factory.mktemp("jwt-session-key")
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "jwt_session_key.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **config,
                "general_settings": {
                    **config["general_settings"],
                    "enable_jwt_auth": True,
                    "litellm_jwtauth": {"user_id_jwt_field": "sub", "team_id_jwt_field": "team_id"},
                    **general_settings,
                },
            }
        )
    )

    with (
        gateway_from_environment() as base,
        wire_server(_jwks_of(signing_key)) as identity_provider,
        wire_server(_provider) as provider,
        owned_proxy(
            base,
            directory,
            {
                "JWT_PUBLIC_KEY_URL": identity_provider.url,
                "ANTHROPIC_API_BASE": provider.url,
                "ANTHROPIC_API_KEY": "synthetic-anthropic-key",
            },
            config=path,
        ) as owned,
    ):
        yield JwtProxy(owned, signing_key, provider)


@pytest.fixture(scope="module")
def jwt_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[JwtProxy]:
    with _jwt_proxy(tmp_path_factory, {}) as proxy:
        yield proxy


@pytest.fixture(scope="module")
def legacy_writer_jwt_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[JwtProxy]:
    with _jwt_proxy(tmp_path_factory, {"use_spend_logs_ledger": False}) as proxy:
        yield proxy


def _chat(proxy: Gateway, model: str, key: str, metadata: Mapping[str, JsonValue] | None = None) -> httpx.Response:
    return proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": f"jwt session key {uuid.uuid4().hex}"}],
            **({} if metadata is None else {"metadata": dict(metadata)}),
        },
        key=key,
    )


def _logged_key(proxy: Gateway, response: httpx.Response) -> JsonValue:
    assert response.status_code == 200, response.text
    rows: Final = eventually(
        lambda: proxy.rows('SELECT api_key FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (response.json()["id"],)),
        lambda values: len(values) == 1,
        seconds=70,
    )
    return rows[0]["api_key"]


def _logged_callers(proxy: Gateway, team: str) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: proxy.rows('SELECT "user", api_key FROM "LiteLLM_SpendLogs" WHERE team_id=%s', (team,)),
        lambda values: len(values) == 1,
        seconds=70,
        return_last_on_timeout=True,
    )


def _key_owners_in_team_activity(proxy: Gateway, team: str) -> dict[str, JsonValue]:
    today: Final = datetime.now(UTC)
    activity: Final = proxy.get(
        "/team/daily/activity",
        {
            "team_ids": team,
            "start_date": (today - timedelta(days=1)).strftime("%Y-%m-%d"),
            "end_date": (today + timedelta(days=1)).strftime("%Y-%m-%d"),
        },
    )
    days: Final = activity["results"]
    assert isinstance(days, list), activity
    return {
        key: object_value(object_value(entry)["metadata"])["user_id"]
        for day in days
        for key, entry in object_value(object_value(object_value(day)["breakdown"])["api_keys"]).items()
    }


def _assert_one_session_key_per_user(jwt_proxy: JwtProxy) -> None:
    proxy: Final = jwt_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        failing_model: Final = scenario.model(api_base=UNREACHABLE_BASE, cooldown_time=0)
        alice: Final = scenario.user(user_role="internal_user")
        bob: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(
            models=[model, failing_model],
            members_with_roles=[{"role": "user", "user_id": alice}, {"role": "user", "user_id": bob}],
        )
        alice_key: Final = f"jwt-session-{alice}"
        bob_key: Final = f"jwt-session-{bob}"

        assert _chat(proxy, model, jwt_proxy.token(team, alice)).status_code == 200
        assert _chat(proxy, model, jwt_proxy.token(team, bob)).status_code == 200
        failed: Final = _chat(proxy, failing_model, jwt_proxy.token(team, alice))
        assert failed.status_code >= 500, failed.text

        logged: Final = eventually(
            lambda: {
                (row["user"], row["status"]): row["api_key"]
                for row in proxy.rows(
                    'SELECT "user", status, api_key FROM "LiteLLM_SpendLogs" WHERE team_id=%s', (team,)
                )
            },
            lambda keys: len(keys) == 3,
            seconds=70,
        )
        assert logged == {(alice, "success"): alice_key, (alice, "failure"): alice_key, (bob, "success"): bob_key}

        daily: Final = eventually(
            lambda: {
                row["api_key"]: (row["succeeded"], row["failed"] > 0)
                for row in proxy.rows(
                    """SELECT api_key, sum(successful_requests)::int AS succeeded, sum(failed_requests)::int AS failed
                    FROM "LiteLLM_DailyTeamSpend" WHERE team_id=%s GROUP BY api_key""",
                    (team,),
                )
            },
            lambda totals: (
                sum(succeeded for succeeded, _ in totals.values()) == 2 and any(failed for _, failed in totals.values())
            ),
            seconds=70,
        )
        assert daily == {alice_key: (1, True), bob_key: (1, False)}

        assert _key_owners_in_team_activity(proxy, team) == {alice_key: alice, bob_key: bob}

        charged: Final = {
            row["user"]: row["spend"]
            for row in proxy.rows(
                'SELECT "user", sum(spend)::float8 AS spend FROM "LiteLLM_SpendLogs" WHERE team_id=%s GROUP BY "user"',
                (team,),
            )
        }
        assert charged[alice] > 0 and charged[bob] > 0, charged
        spent: Final = eventually(
            lambda: (
                {
                    row["user_id"]: row["spend"]
                    for row in proxy.rows(
                        'SELECT user_id, spend FROM "LiteLLM_UserTable" WHERE user_id IN (%s, %s)', (alice, bob)
                    )
                },
                proxy.rows('SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id=%s', (team,))[0]["spend"],
            ),
            lambda spends: spends == (pytest.approx(charged), pytest.approx(sum(charged.values()))),
            seconds=70,
            return_last_on_timeout=True,
        )
        assert spent == (pytest.approx(charged), pytest.approx(sum(charged.values())))


def test_jwt_requests_are_logged_under_one_session_key_per_user(jwt_proxy: JwtProxy) -> None:
    _assert_one_session_key_per_user(jwt_proxy)


def test_jwt_requests_are_logged_under_one_session_key_per_user_by_the_legacy_spend_writer(
    legacy_writer_jwt_proxy: JwtProxy,
) -> None:
    _assert_one_session_key_per_user(legacy_writer_jwt_proxy)


def _entrypoint_request(entrypoint: str, model: str) -> tuple[str, dict[str, JsonValue]]:
    prompt: Final = f"jwt session entrypoint {uuid.uuid4().hex}"
    chat: Final[dict[str, JsonValue]] = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    requests: Final[Mapping[str, tuple[str, dict[str, JsonValue]]]] = {
        "chat_stream": ("/v1/chat/completions", {**chat, "stream": True}),
        "messages": ("/v1/messages", {**chat, "max_tokens": 16}),
        "responses": ("/v1/responses", {"model": model, "input": prompt}),
        "embeddings": ("/v1/embeddings", {"model": model, "input": prompt}),
        "queue": ("/queue/chat/completions", {**chat, "priority": 0}),
        "anthropic_pass_through": (
            "/anthropic/v1/messages",
            {**chat, "model": ANTHROPIC_PASS_THROUGH_MODEL, "max_tokens": 16},
        ),
    }
    return requests[entrypoint]


@pytest.mark.parametrize(
    "entrypoint", ["chat_stream", "messages", "responses", "embeddings", "queue", "anthropic_pass_through"]
)
def test_each_entrypoint_logs_a_jwt_users_request_under_their_session_key(jwt_proxy: JwtProxy, entrypoint: str) -> None:
    proxy: Final = jwt_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=f"{jwt_proxy.provider.url}/v1")
        user: Final = scenario.user(
            user_role="proxy_admin" if entrypoint in ADMIN_ONLY_ENTRYPOINTS else "internal_user"
        )
        team: Final = scenario.team(
            models=[model, ANTHROPIC_PASS_THROUGH_MODEL], members_with_roles=[{"role": "user", "user_id": user}]
        )
        path, body = _entrypoint_request(entrypoint, model)

        response: Final = proxy.request("POST", path, body, key=jwt_proxy.token(team, user))

        assert response.status_code == 200, response.text
        assert _logged_callers(proxy, team) == [{"user": user, "api_key": f"jwt-session-{user}"}]


def test_a_jwt_users_mcp_tool_call_is_logged_under_their_session_key(jwt_proxy: JwtProxy) -> None:
    proxy: Final = jwt_proxy.gateway
    with mcp_peer() as peer, proxy.scenario() as scenario:
        alias: Final = f"jwtsession{uuid.uuid4().hex[:8]}"
        server: Final = register_mcp(scenario, peer, alias, auth_type="none")
        user: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(
            members_with_roles=[{"role": "user", "user_id": user}], object_permission={"mcp_servers": [server]}
        )

        called: Final = proxy.request(
            "POST",
            "/mcp-rest/tools/call",
            {"server_id": server, "name": f"{alias}-add", "arguments": {"a": 2, "b": 3}},
            key=jwt_proxy.token(team, user),
        )

        assert called.status_code == 200, called.text
        assert called.json()["isError"] is False, called.text
        assert _logged_callers(proxy, team) == [{"user": user, "api_key": f"jwt-session-{user}"}]


def test_request_metadata_cannot_move_a_row_under_another_users_session_key(jwt_proxy: JwtProxy) -> None:
    proxy: Final = jwt_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        alice: Final = scenario.user(user_role="internal_user")
        bob: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(
            models=[model],
            members_with_roles=[{"role": "user", "user_id": alice}, {"role": "user", "user_id": bob}],
        )
        virtual_key: Final = scenario.key(team_id=team, user_id=alice, models=[model])
        claims_bob: Final = {
            "user_api_key": f"jwt-session-{bob}",
            "user_api_key_hash": f"jwt-session-{bob}",
            "user_api_key_user_id": bob,
        }

        by_virtual_key: Final = _logged_key(proxy, _chat(proxy, model, virtual_key, claims_bob))
        by_jwt: Final = _logged_key(proxy, _chat(proxy, model, jwt_proxy.token(team, alice), claims_bob))

        assert by_virtual_key == sha256(virtual_key.encode()).hexdigest()
        assert by_jwt == f"jwt-session-{alice}"
        assert proxy.rows('SELECT request_id FROM "LiteLLM_SpendLogs" WHERE "user"=%s', (bob,)) == []


def test_callers_that_are_not_a_jwt_user_keep_their_logged_key(
    jwt_proxy: JwtProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
    proxy: Final = jwt_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        user: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(models=[model], members_with_roles=[{"role": "user", "user_id": user}])
        virtual_key: Final = scenario.key(team_id=team, user_id=user, models=[model])
        cli_session: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
            user_info=LiteLLM_UserTable(user_id=user, user_role="internal_user", teams=[team], models=[]),
            team_id=team,
            team_alias="cli-team",
        )

        assert _logged_key(proxy, _chat(proxy, model, jwt_proxy.token(team))) == ""
        assert _logged_key(proxy, _chat(proxy, model, virtual_key)) == sha256(virtual_key.encode()).hexdigest()
        assert _logged_key(proxy, _chat(proxy, model, cli_session)) == f"cli-session-{user}"


def test_a_jwt_user_is_logged_under_one_session_key_whether_rust_or_python_serves_the_request(
    tmp_path: Path, scenario: Scenario
) -> None:
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    alice: Final = scenario.user(user_role="internal_user")
    team: Final = scenario.team(members_with_roles=[{"role": "user", "user_id": alice}])
    alice_key: Final = f"jwt-session-{alice}"
    prompt: Final = {"model": "local", "max_tokens": 16, "messages": [{"role": "user", "content": "hello"}]}
    with (
        owned_redis(tmp_path) as redis,
        wire_server(_jwks_of(signing_key)) as identity_provider,
        wire_server(
            lambda _: Reply(body=message_json(f"msg_{uuid.uuid4().hex}", RUST_SERVED_MODEL, "ok"))
        ) as provider,
        forwarded_proxy(
            EntryPoint.LITELLM,
            {
                "model_list": [
                    {
                        "model_name": "local",
                        "litellm_params": {
                            "model": f"anthropic/{RUST_SERVED_MODEL}",
                            "api_base": provider.url,
                            "api_key": "local",
                        },
                    }
                ],
                "router_settings": {"redis_host": redis.host, "redis_port": redis.port},
                "general_settings": {
                    "proxy_batch_write_at": 2,
                    "database_url": "os.environ/DATABASE_URL",
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "enable_jwt_auth": True,
                    "litellm_jwtauth": {"user_id_jwt_field": "sub", "team_id_jwt_field": "team_id"},
                },
            },
            tmp_path,
            environment={
                "DATABASE_URL": plaintext_database_url(os.environ["DATABASE_URL"]),
                "REDIS_HOST": redis.host,
                "REDIS_PORT": str(redis.port),
                "JWT_PUBLIC_KEY_URL": identity_provider.url,
            },
        ) as proxy,
        httpx.Client(
            base_url=proxy.url,
            timeout=30,
            trust_env=False,
            headers={"Authorization": f"Bearer {_signed_token(signing_key, team, alice)}"},
        ) as client,
    ):
        from_rust: Final = client.post("/v1/messages", json=prompt)
        from_python: Final = client.post("/v1/chat/completions", json=prompt)
        assert (from_rust.status_code, from_python.status_code) == (200, 200), (from_rust.text, from_python.text)
        assert from_rust.headers["x-litellm-gateway"] == "rust"
        assert from_python.headers["x-litellm-gateway"].startswith("python;")
        logged: Final = eventually(
            lambda: {
                row["call_type"]: row["api_key"]
                for row in scenario.gateway.rows(
                    'SELECT call_type, api_key FROM "LiteLLM_SpendLogs" WHERE "user"=%s', (alice,)
                )
            },
            lambda keys: len(keys) == 2,
            seconds=90,
            return_last_on_timeout=True,
        )
        rolled_up: Final = eventually(
            lambda: {
                row["api_key"]: row["succeeded"]
                for row in scenario.gateway.rows(
                    """SELECT api_key, sum(successful_requests)::int AS succeeded
                    FROM "LiteLLM_DailyTeamSpend" WHERE team_id=%s GROUP BY api_key""",
                    (team,),
                )
            },
            lambda totals: sum(totals.values()) == 2,
            seconds=90,
            return_last_on_timeout=True,
        )
    assert logged == {"anthropic_messages": alice_key, "acompletion": alice_key}
    assert rolled_up == {alice_key: 2}
