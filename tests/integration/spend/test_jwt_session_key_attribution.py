import hashlib
import json
import os
import secrets
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from itertools import chain
from pathlib import Path
from typing import Final, TypeAlias

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, eventually, gateway_from_environment, list_value, object_value
from integration._support.mcp import mcp_peer, register_mcp
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

from litellm.proxy._types import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

pytestmark: Final = pytest.mark.shares_worker_state

KEY_ID: Final = "integration-jwt-signing-key"
UNREACHABLE_BASE: Final = "http://127.0.0.1:9/v1"
ANTHROPIC_PASS_THROUGH_MODEL: Final = "claude-sonnet-5-5"
ADMIN_ONLY_ENTRYPOINTS: Final = frozenset({"queue"})
CUSTOM_AUTH_DOUBLE: Final = """
import os

from fastapi import Request

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth


async def user_api_key_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
    if api_key == os.environ["LITELLM_MASTER_KEY"]:
        return UserAPIKeyAuth(api_key=api_key, user_role=LitellmUserRoles.PROXY_ADMIN)
    _, team_id, user_id, own_key, own_token = api_key.split(":")
    return UserAPIKeyAuth(
        team_id=team_id, user_id=user_id or None, api_key=own_key or None, token=own_token or None
    )
"""

SendChat: TypeAlias = Callable[[str, str, str], httpx.Response]


@dataclass(frozen=True, slots=True)
class JwtProxy:
    gateway: Gateway
    signing_key: rsa.RSAPrivateKey
    provider: Wire

    def token(self, team_id: str, subject: str | None = None) -> str:
        now: Final = int(time.time())
        return jwt.encode(
            {"team_id": team_id, "iat": now, "exp": now + 300, **({} if subject is None else {"sub": subject})},
            self.signing_key,
            algorithm="RS256",
            headers={"kid": KEY_ID},
        )


@dataclass(frozen=True, slots=True)
class CustomAuthProxy:
    gateway: Gateway
    provider: Wire

    def token(self, team_id: str, subject: str | None = None, own_key: str = "", own_token: str = "") -> str:
        return f"custom:{team_id}:{subject or ''}:{own_key}:{own_token}"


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


def _config_with(directory: Path, general_settings: Mapping[str, JsonValue]) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "jwt_session_key.yaml"
    path.write_text(yaml.safe_dump({**config, "general_settings": {**config["general_settings"], **general_settings}}))
    return path


@contextmanager
def _jwt_proxy(
    tmp_path_factory: pytest.TempPathFactory, general_settings: Mapping[str, JsonValue]
) -> Iterator[JwtProxy]:
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key()))
    directory: Final = tmp_path_factory.mktemp("jwt-session-key")
    path: Final = _config_with(
        directory,
        {
            "enable_jwt_auth": True,
            "litellm_jwtauth": {"user_id_jwt_field": "sub", "team_id_jwt_field": "team_id"},
            **general_settings,
        },
    )

    def jwks(request: Request) -> Reply:
        assert request.method == "GET", request
        return Reply(body=json.dumps({"keys": [{**public_jwk, "kid": KEY_ID}]}).encode())

    with (
        gateway_from_environment() as base,
        wire_server(jwks) as identity_provider,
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


@contextmanager
def _custom_auth_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[CustomAuthProxy]:
    directory: Final = tmp_path_factory.mktemp("custom-auth-session-key")
    (directory / "session_key_custom_auth.py").write_text(CUSTOM_AUTH_DOUBLE)
    config: Final = _config_with(directory, {"custom_auth": "session_key_custom_auth.user_api_key_auth"})
    with (
        gateway_from_environment() as base,
        wire_server(_provider) as provider,
        owned_proxy(
            base,
            directory,
            {"ANTHROPIC_API_BASE": provider.url, "ANTHROPIC_API_KEY": "synthetic-anthropic-key"},
            config=config,
        ) as owned,
    ):
        yield CustomAuthProxy(owned, provider)


@pytest.fixture(scope="module", params=["jwt", "custom_auth"])
def keyless_proxy(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[JwtProxy | CustomAuthProxy]:
    booted: Final = _jwt_proxy(tmp_path_factory, {}) if request.param == "jwt" else _custom_auth_proxy(tmp_path_factory)
    with booted as proxy:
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
    keys_by_day: Final = (object_value(object_value(object_value(day)["breakdown"])["api_keys"]) for day in days)
    entries: Final = chain.from_iterable(keys.items() for keys in keys_by_day)
    return {key: object_value(object_value(entry)["metadata"])["user_id"] for key, entry in entries}


def _chat_with_a_token(proxy: JwtProxy | CustomAuthProxy) -> SendChat:
    return lambda model, team, user: _chat(proxy.gateway, model, proxy.token(team, user))


def _assert_one_session_key_per_user(proxy: Gateway, send: SendChat) -> None:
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

        assert send(model, team, alice).status_code == 200
        assert send(model, team, bob).status_code == 200
        failed: Final = send(failing_model, team, alice)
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


def test_requests_without_a_key_are_logged_under_one_session_key_per_user(
    keyless_proxy: JwtProxy | CustomAuthProxy,
) -> None:
    _assert_one_session_key_per_user(keyless_proxy.gateway, _chat_with_a_token(keyless_proxy))


def test_trusted_header_logins_are_logged_under_one_session_key_per_user(tmp_path: Path) -> None:
    config: Final = _config_with(
        tmp_path,
        {
            "enable_oauth2_proxy_auth": True,
            "trusted_proxy_ranges": ["127.0.0.1/32"],
            "oauth2_config_mappings": {"user_id": "x-auth-user", "team_id": "x-auth-team"},
        },
    )
    with gateway_from_environment() as admin, owned_proxy(admin, tmp_path, {}, config=config) as header_proxy:

        def send(model: str, team: str, user: str) -> httpx.Response:
            identity: Final = {"x-auth-user": user, "x-auth-team": team}
            _ = eventually(
                lambda: header_proxy.request("GET", "/v1/models", headers=identity),
                lambda listed: listed.status_code == 200 and model in listed.text,
                seconds=70,
            )
            return header_proxy.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": f"trusted header {uuid.uuid4().hex}"}]},
                headers=identity,
            )

        _assert_one_session_key_per_user(admin, send)


def test_jwt_requests_are_logged_under_one_session_key_per_user_by_the_legacy_spend_writer(
    legacy_writer_jwt_proxy: JwtProxy,
) -> None:
    _assert_one_session_key_per_user(legacy_writer_jwt_proxy.gateway, _chat_with_a_token(legacy_writer_jwt_proxy))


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
def test_each_entrypoint_logs_a_request_without_a_key_under_the_users_session_key(
    keyless_proxy: JwtProxy | CustomAuthProxy, entrypoint: str
) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=f"{keyless_proxy.provider.url}/v1")
        user: Final = scenario.user(
            user_role="proxy_admin" if entrypoint in ADMIN_ONLY_ENTRYPOINTS else "internal_user"
        )
        team: Final = scenario.team(
            models=[model, ANTHROPIC_PASS_THROUGH_MODEL], members_with_roles=[{"role": "user", "user_id": user}]
        )
        path, body = _entrypoint_request(entrypoint, model)

        response: Final = proxy.request("POST", path, body, key=keyless_proxy.token(team, user))

        assert response.status_code == 200, response.text
        assert _logged_callers(proxy, team) == [{"user": user, "api_key": f"jwt-session-{user}"}]


def test_an_mcp_tool_call_without_a_key_is_logged_under_the_users_session_key(
    keyless_proxy: JwtProxy | CustomAuthProxy,
) -> None:
    proxy: Final = keyless_proxy.gateway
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
            key=keyless_proxy.token(team, user),
        )

        assert called.status_code == 200, called.text
        assert called.json()["isError"] is False, called.text
        assert _logged_callers(proxy, team) == [{"user": user, "api_key": f"jwt-session-{user}"}]


@pytest.mark.parametrize("keyless_proxy", ["jwt"], indirect=True)
def test_request_metadata_cannot_move_a_row_under_another_users_session_key(keyless_proxy: JwtProxy) -> None:
    proxy: Final = keyless_proxy.gateway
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
        by_jwt: Final = _logged_key(proxy, _chat(proxy, model, keyless_proxy.token(team, alice), claims_bob))

        assert by_virtual_key == sha256(virtual_key.encode()).hexdigest()
        assert by_jwt == f"jwt-session-{alice}"
        assert proxy.rows('SELECT request_id FROM "LiteLLM_SpendLogs" WHERE "user"=%s', (bob,)) == []


@pytest.mark.parametrize("keyless_proxy", ["jwt"], indirect=True)
def test_callers_that_are_not_a_jwt_user_keep_their_logged_key(
    keyless_proxy: JwtProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
    proxy: Final = keyless_proxy.gateway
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

        assert _logged_key(proxy, _chat(proxy, model, keyless_proxy.token(team))) == ""
        assert _logged_key(proxy, _chat(proxy, model, virtual_key)) == sha256(virtual_key.encode()).hexdigest()
        assert _logged_key(proxy, _chat(proxy, model, cli_session)) == f"cli-session-{user}"


@pytest.mark.parametrize("keyless_proxy", ["custom_auth"], indirect=True)
def test_custom_auth_callers_with_their_own_key_or_no_user_keep_their_logged_key(
    keyless_proxy: CustomAuthProxy,
) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        user: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(models=[model], members_with_roles=[{"role": "user", "user_id": user}])
        own_key: Final = f"partner-{uuid.uuid4().hex}"

        with_a_key: Final = _logged_key(proxy, _chat(proxy, model, keyless_proxy.token(team, user, own_key)))
        without_a_user: Final = _logged_key(proxy, _chat(proxy, model, keyless_proxy.token(team)))

        assert with_a_key == sha256(own_key.encode()).hexdigest()
        assert without_a_user == ""


@pytest.mark.parametrize("keyless_proxy", ["custom_auth"], indirect=True)
def test_a_custom_auth_user_with_only_a_token_is_logged_under_the_users_session_key(
    keyless_proxy: CustomAuthProxy,
) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        user: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(models=[model], members_with_roles=[{"role": "user", "user_id": user}])
        own_token: Final = sha256(uuid.uuid4().bytes).hexdigest()

        logged: Final = _logged_key(proxy, _chat(proxy, model, keyless_proxy.token(team, user, own_token=own_token)))

        assert logged == f"jwt-session-{user}"


def _chat_in_shared_rollups(proxy: Gateway, model: str, token: str, run: str) -> None:
    sent: Final = proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": f"shared rollup {uuid.uuid4().hex}"}],
            "user": f"customer-{run}",
            "metadata": {"tags": [f"tag-{run}"]},
        },
        key=token,
    )
    assert sent.status_code == 200, sent.text


@pytest.mark.parametrize("keyless_proxy", ["custom_auth"], indirect=True)
def test_shared_rollups_keep_users_whose_session_key_and_model_join_to_the_same_text_apart(
    keyless_proxy: CustomAuthProxy,
) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        run: Final = uuid.uuid4().hex
        jane: Final = scenario.user(user_id=f"jane-{run}", user_role="internal_user")
        jane_claude: Final = scenario.user(user_id=f"jane-{run}_claude", user_role="internal_user")
        model_of: Final = {
            jane: scenario.model(model="claude_haiku", custom_llm_provider="openai"),
            jane_claude: scenario.model(model="haiku", custom_llm_provider="openai"),
        }
        team: Final = scenario.team(
            models=list(model_of.values()), members_with_roles=[{"role": "user", "user_id": user} for user in model_of]
        )

        for user, model in tuple(model_of.items()) * 3:
            _chat_in_shared_rollups(proxy, model, keyless_proxy.token(team, user), run)

        rows: Final = eventually(
            lambda: proxy.rows(
                """SELECT 'tag' AS rollup, api_key, model, sum(api_requests)::int AS requests
                FROM "LiteLLM_DailyTagSpend" WHERE tag=%s GROUP BY api_key, model
                UNION ALL
                SELECT 'customer', api_key, model, sum(api_requests)::int
                FROM "LiteLLM_DailyEndUserSpend" WHERE end_user_id=%s GROUP BY api_key, model""",
                (f"tag-{run}", f"customer-{run}"),
            ),
            lambda found: sum(row["requests"] for row in found) == 12,
            seconds=70,
        )

        assert {(row["rollup"], row["api_key"], row["model"]): row["requests"] for row in rows} == {
            ("tag", f"jwt-session-{jane}", "claude_haiku"): 3,
            ("tag", f"jwt-session-{jane_claude}", "haiku"): 3,
            ("customer", f"jwt-session-{jane}", "claude_haiku"): 3,
            ("customer", f"jwt-session-{jane_claude}", "haiku"): 3,
        }


PER_USER_ANALYTICS_AGENT: Final = "jwtcli/1.2.3"
SESSION_KEY_ROLLUPS: Final = """SELECT 'tag' AS rollup, api_key, tag AS entity, sum(api_requests)::int AS requests
FROM "LiteLLM_DailyTagSpend" WHERE api_key IN (%s, %s) GROUP BY api_key, tag
UNION ALL
SELECT 'user', api_key, user_id, sum(api_requests)::int
FROM "LiteLLM_DailyUserSpend" WHERE api_key IN (%s, %s) GROUP BY api_key, user_id"""


def _per_user_analytics(proxy: Gateway, users: frozenset[str], params: Mapping[str, str]) -> dict[str, JsonValue]:
    response: Final = proxy.request("GET", "/tag/user-agent/per-user-analytics", params={"page_size": "1000", **params})
    assert response.status_code == 200, response.text
    return {row["user_id"]: row for row in response.json()["results"] if row["user_id"] in users}


def test_per_user_analytics_lists_each_user_without_a_key_under_their_own_user_id(
    keyless_proxy: JwtProxy | CustomAuthProxy,
) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        alice: Final = scenario.user(user_role="internal_user", user_email=f"alice-{uuid.uuid4().hex}@example.com")
        bob: Final = scenario.user(user_role="internal_user", user_email=f"bob-{uuid.uuid4().hex}@example.com")
        hashed_key_user: Final = scenario.user(user_id=secrets.token_hex(300), user_role="internal_user")
        team: Final = scenario.team(
            models=[model],
            members_with_roles=[{"role": "user", "user_id": user} for user in (alice, bob, hashed_key_user)],
        )
        sent: Final = {
            user: [
                proxy.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": model, "messages": [{"role": "user", "content": f"per user {uuid.uuid4().hex}"}]},
                    key=keyless_proxy.token(team, user),
                    headers={"User-Agent": PER_USER_ANALYTICS_AGENT},
                )
                for _ in range(requests)
            ]
            for user, requests in ((alice, 2), (bob, 1))
        }
        assert {user: [response.status_code for response in responses] for user, responses in sent.items()} == {
            alice: [200, 200],
            bob: [200],
        }, {user: [response.text for response in responses] for user, responses in sent.items()}
        hashed_user_id: Final = f"sha256:{hashlib.sha256(hashed_key_user.encode()).hexdigest()}"
        hashed_key_call: Final = proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"per user {uuid.uuid4().hex}"}]},
            key=keyless_proxy.token(team, hashed_key_user),
            headers={"User-Agent": PER_USER_ANALYTICS_AGENT},
        )
        assert hashed_key_call.status_code == 200, hashed_key_call.text
        eventually(
            lambda: proxy.rows(
                """SELECT api_key FROM "LiteLLM_DailyTagSpend" WHERE api_key = %s
                UNION ALL SELECT api_key FROM "LiteLLM_DailyUserSpend" WHERE api_key = %s""",
                (f"jwt-session-{hashed_user_id}",) * 2,
            ),
            lambda found: len(found) >= 3,
            seconds=70,
        )
        session_keys: Final = (f"jwt-session-{alice}", f"jwt-session-{bob}")
        rollups: Final = eventually(
            lambda: {
                (row["rollup"], row["api_key"], row["entity"]): row["requests"]
                for row in proxy.rows(SESSION_KEY_ROLLUPS, session_keys * 2)
            },
            lambda found: sum(found.values()) == 9,
            seconds=70,
            return_last_on_timeout=True,
        )
        assert rollups == {
            ("tag", session_keys[0], "User-Agent: jwtcli"): 2,
            ("tag", session_keys[0], f"User-Agent: {PER_USER_ANALYTICS_AGENT}"): 2,
            ("user", session_keys[0], alice): 2,
            ("tag", session_keys[1], "User-Agent: jwtcli"): 1,
            ("tag", session_keys[1], f"User-Agent: {PER_USER_ANALYTICS_AGENT}"): 1,
            ("user", session_keys[1], bob): 1,
        }
        emails: Final = {
            row["user_id"]: row["user_email"]
            for row in proxy.rows(
                'SELECT user_id, user_email FROM "LiteLLM_UserTable" WHERE user_id IN (%s, %s)', (alice, bob)
            )
        }
        expected: Final = {
            user: {
                "user_id": user,
                "user_email": emails[user],
                "user_agent": "User-Agent: jwtcli",
                "successful_requests": len(responses),
                "failed_requests": 0,
                "total_requests": len(responses),
                "total_tokens": sum(response.json()["usage"]["total_tokens"] for response in responses),
                "spend": pytest.approx(
                    sum(float(response.headers["x-litellm-response-cost"]) for response in responses)
                ),
            }
            for user, responses in sent.items()
        }

        assert _per_user_analytics(proxy, frozenset(sent), {}) == expected
        assert _per_user_analytics(proxy, frozenset(sent), {"tag_filters": "User-Agent: jwtcli"}) == expected
        long_user_ids: Final = frozenset({hashed_key_user, hashed_user_id})
        assert _requests_by_user(proxy, long_user_ids, {}) == {hashed_key_user: 1}
        assert _requests_by_user(proxy, long_user_ids, {"tag_filters": "User-Agent: jwtcli"}) == {hashed_key_user: 1}


def test_a_user_with_a_key_and_keyless_requests_is_one_active_user_with_the_combined_usage(
    keyless_proxy: JwtProxy | CustomAuthProxy,
) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        key_user: Final = scenario.user(user_role="internal_user")
        both_user: Final = scenario.user(user_role="internal_user")
        keyless_user: Final = scenario.user(user_role="internal_user")
        hashed_key_user: Final = scenario.user(user_id=secrets.token_hex(300), user_role="internal_user")
        users: Final = (key_user, both_user, keyless_user, hashed_key_user)
        team: Final = scenario.team(
            models=[model], members_with_roles=[{"role": "user", "user_id": user} for user in users]
        )
        virtual_keys: Final = {
            user: scenario.key(team_id=team, user_id=user, models=[model]) for user in (key_user, both_user)
        }
        credentials: Final = (
            *(
                keyless_proxy.token(team, user, key) if isinstance(keyless_proxy, CustomAuthProxy) else key
                for user, key in virtual_keys.items()
            ),
            *(
                keyless_proxy.token(team, user)
                for user in (both_user, both_user, keyless_user, keyless_user, hashed_key_user)
            ),
        )
        agent: Final = f"activecli{uuid.uuid4().hex}"
        tag: Final = f"User-Agent: {agent}"
        sent: Final = [
            proxy.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": f"active user {uuid.uuid4().hex}"}]},
                key=credential,
                headers={"User-Agent": f"{agent}/1.2.3"},
            )
            for credential in credentials
        ]
        assert [response.status_code for response in sent] == [200] * 7, [response.text for response in sent]
        requests_by_key: Final = eventually(
            lambda: {
                row["api_key"]: row["requests"]
                for row in proxy.rows(
                    'SELECT api_key, sum(api_requests)::int AS requests FROM "LiteLLM_DailyTagSpend" '
                    "WHERE tag = %s GROUP BY api_key",
                    (tag,),
                )
            },
            lambda found: sum(found.values()) == 7,
            seconds=70,
            return_last_on_timeout=True,
        )
        assert requests_by_key == {
            sha256(virtual_keys[key_user].encode()).hexdigest(): 1,
            sha256(virtual_keys[both_user].encode()).hexdigest(): 1,
            f"jwt-session-{both_user}": 2,
            f"jwt-session-{keyless_user}": 2,
            f"jwt-session-sha256:{sha256(hashed_key_user.encode()).hexdigest()}": 1,
        }

        listed: Final = _per_user_analytics(proxy, frozenset(users), {"tag_filters": tag})
        assert {user: object_value(row)["total_requests"] for user, row in listed.items()} == {
            key_user: 1,
            both_user: 3,
            keyless_user: 2,
            hashed_key_user: 1,
        }
        assert _user_counts(proxy, tag) == {"/tag/dau": [4], "/tag/wau": [4], "/tag/mau": [4], "/tag/summary": [4]}


def _user_counts(proxy: Gateway, tag: str) -> dict[str, list[JsonValue]]:
    today: Final = datetime.now(UTC)
    dates: Final = {
        "start_date": (today - timedelta(days=1)).strftime("%Y-%m-%d"),
        "end_date": (today + timedelta(days=1)).strftime("%Y-%m-%d"),
    }
    return {
        path: [
            object_value(row)[column] for row in list_value(proxy.get(path, {"tag_filters": tag, **params})["results"])
        ]
        for path, column, params in (
            ("/tag/dau", "active_users", {}),
            ("/tag/wau", "active_users", {}),
            ("/tag/mau", "active_users", {}),
            ("/tag/summary", "unique_users", dates),
        )
    }


def _send_tagged(proxy: Gateway, model: str, credentials: tuple[str, ...]) -> str:
    agent: Final = f"cli{uuid.uuid4().hex}"
    sent: Final = [
        proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"tagged {uuid.uuid4().hex}"}]},
            key=credential,
            headers={"User-Agent": f"{agent}/1.2.3"},
        )
        for credential in credentials
    ]
    assert [response.status_code for response in sent] == [200] * len(sent), [response.text for response in sent]
    tag: Final = f"User-Agent: {agent}"
    eventually(
        lambda: proxy.rows(
            """SELECT (SELECT sum(api_requests)::int FROM "LiteLLM_DailyTagSpend" WHERE tag = %s) AS by_tag,
            (SELECT sum(api_requests)::int FROM "LiteLLM_DailyUserSpend" WHERE model_group = %s) AS by_user""",
            (tag, model),
        ),
        lambda rows: rows == [{"by_tag": len(sent), "by_user": len(sent)}],
        seconds=70,
    )
    return tag


def _requests_by_user(proxy: Gateway, users: frozenset[str], params: Mapping[str, str]) -> dict[str, JsonValue]:
    return {
        user: object_value(row)["total_requests"] for user, row in _per_user_analytics(proxy, users, params).items()
    }


@pytest.mark.parametrize("keyless_proxy", ["jwt"], indirect=True)
def test_a_lite_login_user_is_listed_and_counted_as_active(
    keyless_proxy: JwtProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        user: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(models=[model], members_with_roles=[{"role": "user", "user_id": user}])
        session: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
            user_info=LiteLLM_UserTable(user_id=user, user_role="internal_user", teams=[team], models=[]),
            team_id=team,
            team_alias="cli-team",
        )

        tag: Final = _send_tagged(proxy, model, (session, session, keyless_proxy.token(team, user)))

        assert _requests_by_user(proxy, frozenset({user}), {"tag_filters": tag}) == {user: 3}
        assert _user_counts(proxy, tag) == {"/tag/dau": [1], "/tag/wau": [1], "/tag/mau": [1], "/tag/summary": [1]}


@pytest.mark.parametrize("keyless_proxy", ["custom_auth"], indirect=True)
def test_users_whose_auth_hook_returns_its_own_key_are_listed_and_counted_as_active(
    keyless_proxy: CustomAuthProxy,
) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        alice: Final = scenario.user(user_role="internal_user")
        bob: Final = scenario.user(user_role="internal_user")
        users: Final = frozenset({alice, bob})
        team: Final = scenario.team(
            models=[model], members_with_roles=[{"role": "user", "user_id": user} for user in (alice, bob)]
        )
        own: Final = {user: keyless_proxy.token(team, user, f"partner-{uuid.uuid4().hex}") for user in (alice, bob)}

        tag: Final = _send_tagged(proxy, model, (own[alice], own[alice], own[bob]))

        assert _requests_by_user(proxy, users, {"tag_filters": tag}) == {alice: 2, bob: 1}
        assert _requests_by_user(proxy, users, {}) == {alice: 2, bob: 1}
        assert _user_counts(proxy, tag) == {"/tag/dau": [2], "/tag/wau": [2], "/tag/mau": [2], "/tag/summary": [2]}


@pytest.mark.parametrize("keyless_proxy", ["custom_auth"], indirect=True)
def test_users_sharing_one_key_are_listed_with_their_own_totals_and_never_with_each_others(
    keyless_proxy: CustomAuthProxy,
) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        alice: Final = scenario.user(user_role="internal_user")
        bob: Final = scenario.user(user_role="internal_user")
        users: Final = frozenset({alice, bob})
        team: Final = scenario.team(
            models=[model], members_with_roles=[{"role": "user", "user_id": user} for user in (alice, bob)]
        )
        shared_key: Final = f"partner-{uuid.uuid4().hex}"
        shared: Final = {user: keyless_proxy.token(team, user, shared_key) for user in (alice, bob)}

        tag: Final = _send_tagged(proxy, model, (shared[alice], shared[bob], shared[bob]))

        assert _requests_by_user(proxy, users, {}) == {alice: 1, bob: 2}
        assert _requests_by_user(proxy, users, {"tag_filters": tag}) == {}


@pytest.mark.parametrize("keyless_proxy", ["custom_auth"], indirect=True)
def test_a_user_without_tags_is_not_listed_because_someone_else_tagged_requests_on_the_same_key(
    keyless_proxy: CustomAuthProxy,
) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        model: Final = scenario.model()
        alice: Final = scenario.user(user_role="internal_user")
        bob: Final = scenario.user(user_role="internal_user")
        other_model: Final = scenario.model()
        team: Final = scenario.team(
            models=[model, other_model],
            members_with_roles=[{"role": "user", "user_id": user} for user in (alice, bob)],
        )
        shared_key: Final = f"partner-{uuid.uuid4().hex}"
        untagged: Final = proxy.client.send(
            httpx.Request(
                "POST",
                proxy.client.base_url.join("/v1/chat/completions"),
                json={"model": model, "messages": [{"role": "user", "content": "no user agent"}]},
                headers={"Authorization": f"Bearer {keyless_proxy.token(team, bob, shared_key)}"},
            )
        )
        assert untagged.status_code == 200, untagged.text
        eventually(
            lambda: proxy.rows('SELECT user_id FROM "LiteLLM_DailyUserSpend" WHERE user_id = %s', (bob,)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )

        _send_tagged(proxy, other_model, (keyless_proxy.token(team, alice, shared_key),))

        assert _requests_by_user(proxy, frozenset({alice, bob}), {}) == {alice: 1}


@pytest.mark.parametrize("keyless_proxy", ["custom_auth"], indirect=True)
def test_a_very_long_user_id_does_not_drop_the_daily_rows_flushed_with_it(keyless_proxy: CustomAuthProxy) -> None:
    proxy: Final = keyless_proxy.gateway
    with proxy.scenario() as scenario:
        long_user: Final = scenario.user(user_id=secrets.token_hex(1200), user_role="internal_user")
        key_user: Final = scenario.user(user_id=f"key-user-{uuid.uuid4().hex}", user_role="internal_user")
        model: Final = scenario.model()
        team: Final = scenario.team(
            models=[model], members_with_roles=[{"role": "user", "user_id": user} for user in (long_user, key_user)]
        )

        for _ in range(3):
            assert _chat(proxy, model, keyless_proxy.token(team, long_user)).status_code == 200
            assert _chat(proxy, model, keyless_proxy.token(team, key_user)).status_code == 200

        rows: Final = eventually(
            lambda: proxy.rows(
                """SELECT user_id, min(api_key) AS api_key, sum(api_requests)::int AS requests FROM "LiteLLM_DailyUserSpend"
                WHERE user_id IN (%s, %s) GROUP BY user_id""",
                (long_user, key_user),
            ),
            lambda found: sum(row["requests"] for row in found) == 6,
            seconds=70,
        )

        assert {row["user_id"]: row["requests"] for row in rows} == {long_user: 3, key_user: 3}
        assert next(row["api_key"] for row in rows if row["user_id"] == long_user) == (
            f"jwt-session-sha256:{hashlib.sha256(long_user.encode()).hexdigest()}"
        )
