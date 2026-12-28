import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from uuid import uuid4

import httpx2 as httpx
import jwt
import psutil
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from litellm.proxy.auth.auth_exception_handler import DB_UNAVAILABLE_FALLBACK_USER_ID
from litellm.proxy.utils import hash_token
from tests.integration._support.anthropic_sse import message_json
from tests.integration._support.client import Gateway, eventually, string_value
from tests.integration._support.database import scratch_database
from tests.integration._support.database_relay import database_relay, plaintext_database_url
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import DB_PUSH
from tests.integration._support.redis_process import owned_redis
from tests.integration._support.rust_forward import MASTER_KEY, EntryPoint, forwarded_proxy
from tests.integration._support.wire import Reply, wire_server

TRUSTED_BALANCER: Final = "127.0.0.3"
CLIENT: Final = "127.0.0.2"
JWKS_KEY_ID: Final = "rust-forward-jwt-signing-key"


@dataclass(frozen=True, slots=True)
class Caller:
    connects_from: str
    forwarded_for: str
    resolved_ip: str


CALLERS: Final = (
    Caller(CLIENT, "1.2.3.4", resolved_ip=CLIENT),
    Caller(TRUSTED_BALANCER, "203.0.113.9", resolved_ip="203.0.113.9"),
    Caller(CLIENT, f"203.0.113.9, {TRUSTED_BALANCER}", resolved_ip=CLIENT),
)


def _client(url: str, local_address: str) -> httpx.Client:
    return httpx.Client(
        base_url=url, transport=httpx.HTTPTransport(local_address=local_address), trust_env=False, timeout=5
    )


def _resolved_ip(url: str, caller: Caller) -> str:
    with _client(url, caller.connects_from) as client:
        response: Final = client.get(
            "/v1/mcp/network/client-ip",
            headers={"Authorization": f"Bearer {MASTER_KEY}", "X-Forwarded-For": caller.forwarded_for},
        )
    assert response.status_code == 200, response.text
    return response.json()["ip"]


@pytest.mark.parametrize("server_arguments", [(), ("--run_gunicorn",)])
def test_only_the_trusted_balancer_can_name_the_client_ip_behind_rust(
    tmp_path: Path, server_arguments: tuple[str, ...]
) -> None:
    metrics_port: Final = allocate_port()
    with forwarded_proxy(
        EntryPoint.LITELLM,
        {
            "model_list": [],
            "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY", "use_x_forwarded_for": False},
        },
        tmp_path,
        ("--prometheus_metrics_port", str(metrics_port), *server_arguments),
        {"FORWARDED_ALLOW_IPS": TRUSTED_BALANCER},
    ) as proxy:
        with _client(f"http://{CLIENT}:{metrics_port}", CLIENT) as external:
            metrics: Final = external.get("/metrics", follow_redirects=True)
        assert metrics.status_code == 200, metrics.text
        assert tuple(_resolved_ip(proxy.url, caller) for caller in CALLERS) == tuple(
            caller.resolved_ip for caller in CALLERS
        )


@pytest.mark.parametrize("server_arguments", [("--no-proxy-headers",), ("--forwarded-allow-ips", "127.0.0.1")])
def test_gateway_launcher_logs_the_real_client_address_behind_rust(
    tmp_path: Path, server_arguments: tuple[str, ...]
) -> None:
    with forwarded_proxy(
        EntryPoint.GATEWAY,
        {"model_list": [], "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY"}},
        tmp_path,
        server_arguments,
    ) as proxy:
        with _client(proxy.url, CLIENT) as external:
            response: Final = external.get(
                "/health/liveliness?client-ip-proof", headers={"X-Forwarded-For": "198.51.100.10"}
            )
        assert response.status_code == 200, response.text
        logged: Final = eventually(
            lambda: tuple(
                line for line in proxy.log.read_text().splitlines() if "GET /health/liveliness?client-ip-proof " in line
            ),
            bool,
            seconds=10,
        )
    assert len(logged) == 1 and f"{CLIENT}:" in logged[0], logged


@pytest.mark.parametrize("entry_point", list(EntryPoint), ids=[entry_point.name for entry_point in EntryPoint])
def test_the_python_child_is_started_with_the_supervisors_own_command(tmp_path: Path, entry_point: EntryPoint) -> None:
    with forwarded_proxy(
        entry_point,
        {"model_list": [], "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY"}},
        tmp_path,
    ):
        supervisor: Final = next(
            started for started in psutil.Process().children() if entry_point.value in started.cmdline()
        )
        own_command: Final = supervisor.cmdline()[1:]
        python_children: Final = [
            child.cmdline()[1:] for child in supervisor.children() if entry_point.value in child.cmdline()
        ]
    assert "-I" in own_command
    assert [child[: len(own_command)] for child in python_children] == [own_command]


def test_messages_uses_the_outage_fallback_for_an_issued_key_on_its_first_request(tmp_path: Path) -> None:
    deployment: Final = uuid4().hex
    requested_key: Final = f"sk-{uuid4().hex}"
    model: Final = "claude-haiku-5-5"
    body: Final = {"model": "local", "max_tokens": 12, "messages": [{"role": "user", "content": "hello"}]}
    with (
        scratch_database("rust_outage") as database_url,
        owned_redis(tmp_path) as redis,
        database_relay(database_url, hash_token(requested_key).encode(), outage_seconds=30) as (relay, url),
        wire_server(lambda _: Reply(body=message_json(f"msg_{uuid4().hex}", model, "ok"))) as provider,
        forwarded_proxy(
            EntryPoint.LITELLM,
            {
                "model_list": [
                    {
                        "model_name": "local",
                        "litellm_params": {"model": f"anthropic/{model}", "api_base": provider.url, "api_key": "local"},
                        "model_info": {"id": deployment},
                    }
                ],
                "litellm_settings": {"enable_redis_auth_cache": True},
                "router_settings": {"redis_host": redis.host, "redis_port": redis.port},
                "general_settings": {
                    "allow_requests_on_db_unavailable": True,
                    "database_connection_timeout": 1,
                    "proxy_batch_write_at": 2,
                    "database_url": "os.environ/DATABASE_URL",
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                },
            },
            tmp_path,
            DB_PUSH,
            environment={
                "DATABASE_URL": plaintext_database_url(url),
                "REDIS_HOST": redis.host,
                "REDIS_PORT": str(redis.port),
            },
        ) as proxy,
        httpx.Client(base_url=proxy.url, timeout=30, trust_env=False) as client,
    ):
        gateway: Final = Gateway(client, MASTER_KEY, provider.url, database_url)
        cold_key: Final = string_value(gateway.post("/key/generate", {"key": requested_key})["key"])
        setup_key: Final = string_value(gateway.post("/key/generate", {})["key"])
        setup: Final = client.post(
            "/v1/messages", json=body, headers={"Authorization": f"Bearer {setup_key}", "x-litellm-test": "setup"}
        )
        assert setup.status_code == 200, setup.text
        assert setup.headers["x-litellm-gateway"].startswith("python;")
        healthy: Final = client.post("/v1/messages", json=body, headers={"Authorization": f"Bearer {MASTER_KEY}"})
        assert healthy.status_code == 200, healthy.text
        assert healthy.headers["x-litellm-gateway"] == "rust"
        provider.drain()

        relay.arm()
        first: Final = client.post("/v1/messages", json=body, headers={"Authorization": f"Bearer {cold_key}"})
        assert relay.tripped.is_set()
        assert first.status_code == 200, first.text
        assert first.headers["x-litellm-gateway"] == "rust"
        assert first.json()["content"][0]["text"] == "ok"
        assert len(provider.drain()) == 1
        fallback_rows: Final = eventually(
            lambda: gateway.rows(
                'SELECT "user" FROM "LiteLLM_SpendLogs" WHERE model_id=%s AND "user"=%s',
                (deployment, DB_UNAVAILABLE_FALLBACK_USER_ID),
            ),
            bool,
            seconds=90,
        )
        assert len(fallback_rows) == 1


def _jwt(signing_key: rsa.RSAPrivateKey, team_id: str, subject: str) -> str:
    now: Final = int(time.time())
    return jwt.encode(
        {"team_id": team_id, "sub": subject, "iat": now, "exp": now + 300},
        signing_key,
        algorithm="RS256",
        headers={"kid": JWKS_KEY_ID},
    )


def test_a_jwt_user_is_logged_under_one_session_key_whether_rust_or_python_serves_the_request(tmp_path: Path) -> None:
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key()))
    jwks: Final = json.dumps({"keys": [{**public_jwk, "kid": JWKS_KEY_ID}]}).encode()
    model: Final = "claude-haiku-5-5"
    body: Final = {"model": "local", "max_tokens": 12, "messages": [{"role": "user", "content": "hello"}]}
    with (
        scratch_database("rust_session_key") as database_url,
        owned_redis(tmp_path) as redis,
        wire_server(lambda _: Reply(body=jwks)) as identity_provider,
        wire_server(lambda _: Reply(body=message_json(f"msg_{uuid4().hex}", model, "ok"))) as provider,
        forwarded_proxy(
            EntryPoint.LITELLM,
            {
                "model_list": [
                    {
                        "model_name": "local",
                        "litellm_params": {"model": f"anthropic/{model}", "api_base": provider.url, "api_key": "local"},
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
            DB_PUSH,
            {
                "DATABASE_URL": plaintext_database_url(database_url),
                "REDIS_HOST": redis.host,
                "REDIS_PORT": str(redis.port),
                "JWT_PUBLIC_KEY_URL": identity_provider.url,
            },
        ) as proxy,
        httpx.Client(base_url=proxy.url, timeout=30, trust_env=False) as client,
        Gateway(client, MASTER_KEY, provider.url, database_url).scenario() as scenario,
    ):
        alice: Final = scenario.user(user_role="internal_user")
        team: Final = scenario.team(members_with_roles=[{"role": "user", "user_id": alice}])
        alice_key: Final = f"jwt-session-{alice}"
        signed_in: Final = {"Authorization": f"Bearer {_jwt(signing_key, team, alice)}"}
        from_rust: Final = client.post("/v1/messages", json=body, headers=signed_in)
        from_python: Final = client.post("/v1/chat/completions", json=body, headers=signed_in)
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
