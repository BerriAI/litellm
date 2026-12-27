from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, eventually, object_value
from integration._support.openai_wire import chat_reply
from integration._support.process import owned_proxy
from integration._support.provider import SharedProvider
from integration._support.redis_process import owned_redis
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue
from redis import Redis
from redis.exceptions import AuthenticationError

SECRET_NAME: Final = "CACHE_REDIS_PASSWORD"
REDIS_USER: Final = "litellm-cache"
AMBIENT_AWS_IDENTITY: Final = (
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
)


def _redis_data_plane_ready(proxy: Gateway, store: Redis[bytes]) -> bool:
    """Whether the proxy reads and writes Redis through both its native store and its response cache."""
    sentinel: Final = "integration_rotation:" + uuid.uuid4().hex
    store.set(sentinel + ":input", json.dumps(sentinel), ex=30)
    response: Final = proxy.request("GET", "/health/integration-redis-recovery?sentinel=" + sentinel)
    if response.status_code != 200 or response.json() != {"native": True}:
        return False
    native: Final = json.loads(store.get(sentinel + ":native") or b"null")
    cached: Final = json.loads(store.get(sentinel + ":response") or b"null")
    return native == sentinel and cached is not None and cached["response"] == sentinel


def _holds_cached_answer(store: Redis[bytes], answer: str) -> bool:
    """Whether some Redis string value carries ``answer``, whatever shape the response cache gives its keys."""
    return any(
        store.type(key) == b"string" and answer.encode() in (store.get(key) or b"")
        for key in store.scan_iter(count=1000)
    )


def _chat_body() -> dict[str, JsonValue]:
    return {
        "model": "openai/gpt-5.4",
        "messages": [{"role": "user", "content": f"redis password rotation {uuid.uuid4().hex}"}],
    }


@pytest.mark.parametrize(
    ("cache_setting", "environment_switch"),
    [
        pytest.param({"password_refresh": True}, {}, id="cache_params-setting"),
        pytest.param({}, {"REDIS_PASSWORD_REFRESH": "true"}, id="environment-switch"),
    ],
)
def test_redis_cache_keeps_working_after_its_password_is_rotated_in_the_secret_manager(
    gateway: Gateway,
    provider: SharedProvider,
    tmp_path: Path,
    cache_setting: dict[str, JsonValue],
    environment_switch: dict[str, str],
) -> None:
    old_password: Final = f"old-{uuid.uuid4().hex}"
    new_password: Final = f"new-{uuid.uuid4().hex}"
    secrets: Final = {SECRET_NAME: old_password}
    served: Final[list[str]] = []

    def secrets_manager(request: Request) -> Reply:
        secret_id: Final = str(object_value(json.loads(request.body)).get("SecretId"))
        if secret_id not in secrets:
            return Reply(status=400, body=json.dumps({"__type": "ResourceNotFoundException"}).encode())
        served.append(secrets[secret_id])
        return Reply(body=json.dumps({"Name": secret_id, "SecretString": secrets[secret_id]}).encode())

    config: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    before_rotation: Final = f"answer before rotation {uuid.uuid4().hex}"
    provider.expect(chat_reply(f"chatcmpl-{uuid.uuid4().hex}", "gpt-5.4", before_rotation, stream=False))

    with (
        owned_redis(tmp_path) as server,
        wire_server(secrets_manager) as manager,
        Redis(host=server.host, port=server.port) as admin,
    ):
        admin.acl_setuser(
            REDIS_USER, enabled=True, passwords=[f"+{old_password}"], keys=["*"], channels=["*"], commands=["+@all"]
        )
        config_path: Final = tmp_path / "rotated-redis-password.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    **config,
                    "general_settings": {
                        **object_value(config["general_settings"]),
                        "key_management_system": "aws_secret_manager",
                        "key_management_settings": {"hosted_keys": [SECRET_NAME]},
                    },
                    "litellm_settings": {
                        **object_value(config["litellm_settings"]),
                        "cache_params": {
                            "type": "redis",
                            "host": server.host,
                            "port": server.port,
                            "username": REDIS_USER,
                            "password": f"os.environ/{SECRET_NAME}",
                            **cache_setting,
                        },
                    },
                }
            )
        )
        proxy_environment: Final = {
            SECRET_NAME: old_password,
            "AWS_ACCESS_KEY_ID": "integration-access-key-id",
            "AWS_SECRET_ACCESS_KEY": f"integration-{uuid.uuid4().hex}",
            "AWS_REGION_NAME": "us-east-1",
            "AWS_BEDROCK_RUNTIME_ENDPOINT": manager.url,
            "REDIS_PASSWORD_REFRESH_SECONDS": "0",
            "REDIS_CIRCUIT_BREAKER_RECOVERY_TIMEOUT": "1",
            "LITELLM_WORKER_STARTUP_HOOKS": "integration._support.runtime:configure_redis_recovery",
            **environment_switch,
        }
        with owned_proxy(
            gateway, tmp_path, proxy_environment, config=config_path, remove_environment=AMBIENT_AWS_IDENTITY
        ) as proxy:
            proxy.post("/v1/chat/completions", _chat_body())
            eventually(lambda: _holds_cached_answer(admin, before_rotation), bool)

            secrets[SECRET_NAME] = new_password
            admin.acl_setuser(REDIS_USER, enabled=True, passwords=[f"+{new_password}"])
            eventually(
                lambda: served.count(new_password), lambda reads: reads >= 2, seconds=30, return_last_on_timeout=True
            )
            admin.acl_setuser(REDIS_USER, enabled=True, passwords=[f"-{old_password}"])
            with (
                Redis(host=server.host, port=server.port, username=REDIS_USER, password=old_password) as stale,
                pytest.raises(AuthenticationError),
            ):
                stale.ping()
            dropped_connections: Final = admin.client_kill_filter(user=REDIS_USER)

            ping: Final = eventually(
                lambda: proxy.request("GET", "/cache/ping"),
                lambda response: response.status_code == 200,
                seconds=30,
                return_last_on_timeout=True,
            )
            assert ping.status_code == 200, ping.text
            assert object_value(ping.json())["status"] == "healthy", ping.text
            eventually(lambda: _redis_data_plane_ready(proxy, admin), bool, seconds=60)

    assert len(provider.received()) == 1, "the request before the rotation reaches the provider once"
    assert dropped_connections > 0, "the proxy held no Redis connection to drop, so it never had to open a new one"
    assert new_password in served, "the proxy never read the rotated password from the secret manager"
