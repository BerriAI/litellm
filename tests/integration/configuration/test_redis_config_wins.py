import json
import uuid
from pathlib import Path
from typing import Final

import pytest
import yaml
from pydantic import JsonValue
from redis import Redis

from tests.integration._support.client import Gateway, eventually, object_value
from tests.integration._support.database import scratch_database
from tests.integration._support.process import owned_proxy
from tests.integration._support.redis_process import OwnedRedis, owned_redis
from tests.integration._support.wire import Reply, Request, wire_server

pytestmark: Final = pytest.mark.shares_worker_state


def _chat_completion_peer(request: Request) -> Reply:
    if request.target.startswith("/v1/models"):
        return Reply(body=b'{"object":"list","data":[]}')
    body: Final = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": f"reply-{uuid.uuid4().hex}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
    }
    return Reply(body=json.dumps(body).encode("utf-8"))


def _write_config(
    path: Path,
    *,
    peer_url: str,
    general_settings: dict[str, JsonValue] | None = None,
    litellm_settings: dict[str, JsonValue] | None = None,
) -> Path:
    merged_general: dict[str, JsonValue] = {
        "master_key": "os.environ/LITELLM_MASTER_KEY",
        "store_model_in_db": True,
    }
    if general_settings:
        merged_general.update(general_settings)
    config: Final[dict[str, JsonValue]] = {
        "model_list": [
            {
                "model_name": "redis-config-wins-model",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{peer_url}/v1",
                    "api_key": "synthetic",
                },
            }
        ],
        "general_settings": merged_general,
        "litellm_settings": litellm_settings or {},
    }
    path.write_text(yaml.safe_dump(config))
    return path


def _redis_keys(server: OwnedRedis) -> list[bytes]:
    with Redis(host=server.host, port=server.port, socket_connect_timeout=1, socket_timeout=1) as client:
        return list(client.keys("*"))


def _flush_redis(server: OwnedRedis) -> None:
    with Redis(host=server.host, port=server.port, socket_connect_timeout=1, socket_timeout=1) as client:
        client.flushall()


def test_config_yaml_coordination_redis_wins_over_database_row_at_startup(gateway: Gateway, tmp_path: Path) -> None:
    with (
        scratch_database("coord_redis_config_wins") as database_url,
        owned_redis(tmp_path / "db-redis") as db_redis,
        owned_redis(tmp_path / "file-redis") as file_redis,
        wire_server(_chat_completion_peer) as peer,
    ):
        environment: Final = {
            "DATABASE_URL": database_url,
            "REDIS_HOST": "",
            "REDIS_PORT": "",
            "REDIS_URL": "",
        }
        seed_config: Final = _write_config(tmp_path / "seed.yaml", peer_url=peer.url)
        with owned_proxy(gateway, tmp_path / "seed-proxy", environment, config=seed_config, workers=1) as seed_proxy:
            saved: Final = seed_proxy.request(
                "POST",
                "/coordination_redis/settings",
                {"settings": {"host": db_redis.host, "port": db_redis.port}},
            )
            assert saved.status_code == 200, saved.text

        _flush_redis(db_redis)
        _flush_redis(file_redis)

        file_config: Final = _write_config(
            tmp_path / "file-wins.yaml",
            peer_url=peer.url,
            general_settings={"coordination_redis": {"host": file_redis.host, "port": file_redis.port}},
        )
        with owned_proxy(gateway, tmp_path / "file-proxy", environment, config=file_config, workers=2) as proxy:
            settings: Final = proxy.get("/coordination_redis/settings")
            values: Final = object_value(settings["values"])
            assert settings["source"] == "coordination_redis", settings
            assert values["host"] == file_redis.host, values
            assert values["port"] == file_redis.port, values

            rejected: Final = proxy.request(
                "POST",
                "/coordination_redis/settings",
                {"settings": {"host": db_redis.host, "port": db_redis.port}},
            )
            assert rejected.status_code == 400, rejected.text

            key_response: Final = proxy.post(
                "/key/generate",
                {"rpm_limit": 5, "models": ["redis-config-wins-model"]},
            )
            virtual_key: Final = str(key_response["key"])
            completion: Final = proxy.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": "redis-config-wins-model",
                    "messages": [{"role": "user", "content": f"coord-{uuid.uuid4().hex}"}],
                },
                key=virtual_key,
            )
            assert completion.status_code == 200, completion.text

            file_keys: Final = eventually(
                lambda: _redis_keys(file_redis),
                lambda keys: len(keys) > 0,
                seconds=15,
                return_last_on_timeout=True,
            )
            db_keys: Final = _redis_keys(db_redis)
            assert len(file_keys) > 0, f"expected coordination keys in file Redis, got none; db_redis has {db_keys!r}"
            assert db_keys == [], f"expected zero keys in ignored DB Redis, got {db_keys!r}"


def test_config_yaml_cache_params_wins_over_database_row_at_startup(gateway: Gateway, tmp_path: Path) -> None:
    with (
        scratch_database("cache_params_config_wins") as database_url,
        owned_redis(tmp_path / "db-redis") as db_redis,
        owned_redis(tmp_path / "file-redis") as file_redis,
        wire_server(_chat_completion_peer) as peer,
    ):
        environment: Final = {
            "DATABASE_URL": database_url,
            "REDIS_HOST": "",
            "REDIS_PORT": "",
            "REDIS_URL": "",
        }
        seed_config: Final = _write_config(tmp_path / "seed.yaml", peer_url=peer.url)
        with owned_proxy(gateway, tmp_path / "seed-proxy", environment, config=seed_config, workers=1) as seed_proxy:
            saved: Final = seed_proxy.request(
                "POST",
                "/cache/settings",
                {"cache_settings": {"type": "redis", "host": db_redis.host, "port": str(db_redis.port)}},
            )
            assert saved.status_code == 200, saved.text

        _flush_redis(db_redis)
        _flush_redis(file_redis)

        file_config: Final = _write_config(
            tmp_path / "file-wins.yaml",
            peer_url=peer.url,
            litellm_settings={
                "cache": True,
                "cache_params": {"type": "redis", "host": file_redis.host, "port": file_redis.port},
            },
        )
        with owned_proxy(gateway, tmp_path / "file-proxy", environment, config=file_config, workers=2) as proxy:
            cache_settings: Final = proxy.get("/cache/settings")
            current_values: Final = object_value(cache_settings["current_values"])
            assert current_values["host"] == file_redis.host, current_values
            assert str(current_values["port"]) == str(file_redis.port), current_values

            rejected_cache: Final = proxy.request(
                "POST",
                "/cache/settings",
                {"cache_settings": {"type": "redis", "host": db_redis.host, "port": str(db_redis.port)}},
            )
            assert rejected_cache.status_code == 400, rejected_cache.text

            peer.drain()
            prompt: Final = f"cache-wins-{uuid.uuid4().hex}"
            payload: Final[dict[str, JsonValue]] = {
                "model": "redis-config-wins-model",
                "messages": [{"role": "user", "content": prompt}],
            }
            first: Final = proxy.request("POST", "/v1/chat/completions", payload)
            assert first.status_code == 200, first.text

            file_keys: Final = eventually(
                lambda: _redis_keys(file_redis),
                lambda keys: len(keys) > 0,
                seconds=15,
                return_last_on_timeout=True,
            )
            db_keys: Final = _redis_keys(db_redis)
            assert len(file_keys) > 0, f"expected cache keys in file Redis, got none; db_redis has {db_keys!r}"
            assert db_keys == [], f"expected zero keys in ignored DB Redis, got {db_keys!r}"

            second: Final = proxy.request("POST", "/v1/chat/completions", payload)
            assert second.status_code == 200, second.text
            assert first.json()["choices"][0]["message"]["content"] == second.json()["choices"][0]["message"]["content"]
            chat_calls: Final = [req for req in peer.drain() if req.target.startswith("/v1/chat/completions")]
            assert len(chat_calls) == 1, f"expected cached second call, upstream saw {len(chat_calls)} calls"


def test_database_redis_settings_still_apply_when_omitted_from_config_yaml(gateway: Gateway, tmp_path: Path) -> None:
    with (
        scratch_database("redis_db_fallback") as database_url,
        owned_redis(tmp_path / "db-coord-redis") as db_coord_redis,
        owned_redis(tmp_path / "db-cache-redis") as db_cache_redis,
        wire_server(_chat_completion_peer) as peer,
    ):
        environment: Final = {
            "DATABASE_URL": database_url,
            "REDIS_HOST": "",
            "REDIS_PORT": "",
            "REDIS_URL": "",
        }
        no_redis_config: Final = _write_config(tmp_path / "no-redis.yaml", peer_url=peer.url)
        with owned_proxy(gateway, tmp_path / "seed-proxy", environment, config=no_redis_config, workers=1) as seed:
            coord_saved: Final = seed.request(
                "POST",
                "/coordination_redis/settings",
                {"settings": {"host": db_coord_redis.host, "port": db_coord_redis.port}},
            )
            assert coord_saved.status_code == 200, coord_saved.text
            cache_saved: Final = seed.request(
                "POST",
                "/cache/settings",
                {"cache_settings": {"type": "redis", "host": db_cache_redis.host, "port": str(db_cache_redis.port)}},
            )
            assert cache_saved.status_code == 200, cache_saved.text

        _flush_redis(db_coord_redis)
        _flush_redis(db_cache_redis)

        with owned_proxy(gateway, tmp_path / "restarted-proxy", environment, config=no_redis_config, workers=2) as proxy:
            settings: Final = proxy.get("/coordination_redis/settings")
            values: Final = object_value(settings["values"])
            assert settings["source"] == "coordination_redis", settings
            assert values["host"] == db_coord_redis.host, values
            assert values["port"] == db_coord_redis.port, values

            key_response: Final = proxy.post(
                "/key/generate",
                {"rpm_limit": 5, "models": ["redis-config-wins-model"]},
            )
            virtual_key: Final = str(key_response["key"])
            completion: Final = proxy.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": "redis-config-wins-model",
                    "messages": [{"role": "user", "content": f"db-applies-{uuid.uuid4().hex}"}],
                },
                key=virtual_key,
            )
            assert completion.status_code == 200, completion.text

            coord_keys: Final = eventually(
                lambda: _redis_keys(db_coord_redis),
                lambda keys: len(keys) > 0,
                seconds=15,
                return_last_on_timeout=True,
            )
            cache_keys: Final = eventually(
                lambda: _redis_keys(db_cache_redis),
                lambda keys: len(keys) > 0,
                seconds=15,
                return_last_on_timeout=True,
            )
            assert len(coord_keys) > 0, "expected DB coordination_redis to receive keys when omitted from config.yaml"
            assert len(cache_keys) > 0, "expected DB cache settings to receive keys when omitted from config.yaml"
