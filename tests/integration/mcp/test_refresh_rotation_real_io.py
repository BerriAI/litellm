"""Exercise atomic refresh recovery with an owned Redis and a lost commit reply."""

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from litellm.proxy.mcp_server.refresh_rotation import RecoveredRotation, RotationRecord, rotate
from tests.integration._support.redis_process import owned_redis


class LostCommitReply(Redis):
    async def execute_command(self, *args, **options):
        result = await super().execute_command(*args, **options)
        if args[0] == "SET" and result:
            raise RedisConnectionError("the committed SET reply was lost")
        return result


@dataclass(frozen=True)
class Cache:
    client: Redis

    def init_async_client(self) -> Redis:
        return self.client

    def check_and_fix_namespace(self, key: str) -> str:
        return "refresh-test:" + key


def _record(attempt: str) -> RotationRecord:
    return RotationRecord(
        attempt=attempt,
        binding="synthetic-credential-binding",
        response=json.dumps(
            {
                "access_token": "synthetic-access",
                "refresh_token": "synthetic-successor",
                "expires_in": 3600,
                "token_type": "Bearer",
            }
        ),
        access_expires_at=4600,
    )


@pytest.mark.asyncio
async def test_a_lost_redis_commit_reply_is_recovered_by_another_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_IDEMPOTENT_REFRESH", "true")
    monkeypatch.setenv("LITELLM_SALT_KEY", "synthetic-encryption-salt")
    with owned_redis(tmp_path) as server:
        async with (
            LostCommitReply(host=server.host, port=server.port) as uncertain,
            Redis(host=server.host, port=server.port) as next_worker,
        ):
            candidate: Final = _record("a" * 32)
            assert await rotate(Cache(uncertain), "generation", candidate, 6000) == "unavailable"
            resumed: Final = await rotate(Cache(next_worker), "generation", candidate, 6000)
            assert isinstance(resumed, RecoveredRotation) and resumed.replayed
            assert resumed.record == candidate
            assert await rotate(Cache(next_worker), "generation", _record("b" * 32), 6000) == "replayed"
            assert 0 < await next_worker.ttl("refresh-test:generation") <= 6000
            stored: Final = await next_worker.get("refresh-test:generation")
            assert stored is not None and b"synthetic-successor" not in stored


@pytest.mark.asyncio
async def test_competing_attempts_across_redis_connections_cannot_both_rotate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_ENABLE_IDEMPOTENT_REFRESH", "true")
    monkeypatch.setenv("LITELLM_SALT_KEY", "synthetic-encryption-salt")
    with owned_redis(tmp_path) as server:
        async with (
            Redis(host=server.host, port=server.port) as first,
            Redis(host=server.host, port=server.port) as second,
        ):
            results: Final = await asyncio.gather(
                rotate(Cache(first), "generation", _record("a" * 32), 6000),
                rotate(Cache(second), "generation", _record("b" * 32), 6000),
            )
            assert sum(isinstance(result, RecoveredRotation) for result in results) == 1
            assert results.count("replayed") == 1
