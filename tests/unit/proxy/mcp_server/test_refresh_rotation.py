"""Recover the committed pair across concurrent workers and uncertain Redis replies."""

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Final

import pytest
from fakeredis.aioredis import FakeRedis

from litellm.proxy.mcp_server import refresh_rotation as rotation


@dataclass(frozen=True)
class Cache:
    client: FakeRedis

    def init_async_client(self) -> FakeRedis:
        return self.client

    def check_and_fix_namespace(self, key: str) -> str:
        return "test:" + key


@pytest.fixture(autouse=True)
def configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "synthetic-encryption-salt")
    monkeypatch.setenv("LITELLM_ENABLE_IDEMPOTENT_REFRESH", "true")


def record(
    attempt: str = "a" * 32, binding: str = "bound", token: str = "synthetic-successor"
) -> rotation.RotationRecord:
    return rotation.RotationRecord(
        attempt=attempt,
        binding=binding,
        response=json.dumps(
            {"access_token": token, "refresh_token": token + "-refresh", "token_type": "Bearer", "expires_in": 3600}
        ),
        access_expires_at=4600,
    )


@pytest.mark.asyncio
async def test_concurrent_workers_recover_one_encrypted_pair_and_remaining_lifetime() -> None:
    async with FakeRedis() as client:
        cache: Final = Cache(client)
        outcomes: Final = await asyncio.gather(
            *(rotation.rotate(cache, "generation", record(token=f"candidate-{index}"), 6000) for index in range(12))
        )
        assert all(isinstance(outcome, rotation.RecoveredRotation) for outcome in outcomes)
        recovered: Final = tuple(outcome for outcome in outcomes if isinstance(outcome, rotation.RecoveredRotation))
        assert sum(not outcome.replayed for outcome in recovered) == 1
        assert len(frozenset(outcome.record.response for outcome in recovered)) == 1
        stored: Final = await client.get("test:generation")
        assert isinstance(stored, bytes) and b"candidate-" not in stored and b"access_token" not in stored
        assert 0 < await client.ttl("test:generation") <= 6000
        response: Final = rotation.response(recovered[0], 4500)
        assert json.loads(bytes(response.body))["expires_in"] == 100
        expired: Final = rotation.response(recovered[0], 5000)
        assert json.loads(bytes(expired.body))["expires_in"] == 0
        assert (
            json.loads(bytes(expired.body))["refresh_token"]
            == json.loads(recovered[0].record.response)["refresh_token"]
        )
        assert expired.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
@pytest.mark.parametrize("attempt,binding", [("b" * 32, "bound"), ("a" * 32, "another-client")])
async def test_a_different_attempt_or_binding_cannot_recover_the_pair(attempt: str, binding: str) -> None:
    async with FakeRedis() as client:
        cache: Final = Cache(client)
        assert isinstance(await rotation.rotate(cache, "generation", record(), 6000), rotation.RecoveredRotation)
        assert await rotation.rotate(cache, "generation", record(attempt, binding), 6000) == "replayed"


@pytest.mark.asyncio
@pytest.mark.parametrize("stored,expected", [("1", "replayed"), ("refresh-result-v1:corrupt", "unavailable")])
async def test_spent_or_corrupt_generations_are_never_replaced(stored: str, expected: str) -> None:
    async with FakeRedis() as client:
        _ = await client.set("test:generation", stored)
        assert await rotation.rotate(Cache(client), "generation", record(), 6000) == expected
        assert await client.get("test:generation") == stored.encode()


@pytest.mark.asyncio
async def test_disabling_new_attempts_still_recovers_committed_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    async with FakeRedis() as client:
        cache: Final = Cache(client)
        first: Final = await rotation.rotate(cache, "generation", record(), 6000)
        assert isinstance(first, rotation.RecoveredRotation)
        monkeypatch.setenv("LITELLM_ENABLE_IDEMPOTENT_REFRESH", "false")
        resumed: Final = await rotation.rotate(cache, "generation", record(), 6000)
        assert isinstance(resumed, rotation.RecoveredRotation) and resumed.replayed
        assert resumed.record == first.record
        assert await rotation.rotate(cache, "unspent", record(), 6000) == "unavailable"
        assert await client.get("test:unspent") is None


def test_observability_excludes_tokens_and_raw_attempt_ids(caplog: pytest.LogCaptureFixture) -> None:
    attempt: Final = "observation-canary-" + "x" * 32
    result: Final = rotation.response(rotation.RecoveredRotation(record(attempt), True), 1000)
    logger: Final = logging.getLogger("litellm.oauth.refresh")
    logger.addHandler(caplog.handler)
    try:
        rotation.observe_response(result, 0, attempt)
    finally:
        logger.removeHandler(caplog.handler)
    assert "outcome=recovered" in caplog.text
    assert hashlib.sha256(attempt.encode()).hexdigest()[:16] in caplog.text
    assert attempt not in caplog.text and "synthetic-successor" not in caplog.text
