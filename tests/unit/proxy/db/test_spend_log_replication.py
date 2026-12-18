import asyncio
import ssl
from typing import Final
from unittest.mock import ANY, AsyncMock, MagicMock, call

import psycopg
import pytest
from redis.asyncio import Redis
from redis.asyncio.connection import SSLConnection

from litellm.proxy.common_utils import fips
from litellm.proxy.db.spend_log_replication import claim_batch, main, replication_redis, run_replication
from litellm.rust_bridge import _rust


async def test_worker_sets_the_prisma_schema_inside_capture_transaction(monkeypatch: pytest.MonkeyPatch) -> None:
    stop: Final = asyncio.Event()
    db: Final = MagicMock(spec=psycopg.Connection)
    db.info.server_version = 160000
    db.__enter__.return_value = db
    monkeypatch.setattr(psycopg, "connect", MagicMock(return_value=db))

    def read_settings() -> tuple[bool, bool]:
        stop.set()
        return True, True

    db.execute.return_value.fetchone.side_effect = iter(((True,),))
    db.execute.side_effect = (
        MagicMock(),
        db.execute.return_value,
        MagicMock(**{"fetchone.side_effect": read_settings}),
    )
    await run_replication(
        "postgresql://db.example/region?schema=Regional%2ELogs&pgbouncer=true",
        {
            "LITELLM_SPEND_LOG_REGION": "eu",
            "LITELLM_SPEND_LOG_REDIS_URL": "redis://redis.example",
            "LITELLM_SPEND_LOG_REQUEST_ID_KEY": bytes(range(32)).hex(),
        },
        stop,
    )

    db.assert_has_calls(
        [
            call.transaction().__enter__(),
            call.execute(
                "SELECT pg_catalog.set_config('search_path', pg_catalog.quote_ident(%s), true)", ("Regional.Logs",)
            ),
            call.execute(ANY),
        ]
    )


async def test_claim_batch_accepts_redis_6_2_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    redis: Final[Redis[str]] = Redis(decode_responses=True)
    monkeypatch.setattr(redis, "xautoclaim", AsyncMock(return_value=["123-1", [("123-0", {"event": "metadata"})]]))

    assert await claim_batch(redis, "us", "worker", "0-0") == ("123-1", (("123-0", {"event": "metadata"}),))


def test_replication_worker_refuses_to_start_when_openssl_does_not_enforce_fips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_rust, "fips_build", lambda: True)
    monkeypatch.setattr(fips, "openssl_enforces_fips", lambda: False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(SystemExit, match="needs an OpenSSL that enforces FIPS"):
        main()


@pytest.mark.parametrize("fips_enabled", (False, True))
def test_replication_redis_uses_configured_tls_policy(monkeypatch: pytest.MonkeyPatch, fips_enabled: bool) -> None:
    monkeypatch.setenv("SSL_VERIFY", "false")
    monkeypatch.setenv("SSL_SECURITY_LEVEL", "AES128-GCM-SHA256:ECDHE-RSA-AES128-GCM-SHA256")
    monkeypatch.setattr(_rust, "fips_build", lambda: fips_enabled)
    monkeypatch.setattr(fips, "openssl_enforces_fips", lambda: True)
    monkeypatch.setattr(fips, "cryptography_enforces_fips", lambda: True)
    monkeypatch.setenv("LITELLM_SALT_KEY", bytes(range(32)).hex())
    fips.enforce_fips_mode()
    try:
        redis: Final = replication_redis("rediss://redis.example:6380")
        connection: Final = redis.connection_pool.make_connection()
        assert isinstance(connection, SSLConnection)
        context: Final = connection._connection_arguments()["ssl"]
        assert isinstance(context, ssl.SSLContext)
        assert context.check_hostname
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert {cipher["name"] for cipher in context.get_ciphers() if cipher["protocol"] == "TLSv1.2"} == (
            {"ECDHE-RSA-AES128-GCM-SHA256"} if fips_enabled else {"AES128-GCM-SHA256", "ECDHE-RSA-AES128-GCM-SHA256"}
        )
    finally:
        monkeypatch.setattr(_rust, "fips_build", lambda: False)
        fips.enforce_fips_mode()
