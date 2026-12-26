import ssl
from typing import Final
from unittest.mock import AsyncMock

import pytest
from redis.asyncio import Redis
from redis.asyncio.connection import SSLConnection

from litellm.proxy.common_utils import fips
from litellm.proxy.db.spend_log_replication import claim_batch, main, replication_redis
from litellm.rust_bridge import _rust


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
