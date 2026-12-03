import math
from datetime import datetime, timedelta, timezone
from hmac import compare_digest
from typing import Final

from fastapi import HTTPException, Request

from litellm._logging import verbose_proxy_logger
from litellm.llms.chatgpt.common_utils import decode_jwt_claims
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import load_key_object
from litellm.proxy.db.db_lookup_gate import bounded_db_lookup
from litellm.types.proxy.auth.user_api_key_auth import hash_token

_MAX_BINDING_AGE: Final = timedelta(days=1)


def chatgpt_bearer(request: Request) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def _binding_expiry(bearer: str, now: datetime) -> datetime:
    deadline: Final = now + _MAX_BINDING_AGE
    exp: Final = decode_jwt_claims(bearer).get("exp")
    if not isinstance(exp, (int, float)) or isinstance(exp, bool):
        return deadline
    if (isinstance(exp, float) and not math.isfinite(exp)) or exp >= deadline.timestamp():
        return deadline
    return now if exp <= now.timestamp() else datetime.fromtimestamp(exp, timezone.utc)


async def bind_chatgpt_bearer(request: Request, gateway_token: str, key: UserAPIKeyAuth, upstream_status: int) -> None:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None or not 200 <= upstream_status < 300:
        return
    key_hash: Final = hash_token(gateway_token)
    if key.token != key_hash or key.is_session_token:
        return
    bearer: Final = chatgpt_bearer(request)
    if not bearer or compare_digest(bearer.encode(), gateway_token.encode()):
        return
    now: Final = datetime.now(timezone.utc)
    expiry: Final = _binding_expiry(bearer, now)
    if expiry <= now:
        return
    try:
        await bounded_db_lookup(
            prisma_client.writer_db.execute_raw(
                """WITH refreshed AS (
                    INSERT INTO "LiteLLM_ChatGPTBearerBinding" AS binding (bearer_hash, key_hash, expires_at)
                    SELECT $1, token, $3::timestamptz FROM "LiteLLM_VerificationToken"
                    WHERE token = $2 AND blocked IS NOT TRUE
                      AND (expires IS NULL OR expires > (NOW() AT TIME ZONE 'UTC'))
                      AND NOT EXISTS (
                          SELECT 1 FROM "LiteLLM_ChatGPTBearerBinding"
                          WHERE bearer_hash = $1 AND key_hash = $2 AND expires_at > NOW()
                            AND expires_at >= $3::timestamptz - INTERVAL '5 minutes'
                      )
                    ON CONFLICT (bearer_hash) DO UPDATE
                    SET key_hash = EXCLUDED.key_hash, expires_at = EXCLUDED.expires_at
                    WHERE binding.key_hash IS DISTINCT FROM EXCLUDED.key_hash
                       OR binding.expires_at <= NOW()
                       OR binding.expires_at < EXCLUDED.expires_at - INTERVAL '5 minutes'
                    RETURNING bearer_hash
                )
                DELETE FROM "LiteLLM_ChatGPTBearerBinding"
                WHERE bearer_hash IN (
                    SELECT bearer_hash FROM "LiteLLM_ChatGPTBearerBinding"
                    WHERE expires_at <= NOW() AND bearer_hash <> $1
                      AND EXISTS (SELECT 1 FROM refreshed)
                    ORDER BY expires_at
                    LIMIT 100
                    FOR UPDATE SKIP LOCKED
                )""",
                hash_token(bearer),
                key_hash,
                expiry,
            ),
            name="chatgpt_bearer_binding_write",
        )
    except Exception as exc:  # noqa: BLE001  # an unavailable binding store must not break existing Codex calls
        verbose_proxy_logger.warning("Could not bind ChatGPT bearer (%s)", type(exc).__name__)


def _unauthorized() -> HTTPException:
    return HTTPException(status_code=401, detail="ChatGPT bearer is not bound to an active LiteLLM key")


def _active_key(key: UserAPIKeyAuth, key_hash: str) -> bool:
    if key.token != key_hash or key.blocked or key.team_blocked:
        return False
    expires: Final = key.expires
    if expires is None:
        return True
    try:
        expiry: Final = expires if isinstance(expires, datetime) else datetime.fromisoformat(expires)
    except ValueError:
        return False
    return (expiry if expiry.tzinfo is not None else expiry.replace(tzinfo=timezone.utc)) > datetime.now(timezone.utc)


async def chatgpt_bearer_auth(request: Request) -> UserAPIKeyAuth:
    """Resolve a bearer to its current key. The caller still controls route admission."""
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    bearer: Final = chatgpt_bearer(request)
    if not bearer or prisma_client is None:
        raise _unauthorized()
    rows: Final = await bounded_db_lookup(
        prisma_client.writer_db.query_raw(
            """SELECT key_hash FROM "LiteLLM_ChatGPTBearerBinding"
            WHERE bearer_hash = $1 AND expires_at > NOW()""",
            hash_token(bearer),
        ),
        name="chatgpt_bearer_binding_read",
    )
    key_hash: Final = rows[0].get("key_hash") if rows else None
    if not isinstance(key_hash, str):
        raise _unauthorized()
    key: Final = await load_key_object(
        hashed_token=key_hash,
        prisma_client=prisma_client,
        parent_otel_span=None,
        proxy_logging_obj=None,
        user_api_key_cache=user_api_key_cache,
        check_db_only=True,
    )
    if key is None or not _active_key(key, key_hash):
        raise _unauthorized()
    return key
