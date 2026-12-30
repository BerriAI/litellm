"""Create the first proxy admin on a proxy that runs with `general_settings.disable_master_key`.

While no proxy admin exists, startup prints a one-time setup token to stderr. The token is kept encrypted with the
salt key in `LiteLLM_Config`, so every worker and pod prints the same one, and it stops working once it is used or
an admin exists. The claim waits for a database lock that startup only tries, so one claim creates one admin and a
held lock never stops a pod from starting.
"""

import base64
import hmac
import json
import ssl
import sys
import uuid
from datetime import timedelta
from enum import Enum
from typing import TYPE_CHECKING, Final

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.constants import LENGTH_OF_LITELLM_GENERATED_KEY
from litellm.proxy.auth.auth_utils import abbreviate_api_key
from litellm.proxy.auth.master_key_boot_check import master_key_disabled_at_load
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.repositories.config_repository import CONFIG_PARAM_LOCK_SQL
from litellm.types.proxy.auth.user_api_key_auth import hash_token
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.common_proxy_errors import CommonProxyErrors

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

SETUP_TOKEN_PARAM: Final = "first_admin_setup_token"
FIRST_ADMIN_ROUTE: Final = "/setup/first_admin"
_LOCK_TIMEOUT: Final = timedelta(seconds=30)
_TRY_LOCK_SQL: Final = "SELECT pg_try_advisory_xact_lock(hashtext($1)) AS locked"

router: Final = APIRouter()


class FirstAdminRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    setup_token: str
    user_id: str | None = None


class FirstAdminResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    key: str


class _Token(BaseModel):
    model_config = ConfigDict(frozen=True)

    token: str


class _Refusal(Enum):
    INVALID = "Invalid setup token."
    SPENT = "This setup token no longer works. A new one prints at startup while the proxy has no proxy admin."


def _urlsafe(size: int) -> str:
    return base64.urlsafe_b64encode(ssl.RAND_bytes(size)).rstrip(b"=").decode()


def _banner(token: str) -> str:
    rule: Final = "=" * 80
    body: Final = f'{{"setup_token": "{token}"}}'
    return (
        f"\n{rule}\n"
        "The master key is disabled and this proxy has no proxy admin yet. Create the first one with this\n"
        "one-time setup token. It stops working once it is used or a proxy admin exists.\n\n"
        f"    curl -X POST <proxy url>{FIRST_ADMIN_ROUTE} -H 'Content-Type: application/json' -d '{body}'\n\n"
        "On a split deployment, send it to the backend that serves the Admin UI, not the gateway.\n"
        f"{rule}\n"
    )


async def _proxy_admin_exists(transaction: "PrismaTransaction") -> bool:
    admin: Final = await transaction.litellm_usertable.find_first(
        where={"user_role": LitellmUserRoles.PROXY_ADMIN.value}
    )
    return admin is not None


async def _stored_token(transaction: "PrismaTransaction") -> str | None:
    row: Final = await transaction.litellm_config.find_unique(where={"param_name": SETUP_TOKEN_PARAM})
    if row is None:
        return None
    try:
        encrypted: Final = (
            _Token.model_validate_json(row.param_value)
            if isinstance(row.param_value, str)
            else _Token.model_validate(row.param_value)
        ).token
    except ValidationError:
        return None
    return decrypt_value_helper(encrypted, key=SETUP_TOKEN_PARAM, exception_type="debug")


async def _waiting_token(client: "PrismaClient") -> str | None:
    async with client.db.tx(timeout=_LOCK_TIMEOUT, max_wait=_LOCK_TIMEOUT) as transaction:
        lock: Final = await transaction.query_raw(_TRY_LOCK_SQL, SETUP_TOKEN_PARAM)
        if lock[0]["locked"] is not True:
            return None
        if await _proxy_admin_exists(transaction):
            await transaction.litellm_config.delete_many(where={"param_name": SETUP_TOKEN_PARAM})
            return None
        kept: Final = await _stored_token(transaction)
        if kept is not None:
            return kept
        token: Final = f"litellm-setup-{_urlsafe(32)}"
        stored: Final = json.dumps({"token": encrypt_value_helper(token)})
        await transaction.litellm_config.upsert(
            where={"param_name": SETUP_TOKEN_PARAM},
            data={
                "create": {"param_name": SETUP_TOKEN_PARAM, "param_value": stored},
                "update": {"param_value": stored},
            },
        )
        return token


async def announce_setup_token(client: "PrismaClient") -> None:
    """Print the setup token while the master key is disabled and no proxy admin exists, minting it on first use."""
    if not master_key_disabled_at_load():
        return
    token: Final = await _waiting_token(client)
    if token is not None:
        sys.stderr.write(_banner(token))


async def _claim(client: "PrismaClient", data: FirstAdminRequest) -> FirstAdminResponse | _Refusal:
    async with client.db.tx(timeout=_LOCK_TIMEOUT, max_wait=_LOCK_TIMEOUT) as transaction:
        await transaction.query_raw(CONFIG_PARAM_LOCK_SQL, SETUP_TOKEN_PARAM)
        token: Final = await _stored_token(transaction)
        if token is None:
            return _Refusal.SPENT
        if not hmac.compare_digest(token.encode(), data.setup_token.encode()):
            return _Refusal.INVALID
        await transaction.litellm_config.delete_many(where={"param_name": SETUP_TOKEN_PARAM})
        if await _proxy_admin_exists(transaction):
            return _Refusal.SPENT
        user_id: Final = data.user_id or str(uuid.uuid4())
        key: Final = f"sk-{_urlsafe(LENGTH_OF_LITELLM_GENERATED_KEY)}"
        await transaction.litellm_usertable.upsert(
            where={"user_id": user_id},
            data={
                "create": {"user_id": user_id, "user_role": LitellmUserRoles.PROXY_ADMIN.value},
                "update": {"user_role": LitellmUserRoles.PROXY_ADMIN.value},
            },
        )
        await transaction.litellm_verificationtoken.create(
            data={"token": hash_token(key), "key_name": abbreviate_api_key(key), "user_id": user_id}
        )
        return FirstAdminResponse(user_id=user_id, key=key)


@router.post(FIRST_ADMIN_ROUTE, tags=["Internal User management"], response_model=FirstAdminResponse)
async def create_first_admin(data: FirstAdminRequest) -> FirstAdminResponse:
    """
    Create the first proxy admin and its key with the one-time setup token the proxy prints at startup.

    Answers only when `general_settings.disable_master_key` is on. The token works once, and stops working as soon
    as any proxy admin exists. Leave out `user_id` to get a generated one.
    """
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if not master_key_disabled_at_load():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )
    outcome: Final = await _claim(prisma_client, data)
    match outcome:
        case FirstAdminResponse():
            await evict_and_broadcast(cache_keys=(outcome.user_id,), user_api_key_cache=user_api_key_cache)
            return outcome
        case _Refusal.INVALID:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=outcome.value)
        case _Refusal.SPENT:
            raise HTTPException(status_code=status.HTTP_410_GONE, detail=outcome.value)
