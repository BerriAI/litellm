"""Create the first proxy admin on a proxy that runs with `general_settings.disable_master_key`.

While no proxy admin exists, startup prints a one-time setup token to stderr. The token is kept encrypted with the
salt key in `LiteLLM_Config`, so every worker and pod prints the same one, and it stops working once it is used or
an admin exists.
"""

import hmac
import secrets
import sys
import uuid
from collections.abc import Mapping
from typing import Final

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.proxy.auth.master_key_boot_check import master_key_disabled_at_load
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.repositories.config_repository import ConfigRepository
from litellm.repositories.user_repository import UserRepository
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.common_proxy_errors import CommonProxyErrors

SETUP_TOKEN_PARAM: Final = "first_admin_setup_token"
FIRST_ADMIN_ROUTE: Final = "/setup/first_admin"
_NO_LONGER_VALID: Final = (
    "This setup token no longer works. A new one prints at startup while the proxy has no proxy admin."
)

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


def _stored_token(param_value: object) -> str | None:
    try:
        encrypted: Final = _Token.model_validate(param_value).token
    except ValidationError:
        return None
    return decrypt_value_helper(encrypted, key=SETUP_TOKEN_PARAM, exception_type="debug")


def _kept_or_new_token(param_value: object) -> tuple[Mapping[str, str] | None, str]:
    kept: Final = _stored_token(param_value)
    if kept is not None:
        return None, kept
    token: Final = f"litellm-setup-{secrets.token_urlsafe(32)}"
    return {"token": encrypt_value_helper(token)}, token


def _banner(token: str) -> str:
    rule: Final = "=" * 80
    body: Final = f'{{"setup_token": "{token}"}}'
    return (
        f"\n{rule}\n"
        "The master key is disabled and this proxy has no proxy admin yet. Create the first one with this\n"
        "one-time setup token. It stops working once it is used or a proxy admin exists.\n\n"
        f"    curl -X POST http://<proxy host>{FIRST_ADMIN_ROUTE} -H 'Content-Type: application/json' -d '{body}'\n"
        f"{rule}\n"
    )


async def announce_setup_token(config: ConfigRepository, users: UserRepository) -> None:
    """Print the setup token while the master key is disabled and no proxy admin exists, minting it on first use."""
    if not master_key_disabled_at_load() or await users.proxy_admin_exists():
        return
    sys.stderr.write(_banner(await config.edit_param(SETUP_TOKEN_PARAM, _kept_or_new_token)))


@router.post(FIRST_ADMIN_ROUTE, tags=["Internal User management"], response_model=FirstAdminResponse)
async def create_first_admin(data: FirstAdminRequest) -> FirstAdminResponse:
    """
    Create the first proxy admin and its key with the one-time setup token the proxy prints at startup.

    Answers only when `general_settings.disable_master_key` is on. The token works once, and stops working as soon
    as any proxy admin exists. Leave out `user_id` to get a generated one.
    """
    from litellm.proxy.management_endpoints.key_management_endpoints import (
        generate_key_helper_fn,  # pyright: ignore[reportUnknownVariableType]  # legacy untyped helper, result validated by _Token
    )
    from litellm.proxy.proxy_server import prisma_client

    if not master_key_disabled_at_load():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )
    config: Final = ConfigRepository(prisma_client, use_writer=True)
    stored: Final = await config.get_param(SETUP_TOKEN_PARAM)
    token: Final = None if stored is None else _stored_token(stored.param_value)
    if token is None:
        raise HTTPException(status_code=status.HTTP_410_GONE, detail=_NO_LONGER_VALID)
    if not hmac.compare_digest(token.encode(), data.setup_token.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid setup token.")
    claimed: Final = await config.table.delete_many(where={"param_name": SETUP_TOKEN_PARAM})
    if claimed == 0 or await UserRepository(prisma_client, use_writer=True).proxy_admin_exists():
        raise HTTPException(status_code=status.HTTP_410_GONE, detail=_NO_LONGER_VALID)
    user_id: Final = data.user_id or str(uuid.uuid4())
    minted: Final = _Token.model_validate(
        await generate_key_helper_fn(request_type="user", user_id=user_id, user_role=LitellmUserRoles.PROXY_ADMIN.value)
    )
    return FirstAdminResponse(user_id=user_id, key=minted.token)
