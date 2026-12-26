"""The ordinary key routes leave a session's key alone, so its end date and budget can't be moved behind the session."""

from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.requests import Request

import litellm.proxy.proxy_server as server
from litellm.proxy._types import (
    BlockKeyRequest,
    LiteLLM_VerificationToken,
    LitellmUserRoles,
    ProxyException,
    RegenerateKeyRequest,
    ResetSpendRequest,
    UpdateKeyRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management_endpoints import key_management_endpoints as keys

KEY_HASH: Final = "a" * 64
ADMIN: Final = UserAPIKeyAuth(api_key="admin", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
REQUEST: Final = Request({"type": "http", "method": "POST", "path": "/key/update", "headers": [], "query_string": b""})

CHANGES: Final[dict[str, Callable[[], Awaitable[object]]]] = {
    "update": lambda: keys.update_key_fn(REQUEST, UpdateKeyRequest(key=KEY_HASH, max_budget=99), ADMIN, None),
    "regenerate": lambda: keys.regenerate_key_fn(KEY_HASH, RegenerateKeyRequest(), ADMIN, None),
    "reset_spend": lambda: keys.reset_key_spend_fn(KEY_HASH, ResetSpendRequest(reset_to=0), ADMIN, None),
    "block": lambda: keys.block_key(BlockKeyRequest(key=KEY_HASH), REQUEST, ADMIN, None),
    "unblock": lambda: keys.unblock_key(BlockKeyRequest(key=KEY_HASH), REQUEST, ADMIN, None),
}


@pytest.mark.parametrize("change", CHANGES)
async def test_an_admin_cannot_change_a_sessions_key_through_the_key_routes(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    row: Final = LiteLLM_VerificationToken(token=KEY_HASH, key_type="agent_session", spend=1.0)
    table: Final = MagicMock(
        find_unique=AsyncMock(return_value=row),
        find_first=AsyncMock(return_value=row),
        find_many=AsyncMock(return_value=[row]),
        update=AsyncMock(),
        update_many=AsyncMock(),
    )
    database: Final = SimpleNamespace(litellm_verificationtoken=table)
    monkeypatch.setattr(server, "premium_user", True)
    monkeypatch.setattr(server, "prisma_client", MagicMock(db=database, writer_db=database))

    with pytest.raises(ProxyException, match="belongs to an agent session") as refused:
        await CHANGES[change]()

    assert refused.value.code == "400"
    table.update.assert_not_awaited()
    table.update_many.assert_not_awaited()
