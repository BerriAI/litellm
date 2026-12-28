"""
Tests for RBAC enforcement on vector store management endpoints.

Verifies that check_feature_access_for_user is called and that a 403 is
raised when vector stores are disabled for internal users.
"""

from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.types.vector_stores import LiteLLM_ManagedVectorStore


@pytest.fixture
def vector_store_rows(monkeypatch: pytest.MonkeyPatch, row_stores: None) -> AsyncMock:
    import litellm
    from litellm.proxy import proxy_server

    client: Final = MagicMock()
    rows: Final = AsyncMock(return_value=[])
    client.db.litellm_managedvectorstorestable.find_many = rows
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    monkeypatch.setattr(litellm, "vector_store_registry", None)
    return rows


def _make_internal_user(user_id: str = "user-1") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        user_id=user_id,
    )


_DISABLED_GS = {
    "disable_vector_stores_for_internal_users": True,
    "allow_vector_stores_for_team_admins": False,
}

_ENABLED_GS: dict = {}


# ---------------------------------------------------------------------------
# list_vector_stores
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_vector_stores_blocked_when_disabled():
    from litellm.proxy.vector_store_endpoints.management_endpoints import (
        list_vector_stores,
    )

    user = _make_internal_user()
    with patch.dict("litellm.proxy.proxy_server.general_settings", _DISABLED_GS, clear=True):
        with pytest.raises(HTTPException) as exc_info:
            await list_vector_stores(user_api_key_dict=user)
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_list_vector_stores_allowed_when_not_disabled(vector_store_rows: AsyncMock) -> None:
    """list_vector_stores should not raise 403 when vector stores are not disabled."""
    from litellm.proxy.vector_store_endpoints.management_endpoints import (
        list_vector_stores,
    )

    user: Final = _make_internal_user()
    with patch.dict("litellm.proxy.proxy_server.general_settings", _ENABLED_GS, clear=True):
        response: Final = await list_vector_stores(user_api_key_dict=user)
    assert response["data"] == []


# ---------------------------------------------------------------------------
# new_vector_store
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_new_vector_store_blocked_when_disabled():
    from litellm.proxy.vector_store_endpoints.management_endpoints import (
        new_vector_store,
    )
    from litellm.types.vector_stores import LiteLLM_ManagedVectorStore

    user = _make_internal_user()
    vs = LiteLLM_ManagedVectorStore(vector_store_id="vs-1", custom_llm_provider="openai")  # type: ignore[call-arg]

    with patch.dict("litellm.proxy.proxy_server.general_settings", _DISABLED_GS, clear=True):
        with pytest.raises(HTTPException) as exc_info:
            await new_vector_store(vector_store=vs, user_api_key_dict=user)
    assert exc_info.value.status_code == 403


# ---------------------------------------------------------------------------
# Admin user is never blocked
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_vector_stores_admin_not_blocked(vector_store_rows: AsyncMock) -> None:
    """Proxy admin should never be blocked, even when vector stores are disabled."""
    from litellm.proxy.vector_store_endpoints.management_endpoints import (
        list_vector_stores,
    )

    admin: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
        user_id="admin-1",
    )

    vector_store_rows.return_value = [LiteLLM_ManagedVectorStore(vector_store_id="visible", team_id="other")]
    with patch.dict("litellm.proxy.proxy_server.general_settings", _DISABLED_GS, clear=True):
        response: Final = await list_vector_stores(user_api_key_dict=admin)
    assert [store["vector_store_id"] for store in response["data"]] == ["visible"]


@pytest.mark.asyncio
@pytest.mark.parametrize("page_size", [0, -5])
async def test_list_vector_stores_rejects_non_positive_page_size_with_400(page_size):
    from litellm.proxy.vector_store_endpoints.management_endpoints import (
        list_vector_stores,
    )

    with pytest.raises(HTTPException) as exc_info:
        await list_vector_stores(user_api_key_dict=_make_internal_user(), page=1, page_size=page_size)

    assert exc_info.value.status_code == 400, exc_info.value.detail
    assert "page_size" in exc_info.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("page", [0, -1])
async def test_list_vector_stores_accepts_non_positive_page_like_base(page: int, vector_store_rows: AsyncMock) -> None:
    from litellm.proxy.vector_store_endpoints.management_endpoints import (
        list_vector_stores,
    )

    admin: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
        user_id="admin-1",
    )

    with patch.dict("litellm.proxy.proxy_server.general_settings", _DISABLED_GS, clear=True):
        response: Final = await list_vector_stores(user_api_key_dict=admin, page=page, page_size=10)

    assert response["current_page"] == page
    assert response["total_count"] == 0
    assert response["data"] == []
