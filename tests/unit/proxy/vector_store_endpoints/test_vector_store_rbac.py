"""
Tests for RBAC enforcement on vector store management endpoints.

Verifies that check_feature_access_for_user is called and that a 403 is
raised when vector stores are disabled for internal users.
"""

from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth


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
async def test_list_vector_stores_allowed_when_not_disabled():
    """list_vector_stores should not raise 403 when vector stores are not disabled."""
    from litellm.proxy.vector_store_endpoints.management_endpoints import (
        list_vector_stores,
    )

    import litellm

    user = _make_internal_user()
    mock_prisma = MagicMock()
    mock_prisma.db.litellm_managedvectorstorestable.find_many = AsyncMock(return_value=[])

    with patch.dict("litellm.proxy.proxy_server.general_settings", _ENABLED_GS, clear=True):
        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            with patch.object(litellm, "vector_store_registry", None):
                with patch(
                    "litellm.proxy.vector_store_endpoints.management_endpoints.VectorStoreRegistry.get_vector_stores_from_db",
                    new=AsyncMock(return_value=[]),
                ):
                    # Must not raise any HTTPException — if mocking is incomplete the
                    # test should fail loudly rather than silently swallowing errors.
                    await list_vector_stores(user_api_key_dict=user)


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


def _vector_store_table() -> MagicMock:
    table: Final = MagicMock()
    table.find_unique = AsyncMock(return_value=None)
    table.create = AsyncMock(
        side_effect=lambda data: MagicMock(model_dump=MagicMock(return_value={**data, "litellm_params": {}}))
    )
    return table


_CREDENTIAL_PLACEMENTS: Final = (
    {"litellm_credential_name": "team-b-key"},
    {"litellm_params": {"litellm_credential_name": "team-b-key"}},
    {"litellm_params": {"litellm_embedding_config": {"litellm_credential_name": "team-b-key"}}},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("placement", _CREDENTIAL_PLACEMENTS, ids=["top_level", "litellm_params", "embedding_config"])
@pytest.mark.parametrize("role", [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY])
async def test_new_vector_store_refuses_a_stored_credential_from_a_non_admin(
    placement: Mapping[str, object], role: LitellmUserRoles
) -> None:
    """A vector store's credential runs every search on it, and stored credentials are proxy-wide,
    so registering one would let any key search on another team's provider key."""
    import litellm
    from litellm.proxy.vector_store_endpoints.management_endpoints import new_vector_store

    table: Final = _vector_store_table()
    with (
        patch.dict("litellm.proxy.proxy_server.general_settings", _ENABLED_GS, clear=True),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock(db=MagicMock(litellm_managedvectorstorestable=table))),
        patch.object(litellm, "vector_store_registry", None),
        pytest.raises(HTTPException) as exc_info,
    ):
        await new_vector_store(
            vector_store={"vector_store_id": "vs-1", "custom_llm_provider": "openai", **placement},
            user_api_key_dict=UserAPIKeyAuth(user_role=role.value, user_id="user-1"),
        )

    assert exc_info.value.status_code == 403
    assert "litellm_credential_name" in exc_info.value.detail
    table.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("placement", _CREDENTIAL_PLACEMENTS, ids=["top_level", "litellm_params", "embedding_config"])
async def test_new_vector_store_lets_a_proxy_admin_attach_a_stored_credential(placement: Mapping[str, object]) -> None:
    import litellm
    from litellm.proxy.vector_store_endpoints.management_endpoints import new_vector_store

    table: Final = _vector_store_table()
    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock(db=MagicMock(litellm_managedvectorstorestable=table))),
        patch.object(litellm, "vector_store_registry", None),
    ):
        result: Final = await new_vector_store(
            vector_store={"vector_store_id": "vs-1", "custom_llm_provider": "openai", **placement},
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN.value, user_id="admin-1"),
        )

    assert result["status"] == "success"
    table.create.assert_awaited_once()
    assert "team-b-key" in str(table.create.await_args.kwargs["data"])


@pytest.mark.asyncio
async def test_new_vector_store_lets_anyone_attach_a_stored_credential_once_client_side_credentials_are_on() -> None:
    import litellm
    from litellm.proxy.vector_store_endpoints.management_endpoints import new_vector_store

    table: Final = _vector_store_table()
    with (
        patch.dict("litellm.proxy.proxy_server.general_settings", {"allow_client_side_credentials": True}, clear=True),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock(db=MagicMock(litellm_managedvectorstorestable=table))),
        patch.object(litellm, "vector_store_registry", None),
    ):
        result: Final = await new_vector_store(
            vector_store={"vector_store_id": "vs-1", "custom_llm_provider": "openai", "litellm_credential_name": "team-b-key"},
            user_api_key_dict=_make_internal_user(),
        )

    assert result["status"] == "success"
    assert "team-b-key" in str(table.create.await_args.kwargs["data"])


@pytest.mark.asyncio
async def test_new_vector_store_without_a_stored_credential_stays_open_to_internal_users() -> None:
    import litellm
    from litellm.proxy.vector_store_endpoints.management_endpoints import new_vector_store

    table: Final = _vector_store_table()
    with (
        patch.dict("litellm.proxy.proxy_server.general_settings", _ENABLED_GS, clear=True),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock(db=MagicMock(litellm_managedvectorstorestable=table))),
        patch.object(litellm, "vector_store_registry", None),
    ):
        result: Final = await new_vector_store(
            vector_store={"vector_store_id": "vs-1", "custom_llm_provider": "openai", "litellm_credential_name": None},
            user_api_key_dict=_make_internal_user(),
        )

    assert result["status"] == "success"


# ---------------------------------------------------------------------------
# Admin user is never blocked
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_vector_stores_admin_not_blocked():
    """Proxy admin should never be blocked, even when vector stores are disabled."""
    from litellm.proxy.vector_store_endpoints.management_endpoints import (
        list_vector_stores,
    )

    import litellm

    admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
        user_id="admin-1",
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_managedvectorstorestable.find_many = AsyncMock(return_value=[])

    with patch.dict("litellm.proxy.proxy_server.general_settings", _DISABLED_GS, clear=True):
        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            with patch.object(litellm, "vector_store_registry", None):
                with patch(
                    "litellm.proxy.vector_store_endpoints.management_endpoints.VectorStoreRegistry.get_vector_stores_from_db",
                    new=AsyncMock(return_value=[]),
                ):
                    # Must not raise any HTTPException — admin is always allowed.
                    await list_vector_stores(user_api_key_dict=admin)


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
async def test_list_vector_stores_accepts_non_positive_page_like_base(page):
    from litellm.proxy.vector_store_endpoints.management_endpoints import (
        list_vector_stores,
    )

    import litellm

    admin: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
        user_id="admin-1",
    )

    mock_prisma: Final = MagicMock()
    mock_prisma.db.litellm_managedvectorstorestable.find_many = AsyncMock(return_value=[])

    with patch.dict("litellm.proxy.proxy_server.general_settings", _DISABLED_GS, clear=True):
        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            with patch.object(litellm, "vector_store_registry", None):
                with patch(
                    "litellm.proxy.vector_store_endpoints.management_endpoints.VectorStoreRegistry.get_vector_stores_from_db",
                    new=AsyncMock(return_value=[]),
                ):
                    response: Final = await list_vector_stores(user_api_key_dict=admin, page=page, page_size=10)

    assert response["current_page"] == page
    assert response["total_count"] == 0
    assert response["data"] == []
