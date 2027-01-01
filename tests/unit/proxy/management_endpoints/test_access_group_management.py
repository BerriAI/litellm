"""
Test access group management endpoints
"""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


from litellm import Router
from litellm.proxy.management_endpoints.model_management_endpoints import (
    ReconcileOutcome,
)


@pytest.mark.asyncio
async def test_create_duplicate_access_group_fails():
    """
    Test that creating an access group with a name that already exists returns 409 error.

    Scenario: User creates "production-models" access group, then tries to create it again.
    Should fail with 409 Conflict.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    # Mock dependencies - use exact model name (not wildcard)
    mock_router = Router(
        model_list=[
            {
                "model_name": "gpt-4",  # Exact model name
                "litellm_params": {
                    "model": "gpt-4",
                    "api_key": "fake-key",
                },
            }
        ]
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(
        return_value=[
            MagicMock(
                model_id="1",
                model_name="gpt-4",
                model_info={"access_groups": ["production-models"]},  # Already exists
            )
        ]
    )

    mock_user = UserAPIKeyAuth(
        user_id="test_admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    request_data = NewModelGroupRequest(
        access_group="production-models",
        model_names=["gpt-4"],
    )

    # Mock the imported dependencies from proxy_server (where they're actually imported from)
    with (
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
    ):
        # Should raise 409 Conflict
        with pytest.raises(HTTPException) as exc_info:
            await create_model_group(data=request_data, user_api_key_dict=mock_user)

        assert exc_info.value.status_code == 409
        assert "already exists" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_create_access_group_with_model_ids_tags_only_specific_deployments():
    """
    Test that using model_ids only tags the specific deployments, not all
    deployments sharing the same model_name.

    Fixes: https://github.com/BerriAI/litellm/issues/21544
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    deploy_a = MagicMock(model_id="deploy-A", model_name="gpt-4o", model_info={})

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_proxymodeltable.find_unique = AsyncMock(return_value=deploy_a)
    mock_prisma.db.litellm_proxymodeltable.update = AsyncMock()

    mock_user = UserAPIKeyAuth(
        user_id="test_admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    request_data = NewModelGroupRequest(
        access_group="production-models",
        model_ids=["deploy-A"],
    )

    with (
        patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.clear_cache",
            new=AsyncMock(return_value=ReconcileOutcome(still_desired=None, live_after=None)),
        ),
    ):
        response = await create_model_group(data=request_data, user_api_key_dict=mock_user)

    assert response.models_updated == 1
    assert response.model_ids == ["deploy-A"]
    mock_prisma.db.litellm_proxymodeltable.find_unique.assert_called_once_with(where={"model_id": "deploy-A"})
    assert mock_prisma.db.litellm_proxymodeltable.update.call_count == 1
    update_call = mock_prisma.db.litellm_proxymodeltable.update.call_args
    assert update_call.kwargs["where"] == {"model_id": "deploy-A"}


@pytest.mark.asyncio
async def test_create_access_group_with_model_names_tags_all_deployments():
    """
    Test backward compat: model_names still tags ALL deployments sharing that model_name.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    deploy_a = MagicMock(model_id="deploy-A", model_name="gpt-4o", model_info={})
    deploy_b = MagicMock(model_id="deploy-B", model_name="gpt-4o", model_info={})
    deploy_c = MagicMock(model_id="deploy-C", model_name="gpt-4o", model_info={})

    mock_router = Router(
        model_list=[
            {
                "model_name": "gpt-4o",
                "litellm_params": {"model": "gpt-4o", "api_key": "fake-key"},
                "model_info": {"id": deployment_id, "db_model": True},
            }
            for deployment_id in ("deploy-A", "deploy-B", "deploy-C")
        ]
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(side_effect=[[], [deploy_a, deploy_b, deploy_c]])
    mock_prisma.db.litellm_proxymodeltable.update = AsyncMock()

    mock_user = UserAPIKeyAuth(
        user_id="test_admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    request_data = NewModelGroupRequest(access_group="production-models", model_names=["gpt-4o"])

    with (
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.clear_cache",
            new=AsyncMock(return_value=ReconcileOutcome(still_desired=None, live_after=None)),
        ),
    ):
        response = await create_model_group(data=request_data, user_api_key_dict=mock_user)

    assert response.models_updated == 3
    assert response.model_names == ["gpt-4o"]
    assert mock_prisma.db.litellm_proxymodeltable.update.call_count == 3


@pytest.mark.asyncio
async def test_create_access_group_model_ids_takes_priority_over_model_names():
    """
    Test that when both model_ids and model_names are provided, model_ids is used.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    deploy_a = MagicMock(model_id="deploy-A", model_name="gpt-4o", model_info={})

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_proxymodeltable.find_unique = AsyncMock(return_value=deploy_a)
    mock_prisma.db.litellm_proxymodeltable.update = AsyncMock()

    mock_user = UserAPIKeyAuth(
        user_id="test_admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    request_data = NewModelGroupRequest(
        access_group="production-models",
        model_names=["gpt-4o"],
        model_ids=["deploy-A"],
    )

    with (
        patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.clear_cache",
            new=AsyncMock(return_value=ReconcileOutcome(still_desired=None, live_after=None)),
        ),
    ):
        response = await create_model_group(data=request_data, user_api_key_dict=mock_user)

    assert response.models_updated == 1
    mock_prisma.db.litellm_proxymodeltable.find_unique.assert_called_once_with(where={"model_id": "deploy-A"})


@pytest.mark.asyncio
async def test_create_access_group_requires_model_names_or_model_ids():
    """
    Test that creating an access group without model_names or model_ids fails.
    """
    from fastapi import HTTPException
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    mock_user = UserAPIKeyAuth(
        user_id="test_admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    request_data = NewModelGroupRequest(access_group="production-models")

    with (
        patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await create_model_group(data=request_data, user_api_key_dict=mock_user)
        assert exc_info.value.status_code == 400
        assert "model_names or model_ids" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_create_access_group_invalid_model_id_returns_400():
    """
    Test that passing a non-existent model_id returns 400 error.
    """
    from fastapi import HTTPException
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_proxymodeltable.find_unique = AsyncMock(return_value=None)

    mock_user = UserAPIKeyAuth(
        user_id="test_admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    request_data = NewModelGroupRequest(
        access_group="production-models",
        model_ids=["non-existent-id"],
    )

    with (
        patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.clear_cache",
            new=AsyncMock(return_value=ReconcileOutcome(still_desired=None, live_after=None)),
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await create_model_group(data=request_data, user_api_key_dict=mock_user)
        assert exc_info.value.status_code == 400
        assert "non-existent-id" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_create_access_group_surfaces_dropped_models():
    """An access-group write whose reload does not leave the tagged models live on this
    pod must report the drop through this file's HTTPException contract, not a 200."""
    from fastapi import HTTPException

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    deploy_a = MagicMock(model_id="deploy-A", model_name="gpt-4o", model_info={})

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_proxymodeltable.find_unique = AsyncMock(return_value=deploy_a)
    mock_prisma.db.litellm_proxymodeltable.update = AsyncMock()

    mock_user = UserAPIKeyAuth(user_id="test_admin", user_role=LitellmUserRoles.PROXY_ADMIN)

    wiped_router = MagicMock()
    wiped_router.registry.return_value.names.side_effect = [["deploy-A"], []]
    with (
        patch("litellm.proxy.proxy_server.llm_router", wiped_router),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.clear_cache",
            new=AsyncMock(return_value=ReconcileOutcome(still_desired=None, live_after=None)),
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await create_model_group(
                data=NewModelGroupRequest(access_group="production-models", model_ids=["deploy-A"]),
                user_api_key_dict=mock_user,
            )

    assert exc_info.value.status_code == 500
    assert "deploy-A" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_create_access_group_trusts_reload_snapshot_over_post_lock_fresh_read():
    """A concurrent reconcile sampled after the lock is released must not make this
    write's reload look like it dropped the tagged model: the verdict has to judge from
    the ReconcileOutcome the reload captured under the lock, not a fresh router read."""
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    deploy_a = MagicMock(model_id="deploy-A", model_name="gpt-4o", model_info={})

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_proxymodeltable.find_unique = AsyncMock(return_value=deploy_a)
    mock_prisma.db.litellm_proxymodeltable.update = AsyncMock()

    concurrently_wiped_router = MagicMock()
    concurrently_wiped_router.registry.return_value.names.side_effect = [["deploy-A"], []]
    with (
        patch("litellm.proxy.proxy_server.llm_router", concurrently_wiped_router),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.clear_cache",
            new=AsyncMock(
                return_value=ReconcileOutcome(still_desired=frozenset({"deploy-A"}), live_after=frozenset({"deploy-A"}))
            ),
        ),
    ):
        response = await create_model_group(
            data=NewModelGroupRequest(access_group="production-models", model_ids=["deploy-A"]),
            user_api_key_dict=UserAPIKeyAuth(user_id="test_admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert response.models_updated == 1
    assert concurrently_wiped_router.registry.return_value.names.call_count == 1
    concurrently_wiped_router.registry.return_value.names.assert_called_once_with(kind="ids")


@pytest.mark.asyncio
async def test_tag_deployment_parses_string_model_info_and_refuses_corrupt():
    """The model_info column can arrive as its JSON string; tagging must parse it rather
    than crash, and must refuse to rewrite a present-but-unreadable value."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        _tag_deployment_with_access_group,
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.update = AsyncMock()

    pair = await _tag_deployment_with_access_group(
        model_id="deploy-str",
        model_info='{"access_groups": ["existing"]}',
        access_group="new-group",
        prisma_client=mock_prisma,
    )
    assert pair is not None
    assert pair[0] == "deploy-str"
    assert pair[1]["access_groups"] == ["existing", "new-group"]

    with pytest.raises(ValueError, match="deploy-corrupt"):
        await _tag_deployment_with_access_group(
            model_id="deploy-corrupt",
            model_info="{not json",
            access_group="new-group",
            prisma_client=mock_prisma,
        )


@pytest.mark.asyncio
async def test_delete_access_group_ignores_models_that_were_already_dead():
    """A metadata-only strip over a model this pod never served must not fail the write;
    the model's deadness predates the request, and blaming it here would make a broken
    model block every access-group fix that touches it."""
    deploy_broken = MagicMock(
        model_id="deploy-broken", model_name="broken-model", model_info={"access_groups": ["doomed-group"]}
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[deploy_broken])
    mock_prisma.db.litellm_proxymodeltable.update = AsyncMock()
    mock_prisma.db.litellm_modelaccessgroupbudgettable.delete = AsyncMock(return_value=None)

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        delete_access_group,
    )

    never_served_router = MagicMock()
    never_served_router.registry.return_value.names.return_value = []
    with (
        patch("litellm.proxy.proxy_server.llm_router", never_served_router),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.clear_cache",
            new=AsyncMock(return_value=ReconcileOutcome(still_desired=None, live_after=None)),
        ),
    ):
        response = await delete_access_group(
            access_group="doomed-group",
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
            auth_cache=_FakeAuthCache(),
        )

    assert response.models_updated == 1
    mock_prisma.db.litellm_proxymodeltable.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_access_group_read_through_recovers_model_created_on_sibling_replica():
    """Regression: an access group referencing a model that another replica just wrote
    to the DB must be created instead of 400ing until the periodic config reload."""
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    from types import SimpleNamespace

    model_name = "e2e-ag-sibling-replica-model"
    db_row = SimpleNamespace(
        model_id=f"{model_name}-id",
        model_name=model_name,
        litellm_params={"model": "openai/gpt-4o", "api_key": "fake", "mock_response": "hi"},
        model_info={},
        blocked=False,
    )

    mock_router = Router(
        model_list=[
            {
                "model_name": "some-other-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"},
            }
        ]
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(side_effect=[[db_row], [], [db_row]])
    mock_prisma.db.litellm_proxymodeltable.update = AsyncMock()

    with (
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch("litellm.proxy.proxy_server.store_model_in_db", True),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.clear_cache",
            new=AsyncMock(return_value=ReconcileOutcome(still_desired=None, live_after=None)),
        ),
    ):
        response = await create_model_group(
            data=NewModelGroupRequest(access_group="replica-lag-group", model_names=[model_name]),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert response.models_updated == 1
    assert response.model_names == [model_name]
    assert mock_prisma.db.litellm_proxymodeltable.find_many.await_args_list[0].kwargs["where"] == {
        "model_name": model_name
    }


@pytest.mark.asyncio
async def test_create_access_group_model_missing_everywhere_still_400s():
    from fastapi import HTTPException

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    model_name = "e2e-ag-model-nobody-created"
    mock_router = Router(
        model_list=[
            {
                "model_name": "some-other-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"},
            }
        ]
    )
    mock_prisma = MagicMock()
    mock_prisma.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch("litellm.proxy.proxy_server.store_model_in_db", True),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await create_model_group(
                data=NewModelGroupRequest(access_group="ghost-group", model_names=[model_name]),
                user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
            )

    assert exc_info.value.status_code == 400
    assert model_name in str(exc_info.value.detail)


@dataclass
class _FakeBudgetRow:
    budget_id: str
    max_budget: float | None = None
    soft_budget: float | None = None
    budget_duration: str | None = None
    budget_reset_at: datetime | None = None

    def model_dump(self) -> Mapping[str, object]:
        return {
            "budget_id": self.budget_id,
            "max_budget": self.max_budget,
            "soft_budget": self.soft_budget,
            "budget_duration": self.budget_duration,
            "budget_reset_at": self.budget_reset_at,
            "budget_limits": None,
        }


@dataclass
class _FakeAccessGroupBudgetRow:
    access_group_name: str
    budget_id: str | None = None
    spend: float = 0.0
    litellm_budget_table: _FakeBudgetRow | None = None


@dataclass
class _FakeDeployment:
    model_id: str
    model_name: str
    model_info: dict


class _FakeBudgetTable:
    """Stands in for litellm_budgettable so a test can see whether a budget row was created,
    updated in place, or left orphaned."""

    def __init__(self, journal: list[str]) -> None:
        self.journal = journal
        self.rows: dict[str, _FakeBudgetRow] = {}
        self.create_calls: list[dict] = []
        self.update_calls: list[tuple[str, dict]] = []
        self.deleted_ids: list[str] = []
        self._sequence = 0

    async def find_unique(self, where: Mapping[str, str]) -> _FakeBudgetRow | None:
        return self.rows.get(where["budget_id"])

    async def create(self, data, include=None):
        self._sequence += 1
        budget_id = str(data.get("budget_id") or f"budget-{self._sequence}")
        row = _FakeBudgetRow(
            budget_id=budget_id,
            max_budget=data.get("max_budget"),
            soft_budget=data.get("soft_budget"),
            budget_duration=data.get("budget_duration"),
        )
        self.rows[budget_id] = row
        self.create_calls.append(dict(data))
        self.journal.append(f"budget_table.create:{budget_id}")
        return row

    async def update(self, where, data, include=None):
        budget_id = where["budget_id"]
        self.update_calls.append((budget_id, dict(data)))
        self.journal.append(f"budget_table.update:{budget_id}")
        row = self.rows.get(budget_id)
        if row is None:
            return None
        for field_name in ("max_budget", "soft_budget", "budget_duration"):
            if data.get(field_name) is not None:
                setattr(row, field_name, data[field_name])
        return row

    async def delete(self, where, include=None):
        budget_id = where["budget_id"]
        self.journal.append(f"budget_table.delete:{budget_id}")
        self.deleted_ids.append(budget_id)
        return self.rows.pop(budget_id, None)


class _FakeAccessGroupBudgetTable:
    """Stands in for litellm_modelaccessgroupbudgettable, resolving `include` against the fake
    budget table the way prisma resolves the relation."""

    def __init__(self, journal: list[str], budget_table: _FakeBudgetTable) -> None:
        self.journal = journal
        self.budget_table = budget_table
        self.rows: dict[str, _FakeAccessGroupBudgetRow] = {}
        self.upsert_calls: list[dict] = []

    def _resolve(self, row, include):
        if row is None:
            return None
        row.litellm_budget_table = (
            self.budget_table.rows.get(row.budget_id) if include and row.budget_id is not None else None
        )
        return row

    async def find_unique(self, where, include=None):
        return self._resolve(self.rows.get(where["access_group_name"]), include)

    async def find_many(self, include=None):
        self.journal.append("access_group_budget.find_many")
        return [self._resolve(row, include) for row in self.rows.values()]

    async def upsert(self, where, data, include=None):
        access_group_name = where["access_group_name"]
        self.upsert_calls.append(dict(data))
        self.journal.append(f"access_group_budget.upsert:{access_group_name}")
        existing = self.rows.get(access_group_name)
        payload = data["update"] if existing is not None else data["create"]
        row = existing or _FakeAccessGroupBudgetRow(access_group_name=access_group_name)
        row.budget_id = payload.get("budget_id")
        self.rows[access_group_name] = row
        return self._resolve(row, include)

    async def delete(self, where, include=None):
        access_group_name = where["access_group_name"]
        self.journal.append(f"access_group_budget.delete:{access_group_name}")
        return self.rows.pop(access_group_name, None)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class _FakeModelTable:
    def __init__(self, journal: list[str], deployments, failing_model_ids=frozenset()) -> None:
        self.journal = journal
        self.deployments = list(deployments)
        self.failing_model_ids = failing_model_ids
        self.updates: list[tuple[dict, dict]] = []
        self.rows_locked_by_another_session: frozenset[str] = frozenset()
        self.group_locked_by_another_session = False
        self.edits_the_other_session_commits: dict[str, dict] = {}
        self.other_session_commits_after_refusals: int | None = None
        self.lock_refusals = 0

    async def find_many(self, where=None, **kwargs):
        model_names = (where or {}).get("model_name", {}).get("in")
        model_ids = (where or {}).get("model_id", {}).get("in")
        return [
            d
            for d in self.deployments
            if (model_names is None or d.model_name in model_names) and (model_ids is None or d.model_id in model_ids)
        ]

    def lock_group(self, wait):
        if not self.group_locked_by_another_session:
            return True
        if wait:
            raise TimeoutError("lock_timeout expired waiting for the access group lock")
        self._refuse_lock()
        return False

    def lock_rows(self, model_ids, skip_locked):
        held = self.rows_locked_by_another_session.intersection(model_ids)
        if not held:
            return list(model_ids)
        if not skip_locked:
            raise TimeoutError(f"timed out waiting for the row lock on {sorted(held)}")
        self._refuse_lock()
        return [model_id for model_id in model_ids if model_id not in held]

    def _refuse_lock(self):
        self.lock_refusals += 1
        if self.lock_refusals == self.other_session_commits_after_refusals:
            self._other_session_commits()

    def _other_session_commits(self):
        self.deployments = [
            _FakeDeployment(
                model_id=d.model_id,
                model_name=d.model_name,
                model_info=self.edits_the_other_session_commits.get(d.model_id, d.model_info),
            )
            for d in self.deployments
        ]
        self.rows_locked_by_another_session = frozenset()
        self.group_locked_by_another_session = False

    async def find_unique(self, where, include=None):
        return next((d for d in self.deployments if d.model_id == where["model_id"]), None)

    async def update(self, where, data, include=None):
        if where["model_id"] in self.failing_model_ids:
            raise RuntimeError(f"database write to {where['model_id']} failed")
        self.journal.append(f"model_table.update:{where['model_id']}")
        self.updates.append((dict(where), dict(data)))
        return None

    async def create(self, data, **kwargs):
        raise AssertionError("access group endpoints never create deployments")


class _FakeModelTableBatch:
    """Queues model-table updates and applies them all or none when the batch closes, like a Prisma batch."""

    def __init__(self, model_table: _FakeModelTable) -> None:
        self.model_table = model_table
        self.queued: list[tuple[dict, dict]] = []
        self.litellm_proxymodeltable = SimpleNamespace(update=self._queue_update)

    def _queue_update(self, where, data):
        self.queued.append((dict(where), dict(data)))

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if exc_type is not None:
            return False
        failing = [
            where["model_id"] for where, _ in self.queued if where["model_id"] in self.model_table.failing_model_ids
        ]
        if failing:
            raise RuntimeError(f"batch write to {failing} failed, nothing applied")
        for where, data in self.queued:
            await self.model_table.update(where=where, data=data)
        return False


class _FakeModelTableTx:
    """An interactive transaction on the primary that journals the row lock and the read it guards."""

    def __init__(self, journal: list[str], model_table: _FakeModelTable) -> None:
        self.journal = journal
        self.model_table = model_table
        self.litellm_proxymodeltable = SimpleNamespace(find_many=self._find_many)

    async def query_raw(self, query, *args):
        if "advisory_xact_lock" in query:
            self.journal.append(f"access_group.lock:{args[0]}")
            return [{"locked": self.model_table.lock_group(wait="pg_try_" not in query)}]
        if "FOR UPDATE" in query:
            model_ids = sorted(args[0] if args else (d.model_id for d in self.model_table.deployments))
            self.journal.append(f"model_table.lock:{','.join(model_ids)}")
            locked = self.model_table.lock_rows(model_ids, skip_locked="SKIP LOCKED" in query)
            return [{"model_id": model_id} for model_id in locked]
        self.journal.append(f"model_table.query:{query}")
        return []

    async def _find_many(self):
        self.journal.append("model_table.read")
        return await self.model_table.find_many()

    def batch_(self):
        return _FakeModelTableBatch(self.model_table)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakePrismaClient:
    def __init__(self, journal: list[str], deployments=(), failing_model_ids=frozenset()) -> None:
        self.budget_table = _FakeBudgetTable(journal)
        self.access_group_budget_table = _FakeAccessGroupBudgetTable(journal, self.budget_table)
        self.model_table = _FakeModelTable(journal, deployments, failing_model_ids)
        self.db = SimpleNamespace(
            litellm_budgettable=self.budget_table,
            litellm_customermembertable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
            litellm_customerteamtable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
            litellm_customerorganizationtable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
            litellm_modelaccessgroupbudgettable=self.access_group_budget_table,
            litellm_proxymodeltable=self.model_table,
            tx=lambda timeout=None: _FakeModelTableTx(journal, self.model_table),
        )
        self.writer_db = self.db

    def jsonify_object(self, data):
        return dict(data)


class _FakeAuthCache:
    """Spy for the auth cache the endpoints evict through. Injected into the endpoint rather than
    patched over the proxy_server global, so dropping the eviction call fails a test."""

    def __init__(self, journal: list[str] | None = None) -> None:
        self.journal = journal if journal is not None else []
        self.deleted_keys: list[str] = []

    async def async_delete_cache(self, key):
        self.deleted_keys.append(key)
        self.journal.append(f"auth_cache.delete:{key}")


def _admin():
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

    return UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)


def _deployment(model_id="deploy-1", model_name="gpt-4o", access_groups=("prod-models",)):
    return _FakeDeployment(
        model_id=model_id,
        model_name=model_name,
        model_info={"access_groups": list(access_groups)},
    )


def _seed_budget(prisma, access_group, spend=0.0, budget_id="budget-seed", **budget_fields):
    prisma.budget_table.rows[budget_id] = _FakeBudgetRow(budget_id=budget_id, **budget_fields)
    prisma.access_group_budget_table.rows[access_group] = _FakeAccessGroupBudgetRow(
        access_group_name=access_group,
        budget_id=budget_id,
        spend=spend,
    )


@contextmanager
def _proxy(prisma, llm_router=None):
    with (
        patch(  # test-quality-ok: the endpoints import proxy_server.prisma_client themselves; no parameter to inject
            "litellm.proxy.proxy_server.prisma_client", prisma
        ),
        patch(  # test-quality-ok: the endpoints import proxy_server.llm_router themselves; no parameter to inject
            "litellm.proxy.proxy_server.llm_router", llm_router
        ),
    ):
        yield


@contextmanager
def _proxy_with_stubbed_reload(prisma):
    """delete_access_group finishes by reloading the router and judging what it serves afterwards.
    Both collaborators it reaches for there are module globals it imports itself, so a fake can only
    get in by patching them; auth_cache and prisma are the ones with a real seam."""
    never_served_router = MagicMock()
    never_served_router.registry.return_value.names.return_value = []
    with (
        _proxy(prisma),
        patch(  # test-quality-ok: live_model_ids_snapshot() reads the llm_router global; the endpoint takes no router
            "litellm.proxy.proxy_server.llm_router", never_served_router
        ),
        patch(  # test-quality-ok: the endpoint calls its module-level clear_cache import; there is no parameter for it
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.clear_cache",
            new=AsyncMock(return_value=ReconcileOutcome(still_desired=None, live_after=None)),
        ),
    ):
        yield


def _serve_model_groups(router, model_groups):
    router.registry.return_value.names.side_effect = lambda model_name=None, *, kind="groups", **_: (
        list(model_groups) if kind == "groups" else []
    )


def _eviction_journal(access_group):
    """Both auth cache keys, in the order a write path has to evict them."""
    from litellm.redis.stores.auth_cache import AuthObject

    return [
        f"auth_cache.delete:{AuthObject.model_access_group(access_group).key}",
        f"auth_cache.delete:{AuthObject.model_access_group_registry().key}",
    ]


def _assert_evicted_after_write(journal, access_group, write_entry):
    """Exactly the two keys, in order, after the DB write. Deliberately not a tail slice: what
    has to hold is that the eviction follows the write, not that nothing follows the eviction."""
    evictions = [entry for entry in journal if entry.startswith("auth_cache.delete:")]
    assert evictions == _eviction_journal(access_group)
    assert journal.index(write_entry) < journal.index(evictions[0])


@pytest.mark.asyncio
async def test_put_access_group_budget_creates_the_row_and_its_budget():
    """First PUT has to create both halves: the budget row it links, and the access group row
    that carries the link and the shared spend."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        set_access_group_budget,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        AccessGroupBudgetRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    cache = _FakeAuthCache()

    with _proxy(prisma):
        response = await set_access_group_budget(
            access_group="prod-models",
            data=AccessGroupBudgetRequest(max_budget=100.0, soft_budget=80.0, budget_duration="30d"),
            user_api_key_dict=_admin(),
            auth_cache=cache,
        )

    assert response.access_group == "prod-models"
    assert response.spend == 0.0
    assert response.budget is not None
    assert response.budget.max_budget == 100.0
    assert response.budget.soft_budget == 80.0
    assert response.budget.budget_duration == "30d"
    assert len(prisma.budget_table.create_calls) == 1
    assert prisma.access_group_budget_table.rows["prod-models"].budget_id == response.budget.budget_id


@pytest.mark.asyncio
async def test_second_put_replaces_the_budget_instead_of_creating_another():
    """PUT is idempotent: a second call must update the budget already linked to the group,
    not leave a second budget row (and a second group row) behind."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        set_access_group_budget,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        AccessGroupBudgetRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    cache = _FakeAuthCache()

    with _proxy(prisma):
        first = await set_access_group_budget(
            access_group="prod-models",
            data=AccessGroupBudgetRequest(max_budget=100.0),
            user_api_key_dict=_admin(),
            auth_cache=cache,
        )
        second = await set_access_group_budget(
            access_group="prod-models",
            data=AccessGroupBudgetRequest(max_budget=250.0),
            user_api_key_dict=_admin(),
            auth_cache=cache,
        )

    assert first.budget is not None and second.budget is not None
    assert second.budget.budget_id == first.budget.budget_id
    assert second.budget.max_budget == 250.0
    assert len(prisma.budget_table.create_calls) == 1
    assert len(prisma.budget_table.rows) == 1
    assert len(prisma.access_group_budget_table.rows) == 1
    assert prisma.budget_table.update_calls[-1][0] == first.budget.budget_id


@pytest.mark.asyncio
async def test_put_access_group_budget_links_an_existing_budget_without_creating_one():
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        set_access_group_budget,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        AccessGroupBudgetRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    prisma.budget_table.rows["shared-budget"] = _FakeBudgetRow(budget_id="shared-budget", max_budget=7.0)
    cache = _FakeAuthCache()

    with _proxy(prisma):
        response = await set_access_group_budget(
            access_group="prod-models",
            data=AccessGroupBudgetRequest(budget_id="shared-budget"),
            user_api_key_dict=_admin(),
            auth_cache=cache,
        )

    assert prisma.budget_table.create_calls == []
    assert response.budget is not None
    assert response.budget.budget_id == "shared-budget"
    assert response.budget.max_budget == 7.0
    assert prisma.access_group_budget_table.rows["prod-models"].budget_id == "shared-budget"


@pytest.mark.asyncio
async def test_put_access_group_budget_rejects_an_empty_body():
    """An empty PUT would register the group as budgeted while enforcing nothing."""
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        set_access_group_budget,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        AccessGroupBudgetRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    cache = _FakeAuthCache()

    with _proxy(prisma), pytest.raises(HTTPException) as exc_info:
        await set_access_group_budget(
            access_group="prod-models",
            data=AccessGroupBudgetRequest(),
            user_api_key_dict=_admin(),
            auth_cache=cache,
        )

    assert exc_info.value.status_code == 400
    assert prisma.access_group_budget_table.rows == {}
    assert cache.deleted_keys == []


@pytest.mark.asyncio
async def test_put_access_group_budget_rejects_explicit_null_max_budget():
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        set_access_group_budget,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        AccessGroupBudgetRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    cache = _FakeAuthCache()

    with _proxy(prisma), pytest.raises(HTTPException) as exc_info:
        await set_access_group_budget(
            access_group="prod-models",
            data=AccessGroupBudgetRequest(max_budget=None),
            user_api_key_dict=_admin(),
            auth_cache=cache,
        )

    assert exc_info.value.status_code == 400
    assert prisma.access_group_budget_table.rows == {}
    assert prisma.budget_table.create_calls == []
    assert cache.deleted_keys == []


@pytest.mark.asyncio
async def test_put_access_group_budget_rejects_an_unparseable_duration():
    """An unparseable duration can only be discovered by the reset job, long after the write."""
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        set_access_group_budget,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        AccessGroupBudgetRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    cache = _FakeAuthCache()

    with _proxy(prisma), pytest.raises(HTTPException) as exc_info:
        await set_access_group_budget(
            access_group="prod-models",
            data=AccessGroupBudgetRequest(max_budget=10.0, budget_duration="every other tuesday"),
            user_api_key_dict=_admin(),
            auth_cache=cache,
        )

    assert exc_info.value.status_code == 400
    assert prisma.budget_table.create_calls == []
    assert prisma.access_group_budget_table.rows == {}


def test_access_group_budget_request_rejects_rate_limit_fields():
    """tpm/rpm/max_parallel_requests are not enforced per access group, so accepting them would
    promise rate limiting that never happens."""
    from pydantic import ValidationError

    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        AccessGroupBudgetRequest,
    )

    for unsupported in ({"tpm_limit": 10}, {"rpm_limit": 10}, {"max_parallel_requests": 10}):
        with pytest.raises(ValidationError):
            AccessGroupBudgetRequest(max_budget=1.0, **unsupported)


@pytest.mark.asyncio
async def test_get_access_group_budget_returns_the_budget_and_the_shared_spend():
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        get_access_group_budget,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    _seed_budget(prisma, "prod-models", spend=42.5, max_budget=100.0, budget_duration="30d")

    with _proxy(prisma):
        response = await get_access_group_budget(access_group="prod-models")

    assert response.access_group == "prod-models"
    assert response.spend == 42.5
    assert response.budget is not None
    assert response.budget.max_budget == 100.0
    assert response.budget.budget_duration == "30d"


@pytest.mark.asyncio
async def test_get_access_group_budget_on_a_budgetless_group_is_200_not_404():
    """A real group that simply has no budget is not an error; only an unknown group is."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        get_access_group_budget,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])

    with _proxy(prisma):
        response = await get_access_group_budget(access_group="prod-models")

    assert response.spend == 0.0
    assert response.budget is None


@pytest.mark.asyncio
async def test_access_group_budget_routes_404_on_an_unknown_group():
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        delete_access_group_budget,
        get_access_group_budget,
        set_access_group_budget,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        AccessGroupBudgetRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    cache = _FakeAuthCache()
    admin = _admin()

    calls = (
        lambda: get_access_group_budget(access_group="ghost-group"),
        lambda: set_access_group_budget(
            access_group="ghost-group",
            data=AccessGroupBudgetRequest(max_budget=1.0),
            user_api_key_dict=admin,
            auth_cache=cache,
        ),
        lambda: delete_access_group_budget(access_group="ghost-group", auth_cache=cache),
    )

    with _proxy(prisma):
        for make_call in calls:
            with pytest.raises(HTTPException) as exc_info:
                await make_call()
            assert exc_info.value.status_code == 404

    assert prisma.budget_table.create_calls == []
    assert prisma.access_group_budget_table.rows == {}


@pytest.mark.asyncio
async def test_delete_access_group_budget_drops_the_row_and_spares_the_shared_budget():
    """The group row goes; the LiteLLM_BudgetTable row it linked survives, as /tag/delete leaves a
    tag's. That row can be shared, so deleting it would be data loss for whatever else points at it."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        delete_access_group_budget,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    _seed_budget(prisma, "prod-models", spend=12.0, max_budget=100.0)
    cache = _FakeAuthCache()

    with _proxy(prisma):
        response = await delete_access_group_budget(access_group="prod-models", auth_cache=cache)

    assert response.budget_deleted is True
    assert prisma.access_group_budget_table.rows == {}
    assert prisma.budget_table.deleted_ids == []
    assert prisma.budget_table.rows["budget-seed"].max_budget == 100.0


@pytest.mark.asyncio
async def test_delete_access_group_budget_on_a_budgetless_group_still_evicts():
    """budget_deleted is False, but the group can still be sitting in the cached registry of
    budgeted groups, so the eviction has to run whether or not a row was there to drop."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        delete_access_group_budget,
    )

    journal: list[str] = []
    prisma = _FakePrismaClient(journal, deployments=[_deployment()])
    cache = _FakeAuthCache(journal)

    with _proxy(prisma):
        response = await delete_access_group_budget(access_group="prod-models", auth_cache=cache)

    assert response.budget_deleted is False
    assert prisma.budget_table.deleted_ids == []
    _assert_evicted_after_write(journal, "prod-models", "access_group_budget.delete:prod-models")


@pytest.mark.asyncio
async def test_deleting_the_access_group_strips_deployments_before_dropping_the_budget():
    """Ordering is the point: stripping first means a failure leaves an unreachable budget row,
    while the reverse leaves a live group whose enforcement silently vanished. The shared
    LiteLLM_BudgetTable row survives here too."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        delete_access_group,
    )

    journal: list[str] = []
    prisma = _FakePrismaClient(journal, deployments=[_deployment()])
    _seed_budget(prisma, "prod-models", spend=3.0, max_budget=100.0)
    cache = _FakeAuthCache()

    with _proxy_with_stubbed_reload(prisma):
        response = await delete_access_group(access_group="prod-models", user_api_key_dict=_admin(), auth_cache=cache)

    assert response.models_updated == 1
    assert prisma.access_group_budget_table.rows == {}
    assert prisma.budget_table.deleted_ids == []
    assert prisma.budget_table.rows["budget-seed"].max_budget == 100.0
    assert journal.index("model_table.update:deploy-1") < journal.index("access_group_budget.delete:prod-models")


@pytest.mark.asyncio
async def test_access_group_info_surfaces_the_budget_and_spend():
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        get_access_group_info,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment()])
    _seed_budget(prisma, "prod-models", spend=9.5, max_budget=100.0, soft_budget=50.0)

    with _proxy(prisma):
        info = await get_access_group_info(access_group="prod-models", user_api_key_dict=_admin())

    assert info.model_names == ["gpt-4o"]
    assert info.spend == 9.5
    assert info.budget is not None
    assert info.budget.max_budget == 100.0
    assert info.budget.soft_budget == 50.0


@pytest.mark.asyncio
async def test_list_access_groups_carries_each_group_budget_and_spend():
    """The dashboard renders the budget column straight off the listing, so a group's budget has to
    ride along with it rather than needing a follow-up read per row."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        list_access_groups,
    )

    journal: list[str] = []
    prisma = _FakePrismaClient(
        journal,
        deployments=[
            _deployment(model_id="deploy-1", model_name="gpt-4o", access_groups=("prod-models",)),
            _deployment(model_id="deploy-2", model_name="gpt-4o-mini", access_groups=("free-models",)),
        ],
    )
    _seed_budget(prisma, "prod-models", spend=9.5, max_budget=100.0, budget_duration="30d")

    with _proxy(prisma):
        listing = await list_access_groups(user_api_key_dict=_admin())

    by_name = {group.access_group: group for group in listing.access_groups}
    assert [group.access_group for group in listing.access_groups] == ["free-models", "prod-models"]
    assert by_name["prod-models"].spend == 9.5
    assert by_name["prod-models"].budget is not None
    assert by_name["prod-models"].budget.max_budget == 100.0
    assert by_name["prod-models"].budget.budget_duration == "30d"
    assert journal.count("access_group_budget.find_many") == 1


@contextmanager
def _proxy_with_config_membership():
    prisma = _FakePrismaClient([], deployments=[_deployment("db-id", "db-model", ("mixed", "mixed"))])
    router = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "openai/test"},
                "model_info": {"id": deployment_id, "access_groups": groups},
            }
            for deployment_id, name, groups in (
                ("db-id", "old-name", ["stale"]),
                ("config-id", "config-model", ["mixed", "config-only", "mixed"]),
            )
        ]
    )
    with _proxy(prisma, router):
        yield


def _membership(groups):
    return [(group.access_group, group.model_names, group.deployment_count, group.budget_writable) for group in groups]


@pytest.mark.asyncio
@pytest.mark.parametrize("user_role", ["proxy_admin", "proxy_admin_viewer"])
async def test_expanded_scope_shows_admin_roles_config_membership_in_the_list_and_the_lookup(user_role):
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        get_access_group_info,
        list_access_groups,
    )

    caller = UserAPIKeyAuth(user_role=LitellmUserRoles(user_role))
    with _proxy_with_config_membership():
        listing = await list_access_groups(user_api_key_dict=caller, scope="expand")
        lookups = [
            await get_access_group_info(access_group=name, user_api_key_dict=caller, scope="expand")
            for name in ("config-only", "mixed")
        ]

    assert _membership(listing.access_groups) == [
        ("config-only", ["config-model"], 1, False),
        ("mixed", ["config-model", "db-model"], 2, True),
    ]
    assert lookups == listing.access_groups


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_role", "scope"),
    [("proxy_admin", None), ("proxy_admin_viewer", None), ("org_admin", "expand"), ("internal_user", "expand")],
)
async def test_config_membership_stays_out_without_both_expanded_scope_and_an_admin_role(user_role, scope):
    from fastapi import HTTPException

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        get_access_group_info,
        list_access_groups,
    )

    caller = UserAPIKeyAuth(user_role=LitellmUserRoles(user_role))
    with _proxy_with_config_membership():
        listing = await list_access_groups(user_api_key_dict=caller, scope=scope)
        mixed = await get_access_group_info(access_group="mixed", user_api_key_dict=caller, scope=scope)
        with pytest.raises(HTTPException) as config_only:
            await get_access_group_info(access_group="config-only", user_api_key_dict=caller, scope=scope)

    assert [(group.access_group, group.model_names) for group in listing.access_groups] == [("mixed", ["db-model"])]
    assert mixed == listing.access_groups[0]
    assert mixed.budget_writable is True
    assert mixed.deployment_count == 2
    assert config_only.value.status_code == 404


@pytest.mark.asyncio
async def test_expanded_scope_shows_every_group_of_config_deployments_that_differ_only_in_their_groups():
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        get_access_group_info,
        list_access_groups,
    )

    router = Router(
        model_list=[
            {
                "model_name": "twin",
                "litellm_params": {"model": "openai/test"},
                "model_info": {"access_groups": [group]},
            }
            for group in ("twin-a", "twin-b")
        ]
    )
    with _proxy(_FakePrismaClient([], deployments=[]), router):
        listing = await list_access_groups(user_api_key_dict=_admin(), scope="expand")
        lookups = [
            await get_access_group_info(access_group=name, user_api_key_dict=_admin(), scope="expand")
            for name in ("twin-a", "twin-b")
        ]

    assert _membership(listing.access_groups) == [("twin-a", ["twin"], 1, False), ("twin-b", ["twin"], 1, False)]
    assert lookups == listing.access_groups


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_info",
    [{"id": "other-id"}, {"id": "other-id", "access_groups": [2024]}],
    ids=["no-access-groups", "label-is-not-text"],
)
async def test_expanded_list_shows_the_text_groups_next_to_a_config_model_without_one(model_info):
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import list_access_groups

    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/test"}, "model_info": info}
            for name, info in (
                ("other-model", model_info),
                ("grouped-model", {"id": "grouped-id", "access_groups": ["text-group"]}),
            )
        ]
    )
    with _proxy(_FakePrismaClient([], deployments=[]), router):
        listing: Final = await list_access_groups(user_api_key_dict=_admin(), scope="expand")

    assert _membership(listing.access_groups) == [("text-group", ["grouped-model"], 1, False)]


@pytest.mark.asyncio
async def test_a_caller_without_an_admin_role_also_gets_a_400_for_an_unknown_scope():
    from fastapi import HTTPException

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        get_access_group_info,
        list_access_groups,
    )

    caller: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)
    with _proxy_with_config_membership():
        with pytest.raises(HTTPException) as listed:
            await list_access_groups(user_api_key_dict=caller, scope="all")
        with pytest.raises(HTTPException) as looked_up:
            await get_access_group_info(access_group="mixed", user_api_key_dict=caller, scope="all")

    assert [raised.value.status_code for raised in (listed, looked_up)] == [400, 400]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["all", ""])
async def test_access_group_reads_reject_an_unknown_scope(scope):
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        get_access_group_info,
        list_access_groups,
    )

    with _proxy_with_config_membership():
        with pytest.raises(HTTPException) as listed:
            await list_access_groups(user_api_key_dict=_admin(), scope=scope)
        with pytest.raises(HTTPException) as looked_up:
            await get_access_group_info(access_group="mixed", user_api_key_dict=_admin(), scope=scope)

    assert [raised.value.status_code for raised in (listed, looked_up)] == [400, 400]
    assert "Only 'expand' is currently supported" in listed.value.detail["error"]
    assert looked_up.value.detail == listed.value.detail


@pytest.mark.asyncio
async def test_list_access_groups_reports_a_budgetless_group_as_unbudgeted_rather_than_omitting_it():
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        list_access_groups,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment(access_groups=("free-models",))])

    with _proxy(prisma):
        listing = await list_access_groups(user_api_key_dict=_admin())

    assert len(listing.access_groups) == 1
    assert listing.access_groups[0].access_group == "free-models"
    assert listing.access_groups[0].budget is None
    assert listing.access_groups[0].spend == 0.0


@pytest.mark.asyncio
async def test_put_access_group_budget_evicts_both_auth_cache_keys():
    """Auth reads the per-group row and the registry of budgeted groups cache-first with no
    freshness check, so a PUT that skips either eviction returns 200 and enforces nothing until
    the TTL expires. Both keys, after the write."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        set_access_group_budget,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        AccessGroupBudgetRequest,
    )

    journal: list[str] = []
    prisma = _FakePrismaClient(journal, deployments=[_deployment()])
    cache = _FakeAuthCache(journal)

    with _proxy(prisma):
        await set_access_group_budget(
            access_group="prod-models",
            data=AccessGroupBudgetRequest(max_budget=100.0),
            user_api_key_dict=_admin(),
            auth_cache=cache,
        )

    _assert_evicted_after_write(journal, "prod-models", "access_group_budget.upsert:prod-models")


@pytest.mark.asyncio
async def test_delete_access_group_budget_evicts_both_auth_cache_keys():
    """Clearing a budget has the same window as setting one: until both keys are dropped, auth
    keeps enforcing the budget that is already gone."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        delete_access_group_budget,
    )

    journal: list[str] = []
    prisma = _FakePrismaClient(journal, deployments=[_deployment()])
    _seed_budget(prisma, "prod-models", spend=12.0, max_budget=100.0)
    cache = _FakeAuthCache(journal)

    with _proxy(prisma):
        await delete_access_group_budget(access_group="prod-models", auth_cache=cache)

    _assert_evicted_after_write(journal, "prod-models", "access_group_budget.delete:prod-models")


@pytest.mark.asyncio
async def test_deleting_the_access_group_evicts_both_auth_cache_keys():
    """The group-delete cascade drops the budget row too, so it owes the same two evictions."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        delete_access_group,
    )

    journal: list[str] = []
    prisma = _FakePrismaClient(journal, deployments=[_deployment()])
    _seed_budget(prisma, "prod-models", spend=3.0, max_budget=100.0)
    cache = _FakeAuthCache(journal)

    with _proxy_with_stubbed_reload(prisma):
        await delete_access_group(access_group="prod-models", user_api_key_dict=_admin(), auth_cache=cache)

    _assert_evicted_after_write(journal, "prod-models", "access_group_budget.delete:prod-models")


@pytest.mark.asyncio
async def test_deleting_an_access_group_that_never_had_a_budget_still_evicts():
    """The cascade's delete finds no row and reports nothing dropped, but the group can still be
    sitting in the cached registry of budgeted groups, so both keys have to go regardless."""
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        delete_access_group,
    )

    journal: list[str] = []
    prisma = _FakePrismaClient(journal, deployments=[_deployment()])
    cache = _FakeAuthCache(journal)

    with _proxy_with_stubbed_reload(prisma):
        response = await delete_access_group(access_group="prod-models", user_api_key_dict=_admin(), auth_cache=cache)

    assert response.models_updated == 1
    assert prisma.access_group_budget_table.rows == {}
    _assert_evicted_after_write(journal, "prod-models", "access_group_budget.delete:prod-models")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selection",
    [{"model_ids": ["stays", "joins"]}, {"model_names": ["gpt-stays", "gpt-joins"]}],
)
async def test_updating_an_access_group_writes_only_the_deployments_that_join_or_leave_it(selection):
    import json

    import litellm.proxy.proxy_server as proxy_server

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="leaves", model_name="gpt-leaves"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
        ],
    )

    with _proxy_with_stubbed_reload(prisma):
        _serve_model_groups(proxy_server.llm_router, ["gpt-stays", "gpt-leaves", "gpt-joins"])
        response = await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(**selection),
            user_api_key_dict=_admin(),
        )

    written_access_groups = {
        where["model_id"]: json.loads(data["model_info"])["access_groups"] for where, data in prisma.model_table.updates
    }
    assert written_access_groups == {"joins": ["prod-models"], "leaves": []}
    assert response.models_updated == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selection",
    [{"model_ids": ["stays", "joins"]}, {"model_names": ["gpt-stays", "gpt-joins"]}],
)
async def test_updating_an_access_group_reads_the_primary_not_a_lagging_replica(selection):
    import json

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.db.prisma_client import PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    primary = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="leaves", model_name="gpt-leaves"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
        ],
    )
    replica_before_the_last_edit = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="leaves", model_name="gpt-leaves", access_groups=()),
            _deployment(model_id="joins", model_name="gpt-joins"),
        ],
    )
    primary.db = RoutingPrismaWrapper(
        writer=PrismaWrapper(original_prisma=primary.db, iam_token_db_auth=False),
        reader=PrismaWrapper(original_prisma=replica_before_the_last_edit.db, iam_token_db_auth=False),
    )

    with _proxy_with_stubbed_reload(primary):
        _serve_model_groups(proxy_server.llm_router, ["gpt-stays", "gpt-leaves", "gpt-joins"])
        await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(**selection),
            user_api_key_dict=_admin(),
        )

    written_access_groups = {
        where["model_id"]: json.loads(data["model_info"])["access_groups"]
        for where, data in primary.model_table.updates
    }
    assert written_access_groups == {"joins": ["prod-models"], "leaves": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_model_id", ["leaves", "joins"])
async def test_a_failed_access_group_update_leaves_every_deployment_unchanged(failing_model_id):
    from fastapi import HTTPException

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    deployments = [
        _deployment(model_id="stays", model_name="gpt-stays"),
        _deployment(model_id="leaves", model_name="gpt-leaves"),
        _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
    ]
    prisma = _FakePrismaClient([], deployments=deployments, failing_model_ids=frozenset({failing_model_id}))

    with _proxy_with_stubbed_reload(prisma):
        _serve_model_groups(proxy_server.llm_router, ["gpt-stays", "gpt-leaves", "gpt-joins"])
        with pytest.raises(HTTPException) as raised:
            await update_access_group(
                access_group="prod-models",
                data=UpdateModelGroupRequest(model_ids=["stays", "joins"]),
                user_api_key_dict=_admin(),
            )

    assert raised.value.status_code == 500
    assert prisma.model_table.updates == []


@pytest.mark.asyncio
async def test_an_access_group_update_keeps_a_model_info_field_another_admin_set_while_names_were_validated():
    import json

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
        ],
    )

    def another_admin_edits_joins_while_names_are_checked(model_name=None, *, kind="groups", **_):
        if kind != "groups":
            return []
        prisma.model_table.deployments = [
            deployment
            if deployment.model_id != "joins"
            else _FakeDeployment(
                model_id="joins",
                model_name="gpt-joins",
                model_info={"access_groups": [], "description": "set by another admin"},
            )
            for deployment in prisma.model_table.deployments
        ]
        return ["gpt-stays", "gpt-joins"]

    with _proxy_with_stubbed_reload(prisma):
        proxy_server.llm_router.registry.return_value.names.side_effect = (
            another_admin_edits_joins_while_names_are_checked
        )
        await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_names=["gpt-stays", "gpt-joins"]),
            user_api_key_dict=_admin(),
        )

    written = {where["model_id"]: json.loads(data["model_info"]) for where, data in prisma.model_table.updates}
    assert written["joins"]["description"] == "set by another admin"
    assert written["joins"]["access_groups"] == ["prod-models"]


@pytest.mark.asyncio
async def test_an_access_group_update_locks_the_rows_it_reads_and_tells_other_workers_after_the_commit():
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    journal: list[str] = []
    prisma = _FakePrismaClient(
        journal,
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="leaves", model_name="gpt-leaves"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
        ],
    )

    async def record_publish(model_ids):
        journal.append(f"publish:{','.join(sorted(model_ids))}")

    with (
        _proxy_with_stubbed_reload(prisma),
        patch(  # test-quality-ok: the endpoint publishes through its module-level import; Redis is the real seam
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.publish_model_rows_written",
            new=record_publish,
        ),
    ):
        await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=["stays", "joins"]),
            user_api_key_dict=_admin(),
        )

    assert journal == [
        "access_group.lock:prod-models",
        "model_table.read",
        "model_table.lock:joins,leaves,stays",
        "model_table.read",
        "model_table.update:leaves",
        "model_table.update:joins",
        "publish:joins,leaves",
    ]


@pytest.mark.asyncio
async def test_an_access_group_update_that_changes_no_membership_writes_and_announces_nothing():
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    journal: list[str] = []
    prisma = _FakePrismaClient(
        journal,
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="also-stays", model_name="gpt-also-stays"),
            _deployment(model_id="outside", model_name="gpt-outside", access_groups=()),
        ],
    )

    async def record_publish(model_ids):
        journal.append(f"publish:{','.join(sorted(model_ids))}")

    with (
        _proxy_with_stubbed_reload(prisma),
        patch(  # test-quality-ok: the endpoint publishes through its module-level import; Redis is the real seam
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.publish_model_rows_written",
            new=record_publish,
        ),
    ):
        response = await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=["stays", "also-stays"]),
            user_api_key_dict=_admin(),
        )

    assert response.models_updated == 2
    assert journal == [
        "access_group.lock:prod-models",
        "model_table.read",
        "model_table.lock:also-stays,stays",
        "model_table.read",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("ignored_model_names", [None, ["gpt-unrelated"]])
async def test_an_access_group_update_goes_through_while_another_session_holds_a_model_row_outside_the_group(
    ignored_model_names,
):
    import json

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="leaves", model_name="gpt-leaves"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
            _deployment(model_id="unrelated", model_name="gpt-unrelated", access_groups=("other-group",)),
        ],
    )
    prisma.model_table.rows_locked_by_another_session = frozenset({"unrelated"})

    with _proxy_with_stubbed_reload(prisma):
        response = await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=["stays", "joins"], model_names=ignored_model_names),
            user_api_key_dict=_admin(),
        )

    written_access_groups = {
        where["model_id"]: json.loads(data["model_info"])["access_groups"] for where, data in prisma.model_table.updates
    }
    assert written_access_groups == {"joins": ["prod-models"], "leaves": []}
    assert response.models_updated == 2


@pytest.mark.asyncio
async def test_an_access_group_update_retries_a_locked_row_and_keeps_the_edit_committed_there():
    import json

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
        ],
    )
    prisma.model_table.rows_locked_by_another_session = frozenset({"joins"})
    prisma.model_table.edits_the_other_session_commits = {
        "joins": {"access_groups": [], "description": "saved while the update waited"}
    }
    prisma.model_table.other_session_commits_after_refusals = 1

    with _proxy_with_stubbed_reload(prisma):
        await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=["stays", "joins"]),
            user_api_key_dict=_admin(),
        )

    written = {where["model_id"]: json.loads(data["model_info"]) for where, data in prisma.model_table.updates}
    assert written == {"joins": {"access_groups": ["prod-models"], "description": "saved while the update waited"}}


@pytest.mark.asyncio
async def test_an_access_group_emptied_while_the_update_retried_a_locked_row_answers_404_and_writes_nothing():
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="leaves", model_name="gpt-leaves"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
        ],
    )
    prisma.model_table.rows_locked_by_another_session = frozenset({"leaves"})
    prisma.model_table.edits_the_other_session_commits = {"leaves": {"access_groups": []}}
    prisma.model_table.other_session_commits_after_refusals = 1

    with _proxy_with_stubbed_reload(prisma), pytest.raises(HTTPException) as raised:
        await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=["joins"]),
            user_api_key_dict=_admin(),
        )

    assert raised.value.status_code == 404
    assert prisma.model_table.updates == []


def _another_session_holds_a_member_row(model_table):
    model_table.rows_locked_by_another_session = frozenset({"leaves"})


def _another_edit_holds_the_group(model_table):
    model_table.group_locked_by_another_session = True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hold", [_another_session_holds_a_member_row, _another_edit_holds_the_group], ids=["member_row", "group"]
)
async def test_an_access_group_update_answers_409_and_writes_nothing_while_another_session_keeps_a_lock_it_needs(
    hold,
):
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        _rewrite_membership_once_unlocked,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="leaves", model_name="gpt-leaves"),
        ],
    )
    hold(prisma.model_table)
    clock = _FakeClock()

    with pytest.raises(HTTPException) as raised:
        await _rewrite_membership_once_unlocked(
            prisma_client=prisma,
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=["stays"]),
            retry_budget_seconds=0.5,
            sleep=clock.sleep,
            clock=clock,
        )

    assert raised.value.status_code == 409
    assert 0 < clock.now <= 0.5
    assert prisma.model_table.lock_refusals == len(clock.slept) + 1
    assert prisma.model_table.updates == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hold", [_another_session_holds_a_member_row, _another_edit_holds_the_group], ids=["member_row", "group"]
)
async def test_an_access_group_update_waits_out_a_lock_held_for_over_ten_seconds_and_writes_the_edit(hold):
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        _rewrite_membership_once_unlocked,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="leaves", model_name="gpt-leaves"),
        ],
    )
    hold(prisma.model_table)
    prisma.model_table.other_session_commits_after_refusals = 20
    clock = _FakeClock()

    _, rewrites = await _rewrite_membership_once_unlocked(
        prisma_client=prisma,
        access_group="prod-models",
        data=UpdateModelGroupRequest(model_ids=["stays"]),
        sleep=clock.sleep,
        clock=clock,
    )

    assert clock.now > 10
    assert [model_id for model_id, _ in rewrites] == ["leaves"]
    assert [where["model_id"] for where, _ in prisma.model_table.updates] == ["leaves"]


@pytest.mark.asyncio
async def test_updating_a_missing_access_group_answers_404_before_checking_the_model_names():
    from fastapi import HTTPException

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [], deployments=[_deployment(model_id="other", model_name="gpt-other", access_groups=("other-group",))]
    )

    with _proxy_with_stubbed_reload(prisma):
        _serve_model_groups(proxy_server.llm_router, ["gpt-other"])
        with pytest.raises(HTTPException) as raised:
            await update_access_group(
                access_group="prod-models",
                data=UpdateModelGroupRequest(model_names=["no-such-model"]),
                user_api_key_dict=_admin(),
            )

    assert raised.value.status_code == 404
    assert prisma.model_table.updates == []


@pytest.mark.asyncio
async def test_an_access_group_update_answers_500_when_the_deployments_cannot_be_read():
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment(model_id="stays")])
    prisma.model_table.find_many = AsyncMock(side_effect=RuntimeError("database unreachable"))

    with _proxy_with_stubbed_reload(prisma), pytest.raises(HTTPException) as raised:
        await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=["stays"]),
            user_api_key_dict=_admin(),
        )

    assert raised.value.status_code == 500
    assert prisma.model_table.updates == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model_ids", [["no-such-deployment"], ["joins", "no-such-deployment"]])
async def test_updating_an_access_group_with_an_unknown_model_id_writes_no_deployment(model_ids):
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [],
        deployments=[_deployment(model_id="stays"), _deployment(model_id="joins", access_groups=())],
    )

    with _proxy_with_stubbed_reload(prisma), pytest.raises(HTTPException) as raised:
        await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=model_ids),
            user_api_key_dict=_admin(),
        )

    assert raised.value.status_code == 400
    assert prisma.model_table.updates == []


@pytest.mark.asyncio
async def test_updating_an_access_group_no_deployment_carries_answers_404_and_writes_nothing():
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment(model_id="other", access_groups=("other-group",))])

    with _proxy_with_stubbed_reload(prisma), pytest.raises(HTTPException) as raised:
        await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=["other"]),
            user_api_key_dict=_admin(),
        )

    assert raised.value.status_code == 404
    assert prisma.model_table.updates == []


@pytest.mark.asyncio
async def test_updating_an_access_group_with_a_model_name_only_the_config_serves_writes_no_deployment():
    from fastapi import HTTPException

    import litellm.proxy.proxy_server as proxy_server
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        update_access_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        UpdateModelGroupRequest,
    )

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
        ],
    )

    with _proxy_with_stubbed_reload(prisma):
        _serve_model_groups(proxy_server.llm_router, ["gpt-stays", "gpt-joins", "config-only-model"])
        with pytest.raises(HTTPException) as raised:
            await update_access_group(
                access_group="prod-models",
                data=UpdateModelGroupRequest(model_names=["gpt-joins", "config-only-model"]),
                user_api_key_dict=_admin(),
            )

    assert raised.value.status_code == 400
    assert prisma.model_table.updates == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unsafe_name",
    [
        "/",
        "/team/prod",
        "team/prod/",
        "team//prod",
        ".",
        "..",
        "team/./prod",
        "team/../prod",
    ],
)
async def test_create_access_group_rejects_unsafe_path_segments(unsafe_name: str):
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        create_model_group,
    )
    from litellm.types.proxy.management_endpoints.model_management_endpoints import (
        NewModelGroupRequest,
    )

    prisma = _FakePrismaClient([], deployments=[_deployment(model_id="m1", model_name="gpt-4", access_groups=())])

    with _proxy_with_stubbed_reload(prisma), pytest.raises(HTTPException) as raised:
        await create_model_group(
            data=NewModelGroupRequest(access_group=unsafe_name, model_ids=["m1"]),
            user_api_key_dict=_admin(),
        )

    assert raised.value.status_code == 400
    assert prisma.model_table.updates == []


def test_slash_access_group_routes_dispatch_raw_and_percent_encoded_names():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import (
        _auth_cache,
        router,
    )

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = _admin
    app.dependency_overrides[_auth_cache] = lambda: MagicMock()

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="m1", model_name="gpt-4", access_groups=("team/prod",)),
            _deployment(model_id="m2", model_name="gpt-4o", access_groups=()),
        ],
    )

    with (
        _proxy_with_stubbed_reload(prisma),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints._evict_model_access_group_cache_keys",
            new=AsyncMock(),
        ),
        patch(
            "litellm.proxy.management_endpoints.model_access_group_management_endpoints.publish_model_rows_written",
            new=AsyncMock(),
        ),
    ):
        client = TestClient(app)

        listed = client.get("/access_group/list")
        assert listed.status_code == 200, listed.text
        assert [g["access_group"] for g in listed.json()["access_groups"]] == ["team/prod"]

        for path in (
            "/access_group/team/prod/info",
            "/access_group/team%2Fprod/info",
        ):
            info = client.get(path)
            assert info.status_code == 200, f"{path}: {info.text}"
            assert info.json()["access_group"] == "team/prod"

        for path in (
            "/access_group/team/prod/budget",
            "/access_group/team%2Fprod/budget",
        ):
            budget = client.get(path)
            assert budget.status_code == 200, f"{path}: {budget.text}"
            assert budget.json()["access_group"] == "team/prod"

        updated = client.put("/access_group/team/prod/update", json={"model_ids": ["m2"]})
        assert updated.status_code == 200, updated.text
        assert updated.json()["access_group"] == "team/prod"

        deleted = client.delete("/access_group/team%2Fprod/delete")
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["access_group"] == "team/prod"


@pytest.mark.asyncio
@pytest.mark.parametrize("sent_model_names", [None, ["gpt-b", "gpt-skipped"], ["does-not-exist"]])
async def test_creating_an_access_group_by_model_ids_reports_the_model_names_it_tagged(sent_model_names):
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import create_model_group
    from litellm.types.proxy.management_endpoints.model_management_endpoints import NewModelGroupRequest

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="b-1", model_name="gpt-b", access_groups=()),
            _deployment(model_id="a-1", model_name="gpt-a", access_groups=()),
            _deployment(model_id="a-2", model_name="gpt-a", access_groups=()),
            _deployment(model_id="skipped", model_name="gpt-skipped", access_groups=()),
        ],
    )

    with _proxy_with_stubbed_reload(prisma):
        response = await create_model_group(
            data=NewModelGroupRequest(
                access_group="prod-models", model_ids=["b-1", "a-1", "a-2"], model_names=sent_model_names
            ),
            user_api_key_dict=_admin(),
        )

    assert sorted(where["model_id"] for where, _ in prisma.model_table.updates) == ["a-1", "a-2", "b-1"]
    assert response.model_names == ["gpt-a", "gpt-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("sent_model_names", [None, ["gpt-stays", "gpt-skipped"], ["does-not-exist"]])
async def test_updating_an_access_group_by_model_ids_reports_the_model_names_it_holds(sent_model_names):
    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import update_access_group
    from litellm.types.proxy.management_endpoints.model_management_endpoints import UpdateModelGroupRequest

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="leaves", model_name="gpt-leaves"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
            _deployment(model_id="skipped", model_name="gpt-skipped", access_groups=()),
        ],
    )

    with _proxy_with_stubbed_reload(prisma):
        response = await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_ids=["stays", "joins"], model_names=sent_model_names),
            user_api_key_dict=_admin(),
        )

    assert response.model_names == ["gpt-joins", "gpt-stays"]


@pytest.mark.asyncio
async def test_an_access_group_set_by_model_names_alone_reports_those_names_in_the_order_sent():
    import litellm.proxy.proxy_server as proxy_server

    from litellm.proxy.management_endpoints.model_access_group_management_endpoints import update_access_group
    from litellm.types.proxy.management_endpoints.model_management_endpoints import UpdateModelGroupRequest

    prisma = _FakePrismaClient(
        [],
        deployments=[
            _deployment(model_id="stays", model_name="gpt-stays"),
            _deployment(model_id="joins", model_name="gpt-joins", access_groups=()),
        ],
    )

    with _proxy_with_stubbed_reload(prisma):
        _serve_model_groups(proxy_server.llm_router, ["gpt-stays", "gpt-joins"])
        response = await update_access_group(
            access_group="prod-models",
            data=UpdateModelGroupRequest(model_names=["gpt-stays", "gpt-joins"]),
            user_api_key_dict=_admin(),
        )

    assert response.model_names == ["gpt-stays", "gpt-joins"]
