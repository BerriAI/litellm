import asyncio
import inspect
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from types import MappingProxyType, SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from prisma.actions import LiteLLM_VerificationTokenActions

from litellm import constants
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.proxy_server import app
from litellm.proxy.utils import PrismaClient
from litellm.types.tag_management import TagNewRequest
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

client = TestClient(app)


class _BudgetState:
    def __init__(self, values: Mapping[str, object]) -> None:
        self._values: Mapping[str, object] = MappingProxyType(dict(values))

    def store(self, values: Mapping[str, object]) -> None:
        self._values = MappingProxyType({**self._values, **values})

    def get(self, field: str) -> object:
        return self._values[field]

    def row(self) -> SimpleNamespace:
        return SimpleNamespace(**self._values)


def _tx_yielding(db: object):
    @asynccontextmanager
    async def tx(**_: object) -> AsyncIterator[object]:
        yield db

    return tx


class _ModelRows:
    def __init__(
        self, params_by_model_id: Mapping[str, Mapping[str, object]], unwritable: frozenset[str] = frozenset()
    ) -> None:
        self.params_by_model_id = dict(params_by_model_id)
        self.unwritable = unwritable

    def _row(self, model_id: str) -> SimpleNamespace:
        return SimpleNamespace(model_id=model_id, model_name=model_id, litellm_params=self.params_by_model_id[model_id])

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        return self._row(where["model_id"]) if where["model_id"] in self.params_by_model_id else None

    async def find_many(self, where: Mapping[str, Mapping[str, Sequence[str]]]) -> list[SimpleNamespace]:
        return [self._row(model_id) for model_id in where["model_id"]["in"] if model_id in self.params_by_model_id]

    async def update(self, where: Mapping[str, str], data: Mapping[str, str]) -> SimpleNamespace:
        if where["model_id"] in self.unwritable:
            raise ConnectionError("database connection lost")
        self.params_by_model_id[where["model_id"]] = json.loads(data["litellm_params"])
        return self._row(where["model_id"])


class _TagRows:
    def __init__(self, rows_by_name: Mapping[str, SimpleNamespace]) -> None:
        self.rows_by_name = dict(rows_by_name)

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        return self.rows_by_name.get(where["tag_name"])

    async def create(self, data: Mapping[str, object]) -> SimpleNamespace:
        row: Final = SimpleNamespace(**data, created_at=datetime(2024, 1, 1), updated_at=datetime(2024, 1, 1))
        self.rows_by_name[row.tag_name] = row
        return row


class _BudgetRows:
    def __init__(self) -> None:
        self.rows: list[Mapping[str, object]] = []

    async def create(self, data: Mapping[str, object]) -> SimpleNamespace:
        self.rows.append(data)
        return SimpleNamespace(budget_id=f"budget-{len(self.rows)}")


class _TxModelRows(_ModelRows):
    """Reads see what other transactions committed, as Postgres READ COMMITTED does. Writes stay local until commit."""

    def __init__(self, committed: _ModelRows) -> None:
        super().__init__({}, committed.unwritable)
        self._committed: Final = committed

    def _row(self, model_id: str) -> SimpleNamespace:
        params: Final = {**self._committed.params_by_model_id, **self.params_by_model_id}[model_id]
        return SimpleNamespace(model_id=model_id, model_name=model_id, litellm_params=params)

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        row: Final = self._row(where["model_id"]) if where["model_id"] in self._committed.params_by_model_id else None
        await asyncio.sleep(0)
        return row


class _RollbackDb:
    """Tag and model tables whose ``tx`` keeps its writes only when the block exits cleanly.

    ``query_raw`` inside a transaction takes the row locks of the model ids it is given and holds them until
    the transaction ends, so a second transaction asking for the same rows waits for the first to finish.
    """

    def __init__(
        self, params_by_model_id: Mapping[str, Mapping[str, object]], unwritable: frozenset[str] = frozenset()
    ) -> None:
        self.litellm_proxymodeltable = _ModelRows(params_by_model_id, unwritable)
        self.litellm_tagtable = _TagRows({})
        self.litellm_budgettable = _BudgetRows()
        self._row_locks: Final = {model_id: asyncio.Lock() for model_id in params_by_model_id}
        self._held_locks: Final[list[asyncio.Lock]] = []

    async def query_raw(self, _query: str, model_ids: Sequence[str]) -> list[SimpleNamespace]:
        for model_id in sorted(model_ids):
            await self._row_locks[model_id].acquire()
            self._held_locks.append(self._row_locks[model_id])
        return []

    @asynccontextmanager
    async def tx(self, **_: object) -> AsyncIterator["_RollbackDb"]:
        transaction: Final = _RollbackDb({})
        transaction.litellm_proxymodeltable = _TxModelRows(self.litellm_proxymodeltable)
        transaction.litellm_tagtable = _TagRows(self.litellm_tagtable.rows_by_name)
        transaction._row_locks.update(self._row_locks)
        try:
            yield transaction
            self.litellm_proxymodeltable.params_by_model_id.update(
                transaction.litellm_proxymodeltable.params_by_model_id
            )
            self.litellm_tagtable.rows_by_name.update(transaction.litellm_tagtable.rows_by_name)
        finally:
            for lock in transaction._held_locks:
                lock.release()


class FakeVerificationTokenTable:
    """Stand-in for ``prisma_client.db.litellm_verificationtoken``.

    ``AsyncMock`` swallows any keyword argument, so a plain mock cannot catch a
    call that the generated prisma client would reject at runtime. This double
    binds every call against the real ``find_many`` signature, so passing an
    unsupported kwarg (e.g. ``select``) raises the same ``TypeError`` the proxy
    surfaces as an HTTP 500.
    """

    def __init__(self, records: Sequence[Mock]):
        self._records = tuple(records)
        self.calls: list[dict[str, object]] = []

    async def find_many(self, **kwargs: object) -> tuple[Mock, ...]:
        inspect.signature(LiteLLM_VerificationTokenActions.find_many).bind(self, **kwargs)
        self.calls.append(kwargs)
        return self._records


@pytest.mark.asyncio
async def test_create_and_get_tag():
    """
    Test creation of a new tag and retrieving its information
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with (
            patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
            patch("litellm.proxy.proxy_server.llm_router"),
            patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "default_user_id"),
            patch(
                "litellm.proxy.management_endpoints.tag_management_endpoints.get_deployments_by_model"
            ) as mock_get_deployments,
        ):
            # Setup prisma mocks
            mock_db = Mock()
            mock_prisma.db = mock_db
            mock_prisma.tx = _tx_yielding(mock_db)

            # Mock find_unique to return None (tag doesn't exist)
            mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=None)

            # Mock find_many for model lookup
            mock_db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])

            # Mock create to return the created tag
            created_tag = Mock()
            created_tag.tag_name = "test-tag"
            created_tag.description = "Test tag for unit testing"
            created_tag.models = ["model-1"]
            created_tag.model_info = {}
            created_tag.spend = 0.0
            created_tag.budget_id = None
            created_tag.created_at = datetime.now()
            created_tag.updated_at = datetime.now()
            created_tag.created_by = "test-user-123"
            mock_db.litellm_tagtable.create = AsyncMock(return_value=created_tag)

            # Mock get_deployments_by_model to return empty list
            mock_get_deployments.return_value = []

            # Create a new tag
            tag_data = {
                "name": "test-tag",
                "description": "Test tag for unit testing",
                "models": ["model-1"],
            }

            headers = {"Authorization": "Bearer sk-9876"}

            # Test tag creation
            response = client.post("/tag/new", json=tag_data, headers=headers)
            assert response.status_code == 200
            result = response.json()
            assert result["message"] == "Tag test-tag created successfully"
            assert result["tag"]["name"] == "test-tag"
            assert result["tag"]["description"] == "Test tag for unit testing"

            # Mock find_many for tag info retrieval
            retrieved_tag = Mock()
            retrieved_tag.tag_name = "test-tag"
            retrieved_tag.description = "Test tag for unit testing"
            retrieved_tag.models = ["model-1"]
            retrieved_tag.model_info = "{}"
            retrieved_tag.spend = 0.0
            retrieved_tag.budget_id = None
            retrieved_tag.created_at = datetime.now()
            retrieved_tag.updated_at = datetime.now()
            retrieved_tag.created_by = "test-user-123"
            retrieved_tag.litellm_budget_table = None
            mock_db.litellm_tagtable.find_many = AsyncMock(return_value=[retrieved_tag])

            # Test retrieving tag info
            info_data = {"names": ["test-tag"]}
            response = client.post("/tag/info", json=info_data, headers=headers)
            assert response.status_code == 200
            result = response.json()
            assert "test-tag" in result
            assert result["test-tag"]["description"] == "Test tag for unit testing"
    finally:
        # Clean up dependency overrides
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_update_tag():
    """
    Test updating an existing tag
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with (
            patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
            patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "default_user_id"),
        ):
            # Setup prisma mocks
            mock_db = Mock()
            mock_prisma.db = mock_db

            # Mock existing tag
            existing_tag = Mock()
            existing_tag.tag_name = "test-tag"
            existing_tag.description = "Original description"
            existing_tag.models = ["model-1"]
            existing_tag.budget_id = None
            existing_tag.created_at = datetime.now()
            existing_tag.updated_at = datetime.now()
            existing_tag.created_by = "user-123"

            # Mock find_unique to return existing tag
            mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=existing_tag)

            # Mock find_many for model lookup
            mock_db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])

            # Mock update to return updated tag
            updated_tag = Mock()
            updated_tag.tag_name = "test-tag"
            updated_tag.description = "Updated description"
            updated_tag.models = ["model-1", "model-2"]
            updated_tag.model_info = {}
            updated_tag.spend = 0.0
            updated_tag.budget_id = None
            updated_tag.created_at = datetime.now()
            updated_tag.updated_at = datetime.now()
            updated_tag.created_by = "user-123"
            mock_db.litellm_tagtable.update = AsyncMock(return_value=updated_tag)

            # Update tag data
            update_data = {
                "name": "test-tag",
                "description": "Updated description",
                "models": ["model-1", "model-2"],
            }

            headers = {"Authorization": "Bearer sk-9876"}

            # Test tag update
            response = client.post("/tag/update", json=update_data, headers=headers)
            assert response.status_code == 200
            result = response.json()
            assert result["message"] == "Tag test-tag updated successfully"
            assert result["tag"]["description"] == "Updated description"
            assert len(result["tag"]["models"]) == 2
            assert "model-2" in result["tag"]["models"]
    finally:
        # Clean up dependency overrides
        app.dependency_overrides.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent_fields", "description", "models"),
    [
        ({}, "keep me", ["m-1"]),
        ({"description": "new"}, "new", ["m-1"]),
        ({"models": ["m-2"]}, "keep me", ["m-2"]),
        ({"description": None, "models": []}, None, []),
    ],
)
async def test_update_tag_keeps_description_and_models_the_request_leaves_out(
    sent_fields: Mapping[str, object], description: str | None, models: list[str]
) -> None:
    from litellm.proxy.management_endpoints.tag_management_endpoints import update_tag
    from litellm.types.tag_management import TagUpdateRequest

    stored_tag: Final = {
        "tag_name": "kept-tag",
        "description": "keep me",
        "models": ["m-1"],
        "budget_id": None,
        "created_at": datetime(2024, 1, 1),
        "updated_at": datetime(2024, 1, 1),
        "created_by": "admin",
    }

    async def update_stored_tag(where: Mapping[str, str], data: Mapping[str, object]) -> SimpleNamespace:
        return SimpleNamespace(**{**stored_tag, **data})

    mock_prisma: Final = SimpleNamespace(
        db=SimpleNamespace(
            litellm_tagtable=SimpleNamespace(
                find_unique=AsyncMock(return_value=SimpleNamespace(**stored_tag)), update=update_stored_tag
            ),
            litellm_proxymodeltable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
        )
    )
    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma), _tag_cache_doubles():
        response: Final = await update_tag(
            tag=TagUpdateRequest.model_validate({"name": "kept-tag", **sent_fields}),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert (response["tag"].description, response["tag"].models) == (description, models)


@pytest.mark.asyncio
@pytest.mark.parametrize("spend_fields", [{"spend": 0}, {}, {"spend": None}])
async def test_update_tag_changes_spend_and_counter_only_when_provided(
    spend_fields: Mapping[str, float | None],
) -> None:
    from litellm.proxy.management_endpoints.tag_management_endpoints import update_tag
    from litellm.types.tag_management import TagUpdateRequest

    updated_tag: Final = SimpleNamespace(
        tag_name="reset-tag",
        description=None,
        models=[],
        budget_id=None,
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
        created_by="admin",
    )
    update_row: Final = AsyncMock(return_value=updated_tag)
    spend: Final = FakeSpendCounters(redis=None)
    mock_prisma: Final = SimpleNamespace(
        db=SimpleNamespace(
            litellm_tagtable=SimpleNamespace(find_unique=AsyncMock(return_value=updated_tag), update=update_row),
            litellm_proxymodeltable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
        )
    )
    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        _tag_cache_doubles(),
        patch("litellm.proxy.proxy_server.invalidate_spend_counter", new_callable=AsyncMock) as invalidate,
        patch("litellm.proxy.proxy_server.spend_counter_cache") as counter_cache,
        patch("litellm.proxy.proxy_server.spend_counter_store", spend.store()),
    ):
        counter_cache.redis_cache = None
        response: Final = await update_tag(
            tag=TagUpdateRequest.model_validate({"name": "reset-tag", **spend_fields}),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert response["message"] == "Tag reset-tag updated successfully"
    update_row.assert_awaited_once_with(
        where={"tag_name": "reset-tag"},
        data={"spend": spend_fields["spend"]} if spend_fields.get("spend") is not None else {},
    )
    if spend_fields.get("spend") is not None:
        assert spend.memory["spend:tag:reset-tag"] == 0
    else:
        assert "spend:tag:reset-tag" not in spend.memory
        counter_cache.in_memory_cache.set_cache.assert_not_called()
    invalidate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("spend", [float("nan"), float("inf"), float("-inf")])
async def test_update_tag_rejects_non_finite_spend_before_writing(spend: float) -> None:
    from litellm.proxy.management_endpoints.tag_management_endpoints import update_tag
    from litellm.types.tag_management import TagUpdateRequest

    update_row: Final = AsyncMock()
    mock_prisma: Final = SimpleNamespace(db=SimpleNamespace(litellm_tagtable=SimpleNamespace(update=update_row)))
    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch("litellm.proxy.proxy_server.invalidate_spend_counter", new_callable=AsyncMock) as invalidate,
        pytest.raises(HTTPException) as error,
    ):
        await update_tag(
            tag=TagUpdateRequest(name="reset-tag", spend=spend),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    assert error.value.status_code == 400
    assert "spend must be a finite number" in str(error.value.detail)
    update_row.assert_not_awaited()
    invalidate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("redis_state", ["available", "absent", "error"])
async def test_update_tag_overwrites_stale_counter_repopulated_during_tag_cache_eviction(redis_state: str) -> None:
    from litellm.proxy.management_endpoints.tag_management_endpoints import update_tag
    from litellm.types.tag_management import TagUpdateRequest

    counter_key: Final = "spend:tag:overlap-reset-tag"
    spend: Final = FakeSpendCounters(redis=None if redis_state == "absent" else {}, fail=redis_state == "error")
    updated_tag: Final = SimpleNamespace(
        tag_name="overlap-reset-tag",
        description=None,
        models=[],
        budget_id=None,
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
        created_by="admin",
    )
    mock_prisma: Final = SimpleNamespace(
        db=SimpleNamespace(
            litellm_tagtable=SimpleNamespace(
                find_unique=AsyncMock(return_value=updated_tag), update=AsyncMock(return_value=updated_tag)
            ),
            litellm_proxymodeltable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
        )
    )

    async def overlapping_completion(cache_keys: Sequence[str]) -> None:
        spend.set_local(counter_key, 1.5, ttl_seconds=60)

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch(
            "litellm.proxy.proxy_server.spend_counter_store",
            spend.store(),
        ),
        patch(
            "litellm.proxy.management_endpoints.tag_management_endpoints._evict_tag_cache_keys",
            overlapping_completion,
        ),
    ):
        await update_tag(
            tag=TagUpdateRequest(name="overlap-reset-tag", spend=0),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    assert spend.memory[counter_key] == 0
    if redis_state == "available":
        assert spend.redis is not None
        assert spend.redis[counter_key] == 0


_UNUSABLE_BUDGET_DURATIONS: Final = ("2mo", "1y", "abc", "0d", "9999999d")


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_duration", _UNUSABLE_BUDGET_DURATIONS)
@pytest.mark.parametrize("endpoint_name", ["new_tag", "update_tag"])
async def test_tag_endpoints_reject_an_unusable_budget_duration_before_writing(
    endpoint_name: str, budget_duration: str
) -> None:
    from litellm.proxy.management_endpoints import tag_management_endpoints
    from litellm.types.tag_management import TagUpdateRequest

    mock_db: Final = Mock()
    mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=SimpleNamespace(tag_name="t", budget_id=None))
    request: Final = (
        TagNewRequest(name="t", max_budget=5.0, budget_duration=budget_duration)
        if endpoint_name == "new_tag"
        else TagUpdateRequest(name="t", max_budget=5.0, budget_duration=budget_duration)
    )
    with (
        patch(  # test-quality-ok: endpoint resolves the fake database through proxy_server
            "litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=mock_db)
        ),
        patch(  # test-quality-ok: endpoint requires a router before the budget write
            "litellm.proxy.proxy_server.llm_router", object()
        ),
        pytest.raises(HTTPException) as error,
    ):
        await getattr(tag_management_endpoints, endpoint_name)(
            tag=request,
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert error.value.status_code == 400
    assert budget_duration in str(error.value.detail)
    assert mock_db.litellm_budgettable.mock_calls == []
    assert mock_db.litellm_tagtable.create.mock_calls == []
    assert mock_db.litellm_tagtable.update.mock_calls == []


@pytest.mark.asyncio
async def test_new_tag_persists_a_budget():
    from datetime import datetime

    from litellm.proxy.management_endpoints.tag_management_endpoints import new_tag

    budget_state = _BudgetState({"budget_id": "budget-1", "max_budget": None})
    created_tag = SimpleNamespace(
        tag_name="budget-tag",
        description=None,
        models=[],
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
        created_by="admin",
    )
    mock_db = Mock()
    mock_prisma = SimpleNamespace(db=mock_db, tx=_tx_yielding(mock_db), jsonify_object=lambda data: dict(data))
    mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=None)
    mock_db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])

    async def create_budget(data, **_):
        budget_state.store(data)
        return budget_state.row()

    async def create_tag(data, **_):
        created_tag.budget_id = data["budget_id"]
        return created_tag

    mock_db.litellm_budgettable.create = create_budget
    mock_db.litellm_tagtable.create = create_tag
    with (
        patch(  # test-quality-ok: endpoint resolves the fake database through proxy_server
            "litellm.proxy.proxy_server.prisma_client", mock_prisma
        ),
        patch(  # test-quality-ok: endpoint reads the audit actor from proxy_server
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
        patch(  # test-quality-ok: endpoint requires a router before the budget write
            "litellm.proxy.proxy_server.llm_router", object()
        ),
        patch(  # test-quality-ok: cache invalidation is outside this budget contract
            "litellm.proxy.management_endpoints.tag_management_endpoints._evict_tag_cache_keys", new=AsyncMock()
        ),
    ):
        await new_tag(
            tag=TagNewRequest(name="budget-tag", max_budget=25.0),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert budget_state.get("max_budget") == 25.0
    assert created_tag.budget_id == "budget-1"


@pytest.mark.asyncio
async def test_new_tag_budget_reads_the_row_spend_not_spend_from_before_the_tag_existed():
    """Spend on an unbudgeted request tag must not count against a budget created later.

    The new row starts at the spend it persists, and a restart reloads only that row, so the
    counter the budget check reads has to agree with it from the moment the tag is created.
    """
    from litellm.proxy.management_endpoints.tag_management_endpoints import new_tag
    from litellm.proxy.proxy_server import get_current_spend, increment_spend_counter_cache

    counter_key: Final = "spend:tag:spent-before-budget-tag"
    await increment_spend_counter_cache(counter_key=counter_key, increment=5.0)

    created_tag: Final = SimpleNamespace(
        tag_name="spent-before-budget-tag",
        description=None,
        models=[],
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
        created_by="admin",
    )

    async def create_tag(data, **_):
        created_tag.spend = data["spend"]
        return created_tag

    mock_db: Final = Mock()
    mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=None)
    mock_db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_db.litellm_budgettable.create = AsyncMock(return_value=SimpleNamespace(budget_id="budget-1"))
    mock_db.litellm_tagtable.create = create_tag
    with (
        patch(  # test-quality-ok: endpoint resolves the fake database through proxy_server
            "litellm.proxy.proxy_server.prisma_client",
            SimpleNamespace(db=mock_db, tx=_tx_yielding(mock_db), jsonify_object=lambda data: dict(data)),
        ),
        patch(  # test-quality-ok: endpoint reads the audit actor from proxy_server
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
        patch(  # test-quality-ok: endpoint requires a router before the budget write
            "litellm.proxy.proxy_server.llm_router", object()
        ),
        patch(  # test-quality-ok: auth object cache invalidation is outside this counter contract
            "litellm.proxy.management_endpoints.tag_management_endpoints._evict_tag_cache_keys", new=AsyncMock()
        ),
    ):
        await new_tag(
            tag=TagNewRequest(name="spent-before-budget-tag", max_budget=25.0),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    budget_check_spend: Final = await get_current_spend(
        counter_key=counter_key,
        fallback_spend=created_tag.spend,
        max_budget=25.0,
        fallback_authoritative=True,
    )
    assert budget_check_spend == created_tag.spend


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget_fields", "should_update", "expected_max_budget"),
    [
        ({"max_budget": None}, True, None),
        ({}, False, None),
        ({"max_budget": 0}, True, 0.0),
    ],
)
async def test_update_tag_clears_or_sets_only_provided_budget_fields(
    budget_fields: Mapping[str, object],
    should_update: bool,
    expected_max_budget: float | None,
) -> None:
    from datetime import datetime

    from litellm.proxy.management_endpoints.tag_management_endpoints import update_tag
    from litellm.types.tag_management import TagUpdateRequest

    existing_tag: Final = SimpleNamespace(budget_id="budget-1", models=[])
    updated_tag: Final = SimpleNamespace(
        tag_name="budget-tag",
        description=None,
        models=[],
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
        created_by="admin",
    )
    find_tag: Final = AsyncMock(return_value=existing_tag)
    find_models: Final = AsyncMock(return_value=[])
    update_tag_row: Final = AsyncMock(return_value=updated_tag)
    update_budget: Final = AsyncMock()
    mock_prisma: Final = cast(
        PrismaClient,
        SimpleNamespace(
            db=SimpleNamespace(
                litellm_tagtable=SimpleNamespace(find_unique=find_tag, update=update_tag_row),
                litellm_proxymodeltable=SimpleNamespace(find_many=find_models),
                litellm_budgettable=SimpleNamespace(update=update_budget),
                litellm_customermembertable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
                litellm_customerteamtable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
                litellm_customerorganizationtable=SimpleNamespace(find_many=AsyncMock(return_value=[])),
            )
        ),
    )

    with (
        patch(  # test-quality-ok: endpoint resolves the fake database through proxy_server
            "litellm.proxy.proxy_server.prisma_client", mock_prisma
        ),
        patch(  # test-quality-ok: endpoint reads the audit actor from proxy_server
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
        patch(  # test-quality-ok: cache invalidation is outside this budget contract
            "litellm.proxy.management_endpoints.tag_management_endpoints._evict_tag_cache_keys", new=AsyncMock()
        ),
    ):
        await update_tag(
            tag=TagUpdateRequest.model_validate({"name": "budget-tag", **budget_fields}),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    if not should_update:
        update_budget.assert_not_awaited()
        return

    update_args: Final = update_budget.await_args
    assert update_args is not None
    budget_data: Final = cast(Mapping[str, object], update_args.kwargs["data"])
    assert "max_budget" in budget_data
    assert budget_data["max_budget"] == expected_max_budget
    assert not budget_data.keys() & {
        "soft_budget",
        "max_parallel_requests",
        "tpm_limit",
        "rpm_limit",
        "model_max_budget",
        "budget_duration",
    }


@pytest.mark.asyncio
async def test_update_tag_explicit_null_clears_budget_duration():
    from datetime import datetime

    from prisma.models import LiteLLM_BudgetTable

    from litellm.proxy.management_endpoints.tag_management_endpoints import update_tag
    from litellm.types.tag_management import TagUpdateRequest

    budget_state = _BudgetState({"budget_id": "budget-1", "budget_duration": "30d"})
    existing_tag = SimpleNamespace(budget_id="budget-1", models=[])
    updated_tag = SimpleNamespace(
        tag_name="budget-tag",
        description=None,
        models=[],
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
        created_by="admin",
    )
    mock_db = Mock()
    mock_db.litellm_customermembertable.find_many = AsyncMock(return_value=[])
    mock_db.litellm_customerteamtable.find_many = AsyncMock(return_value=[])
    mock_db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])
    mock_db.query_raw = AsyncMock(return_value=[{"budget_limits": None}])

    @asynccontextmanager
    async def transaction() -> AsyncIterator[Mock]:
        yield mock_db

    mock_prisma = SimpleNamespace(db=mock_db, tx=transaction)
    mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=existing_tag)
    mock_db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_db.litellm_tagtable.update = AsyncMock(return_value=updated_tag)
    mock_db.litellm_budgettable.find_unique = AsyncMock(
        return_value=LiteLLM_BudgetTable.model_construct(budget_id="budget-1", budget_duration="30d")
    )

    async def update_budget(where, data, **_):
        budget_state.store(data)
        return LiteLLM_BudgetTable.model_construct(**vars(budget_state.row()))

    mock_db.litellm_budgettable.update = update_budget
    with (
        patch(  # test-quality-ok: endpoint resolves the fake database through proxy_server
            "litellm.proxy.proxy_server.prisma_client", mock_prisma
        ),
        patch(  # test-quality-ok: endpoint reads the audit actor from proxy_server
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
        patch(  # test-quality-ok: cache invalidation is outside this budget contract
            "litellm.proxy.management_endpoints.tag_management_endpoints._evict_tag_cache_keys", new=AsyncMock()
        ),
    ):
        await update_tag(
            tag=TagUpdateRequest(name="budget-tag", budget_duration=None),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert budget_state.get("budget_duration") is None


@pytest.mark.asyncio
async def test_delete_tag():
    """
    Test deleting a tag
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
            # Setup prisma mocks
            mock_db = Mock()
            mock_prisma.db = mock_db

            # Mock existing tag
            existing_tag = Mock()
            existing_tag.tag_name = "test-tag"
            existing_tag.description = "Test tag for deletion"
            existing_tag.models = ["model-1"]
            existing_tag.created_at = datetime.now()
            existing_tag.updated_at = datetime.now()
            existing_tag.created_by = "user-123"

            # Mock find_unique to return existing tag
            mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=existing_tag)

            # Mock delete
            mock_db.litellm_tagtable.delete = AsyncMock(return_value=existing_tag)

            # Delete tag data
            delete_data = {"name": "test-tag"}

            headers = {"Authorization": "Bearer sk-9876"}

            # Test tag deletion
            response = client.post("/tag/delete", json=delete_data, headers=headers)
            assert response.status_code == 200
            result = response.json()
            assert result["message"] == "Tag test-tag deleted successfully"

            # Verify delete was called
            mock_db.litellm_tagtable.delete.assert_called_once()
    finally:
        # Clean up dependency overrides
        app.dependency_overrides.clear()


class _RecordingAuthCache:
    """Captures the keys an endpoint evicts, so tests assert on cache keys not mock plumbing."""

    def __init__(self):
        self.deleted: list[str] = []

    async def async_delete_cache(self, key: str) -> None:
        self.deleted.append(key)


@contextmanager
def _tag_cache_doubles():
    """Swaps in the auth cache and the cross-worker publisher a tag mutation is expected to hit."""
    recording_cache = _RecordingAuthCache()
    mock_publish = AsyncMock()
    with (
        patch("litellm.proxy.proxy_server.user_api_key_cache", recording_cache),
        patch(
            "litellm.proxy.common_utils.cache_invalidation_pubsub.publish_cache_invalidation",
            mock_publish,
        ),
    ):
        yield recording_cache, mock_publish


def _published_keys(mock_publish) -> list[str]:
    return [call.kwargs["cache_key"] for call in mock_publish.call_args_list]


@pytest.mark.asyncio
async def test_new_tag_invalidates_tag_and_registry_caches():
    """
    A tag created on one worker must be visible to every worker's auth path immediately.

    Auth serves tags cache-first, and the cached tag-name registry is what decides whether a
    request tag is looked up at all, so a create that leaves both entries stale means the new
    tag's budget goes unenforced until the TTL expires.
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    try:
        with (
            _tag_cache_doubles() as (recording_cache, mock_publish),
            patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
            patch("litellm.proxy.proxy_server.llm_router"),
            patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "default_user_id"),
            patch(
                "litellm.proxy.management_endpoints.tag_management_endpoints.get_deployments_by_model"
            ) as mock_get_deployments,
        ):
            mock_db = Mock()
            mock_prisma.db = mock_db
            mock_prisma.tx = _tx_yielding(mock_db)
            mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=None)
            mock_db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
            mock_get_deployments.return_value = []

            created_tag = Mock()
            created_tag.tag_name = "cache-tag"
            created_tag.description = None
            created_tag.models = []
            created_tag.model_info = {}
            created_tag.spend = 0.0
            created_tag.budget_id = None
            created_tag.created_at = datetime.now()
            created_tag.updated_at = datetime.now()
            created_tag.created_by = "test-user-123"
            mock_db.litellm_tagtable.create = AsyncMock(return_value=created_tag)

            response = client.post(
                "/tag/new",
                json={"name": "cache-tag"},
                headers={"Authorization": "Bearer sk-9876"},
            )
            assert response.status_code == 200

            assert recording_cache.deleted == ["tag:cache-tag", "tag_registry"]
            assert _published_keys(mock_publish) == ["tag:cache-tag", "tag_registry"]
    finally:
        app.dependency_overrides.clear()


@contextmanager
def _new_tag_doubles(db: _RollbackDb):
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    async def deployments_of(model: str, _router: object) -> list[Deployment]:
        return [
            Deployment(model_name=model, litellm_params=LiteLLM_Params(model="gpt-4"), model_info=ModelInfo(id=model))
        ]

    lagging_replica: Final = _RollbackDb({})
    lagging_replica.litellm_budgettable = db.litellm_budgettable
    with (
        patch(  # test-quality-ok: endpoint resolves the fake database through proxy_server
            "litellm.proxy.proxy_server.prisma_client",
            SimpleNamespace(db=lagging_replica, writer_db=db, tx=db.tx, jsonify_object=lambda data: dict(data)),
        ),
        patch(  # test-quality-ok: endpoint reads the audit actor from proxy_server
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
        patch(  # test-quality-ok: endpoint requires a router before any write
            "litellm.proxy.proxy_server.llm_router", object()
        ),
        patch(  # test-quality-ok: the router's deployment lookup is outside this write contract
            "litellm.proxy.management_endpoints.tag_management_endpoints.get_deployments_by_model", deployments_of
        ),
        _tag_cache_doubles(),
    ):
        yield


@pytest.mark.asyncio
async def test_new_tag_naming_a_model_without_a_database_row_leaves_nothing_behind_so_the_retry_succeeds():
    from litellm.proxy.management_endpoints.tag_management_endpoints import new_tag

    db: Final = _RollbackDb({"db-model": {"model": "gpt-4"}})
    admin: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)

    with _new_tag_doubles(db):
        with pytest.raises(HTTPException, match="config-only-model not found in database"):
            await new_tag(
                tag=TagNewRequest(name="retry-tag", models=["db-model", "config-only-model"], max_budget=10.0),
                user_api_key_dict=admin,
            )
        after_failed_create: Final = (
            dict(db.litellm_tagtable.rows_by_name),
            dict(db.litellm_proxymodeltable.params_by_model_id),
            len(db.litellm_budgettable.rows),
        )

        await new_tag(
            tag=TagNewRequest(name="retry-tag", models=["db-model"], max_budget=10.0), user_api_key_dict=admin
        )

    assert after_failed_create == ({}, {"db-model": {"model": "gpt-4"}}, 0)
    assert list(db.litellm_tagtable.rows_by_name) == ["retry-tag"]
    assert json.loads(db.litellm_tagtable.rows_by_name["retry-tag"].model_info) == {"db-model": "db-model"}
    assert db.litellm_proxymodeltable.params_by_model_id == {"db-model": {"model": "gpt-4", "tags": ["retry-tag"]}}
    assert len(db.litellm_budgettable.rows) == 1


@pytest.mark.asyncio
async def test_new_tag_whose_model_write_fails_keeps_neither_the_tag_nor_the_models_already_tagged():
    from litellm.proxy.management_endpoints.tag_management_endpoints import new_tag

    untagged: Final = {"first-model": {"model": "gpt-4"}, "second-model": {"model": "gpt-4"}}
    db: Final = _RollbackDb(untagged, unwritable=frozenset({"second-model"}))
    admin: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)

    with _new_tag_doubles(db), pytest.raises(HTTPException, match="database connection lost"):
        await new_tag(
            tag=TagNewRequest(name="retry-tag", models=["first-model", "second-model"]), user_api_key_dict=admin
        )

    assert db.litellm_tagtable.rows_by_name == {}
    assert db.litellm_proxymodeltable.params_by_model_id == untagged


@pytest.mark.asyncio
async def test_two_tags_created_on_one_model_at_the_same_time_both_land_on_the_model():
    from litellm.proxy.management_endpoints.tag_management_endpoints import new_tag

    db: Final = _RollbackDb({"db-model": {"model": "gpt-4"}})
    admin: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)

    with _new_tag_doubles(db):
        await asyncio.gather(
            new_tag(tag=TagNewRequest(name="tag-a", models=["db-model"]), user_api_key_dict=admin),
            new_tag(tag=TagNewRequest(name="tag-b", models=["db-model"]), user_api_key_dict=admin),
        )

    assert sorted(db.litellm_tagtable.rows_by_name) == ["tag-a", "tag-b"]
    assert db.litellm_proxymodeltable.params_by_model_id == {"db-model": {"model": "gpt-4", "tags": ["tag-a", "tag-b"]}}


@pytest.mark.asyncio
async def test_update_tag_invalidates_only_the_tag_cache():
    """An update can change the tag's budget but never the set of names, so the registry stands."""
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    try:
        with (
            _tag_cache_doubles() as (recording_cache, mock_publish),
            patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
            patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "default_user_id"),
        ):
            mock_db = Mock()
            mock_prisma.db = mock_db

            existing_tag = Mock()
            existing_tag.tag_name = "cache-tag"
            existing_tag.budget_id = None
            mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=existing_tag)
            mock_db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])

            updated_tag = Mock()
            updated_tag.tag_name = "cache-tag"
            updated_tag.description = "updated"
            updated_tag.models = []
            updated_tag.model_info = {}
            updated_tag.spend = 0.0
            updated_tag.budget_id = None
            updated_tag.created_at = datetime.now()
            updated_tag.updated_at = datetime.now()
            updated_tag.created_by = "test-user-123"
            mock_db.litellm_tagtable.update = AsyncMock(return_value=updated_tag)

            response = client.post(
                "/tag/update",
                json={"name": "cache-tag", "description": "updated"},
                headers={"Authorization": "Bearer sk-9876"},
            )
            assert response.status_code == 200

            assert recording_cache.deleted == ["tag:cache-tag"]
            assert _published_keys(mock_publish) == ["tag:cache-tag"]
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_delete_tag_invalidates_tag_and_registry_caches():
    """Without this a deleted tag keeps its cached budget enforced until the TTL expires."""
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    try:
        with (
            _tag_cache_doubles() as (recording_cache, mock_publish),
            patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        ):
            mock_db = Mock()
            mock_prisma.db = mock_db

            existing_tag = Mock()
            existing_tag.tag_name = "cache-tag"
            mock_db.litellm_tagtable.find_unique = AsyncMock(return_value=existing_tag)
            mock_db.litellm_tagtable.delete = AsyncMock(return_value=existing_tag)

            response = client.post(
                "/tag/delete",
                json={"name": "cache-tag"},
                headers={"Authorization": "Bearer sk-9876"},
            )
            assert response.status_code == 200

            assert recording_cache.deleted == ["tag:cache-tag", "tag_registry"]
            assert _published_keys(mock_publish) == ["tag:cache-tag", "tag_registry"]
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_list_tags_with_dynamic_tags():
    """
    Test that list_tags uses group_by to get distinct dynamic tags efficiently
    and merges them with stored tags, excluding duplicates.
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
            mock_db = Mock()
            mock_prisma.db = mock_db

            # Setup stored tags
            stored_tag = Mock()
            stored_tag.tag_name = "stored-tag"
            stored_tag.description = "A stored tag"
            stored_tag.models = ["model-1"]
            stored_tag.model_info = {}
            stored_tag.spend = 0.0
            stored_tag.budget_id = None
            stored_tag.created_at = datetime(2025, 1, 1)
            stored_tag.updated_at = datetime(2025, 1, 1)
            stored_tag.created_by = "user-123"
            stored_tag.litellm_budget_table = None
            mock_db.litellm_tagtable.find_many = AsyncMock(return_value=[stored_tag])

            # Setup dynamic tags via group_by — includes one that overlaps with stored
            mock_db.litellm_dailytagspend.group_by = AsyncMock(
                return_value=[
                    {
                        "tag": "dynamic-tag-1",
                        "_min": {"created_at": "2025-02-01T00:00:00Z"},
                        "_max": {"updated_at": "2025-03-01T00:00:00Z"},
                    },
                    {
                        "tag": "dynamic-tag-2",
                        "_min": {"created_at": "2025-02-02T00:00:00Z"},
                        "_max": {"updated_at": "2025-03-02T00:00:00Z"},
                    },
                    {
                        "tag": "stored-tag",
                        "_min": {"created_at": "2025-01-01T00:00:00Z"},
                        "_max": {"updated_at": "2025-01-01T00:00:00Z"},
                    },  # duplicate, should be excluded
                ]
            )

            headers = {"Authorization": "Bearer sk-9876"}
            response = client.get("/tag/list", headers=headers)

            assert response.status_code == 200
            result = response.json()

            # Should have 1 stored + 2 dynamic (the duplicate excluded)
            assert len(result) == 3

            tag_names = [t["name"] for t in result]
            assert "stored-tag" in tag_names
            assert "dynamic-tag-1" in tag_names
            assert "dynamic-tag-2" in tag_names

            # Verify dynamic tags include created_at/updated_at
            dynamic_tags = {t["name"]: t for t in result if t["name"].startswith("dynamic-")}
            assert dynamic_tags["dynamic-tag-1"]["created_at"] is not None
            assert dynamic_tags["dynamic-tag-1"]["updated_at"] is not None

    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_list_tags_no_dynamic_tags():
    """
    Test list_tags when there are no dynamic tags in the spend table.
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
            mock_db = Mock()
            mock_prisma.db = mock_db

            stored_tag = Mock()
            stored_tag.tag_name = "stored-tag"
            stored_tag.description = "A stored tag"
            stored_tag.models = []
            stored_tag.model_info = None
            stored_tag.spend = 0.0
            stored_tag.budget_id = None
            stored_tag.created_at = datetime(2025, 1, 1)
            stored_tag.updated_at = datetime(2025, 1, 1)
            stored_tag.created_by = "user-123"
            stored_tag.litellm_budget_table = None
            mock_db.litellm_tagtable.find_many = AsyncMock(return_value=[stored_tag])

            mock_db.litellm_dailytagspend.group_by = AsyncMock(return_value=[])

            headers = {"Authorization": "Bearer sk-9876"}
            response = client.get("/tag/list", headers=headers)

            assert response.status_code == 200
            result = response.json()
            assert len(result) == 1
            assert result[0]["name"] == "stored-tag"

    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_internal_user_list_tags_only_returns_tags_used_by_their_keys():
    """
    Internal users can view tag usage, but the tag list must be scoped to tags
    produced by API keys owned by the caller.
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        api_key="current-owned-key",
        user_id="internal-user-123",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
            mock_db = Mock()
            mock_prisma.db = mock_db

            owned_key_record = Mock()
            owned_key_record.token = "owned-key"
            fake_token_table = FakeVerificationTokenTable([owned_key_record])
            mock_db.litellm_verificationtoken = fake_token_table

            mock_db.litellm_dailytagspend.group_by = AsyncMock(
                return_value=[
                    {
                        "tag": "dynamic-owned-tag",
                        "_min": {"created_at": "2025-02-02T00:00:00Z"},
                        "_max": {"updated_at": "2025-03-02T00:00:00Z"},
                    },
                ]
            )
            mock_db.query_raw = AsyncMock(return_value=[{"tag_name": "stored-owned-tag"}])

            stored_tag = Mock()
            stored_tag.tag_name = "stored-owned-tag"
            stored_tag.description = "A stored tag used by the caller"
            stored_tag.models = ["model-1"]
            stored_tag.model_info = {}
            stored_tag.spend = 0.0
            stored_tag.budget_id = None
            stored_tag.created_at = datetime(2025, 1, 1)
            stored_tag.updated_at = datetime(2025, 1, 1)
            stored_tag.created_by = "admin-user"
            stored_tag.litellm_budget_table = None
            mock_db.litellm_tagtable.find_many = AsyncMock(return_value=[stored_tag])

            response = client.get(
                "/tag/list",
                headers={"Authorization": "Bearer test-key"},
            )

            assert response.status_code == 200
            assert [tag["name"] for tag in response.json()] == [
                "stored-owned-tag",
                "dynamic-owned-tag",
            ]
            assert fake_token_table.calls == [{"where": {"user_id": "internal-user-123"}}]
            owned_keys = ["current-owned-key", "owned-key"]
            assert mock_db.litellm_dailytagspend.group_by.await_args.kwargs["where"] == {
                "tag": {"not": None},
                "api_key": {"in": owned_keys},
            }
            assert mock_db.query_raw.await_args.args[1:] == (owned_keys, None, None)
            assert mock_db.litellm_tagtable.find_many.await_args.kwargs["where"] == {
                "tag_name": {"in": ["stored-owned-tag"]}
            }

    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_internal_user_list_tags_does_not_500_on_unsupported_prisma_kwarg():
    """
    Regression: /tag/list returned 500 for every internal user because the
    non-admin branch looked up the caller's keys with
    ``find_many(select={"token": True})``, and the generated prisma client has no
    ``select`` kwarg. This reproduces the reported case exactly: a freshly created
    internal user with no tag spend yet, which must get an empty 200 rather than
    "LiteLLM_VerificationTokenActions.find_many() got an unexpected keyword
    argument 'select'".
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        api_key="new-user-key",
        user_id="brand-new-internal-user",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
            mock_db = Mock()
            mock_prisma.db = mock_db

            key_record = Mock()
            key_record.token = "new-user-key"
            fake_token_table = FakeVerificationTokenTable([key_record])
            mock_db.litellm_verificationtoken = fake_token_table

            mock_db.litellm_dailytagspend.group_by = AsyncMock(return_value=[])
            mock_db.litellm_tagtable.find_many = AsyncMock(return_value=[])
            mock_db.query_raw = AsyncMock(return_value=[])

            response = client.get("/tag/list", headers={"Authorization": "Bearer new-user-key"})

            assert response.status_code == 200, response.text
            assert response.json() == []
            assert fake_token_table.calls == [{"where": {"user_id": "brand-new-internal-user"}}]
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_list_tags_with_date_range_filters_dynamic_tags():
    """
    /tag/list?start_date=...&end_date=... should push the date window into
    the dailytagspend group_by WHERE clause so large tables don't get scanned.
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
            mock_db = Mock()
            mock_prisma.db = mock_db
            mock_db.litellm_tagtable.find_many = AsyncMock(return_value=[])
            group_by_mock = AsyncMock(return_value=[])
            mock_db.litellm_dailytagspend.group_by = group_by_mock

            headers = {"Authorization": "Bearer sk-9876"}
            response = client.get(
                "/tag/list?start_date=2026-04-01&end_date=2026-04-29",
                headers=headers,
            )

            assert response.status_code == 200
            group_by_mock.assert_awaited_once()
            where = group_by_mock.await_args.kwargs["where"]
            assert where["tag"] == {"not": None}
            assert where["date"] == {"gte": "2026-04-01", "lte": "2026-04-29"}

    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_internal_user_tag_daily_activity_is_scoped_to_their_keys():
    """
    Internal users must not receive proxy-wide tag spend rows when viewing tag
    usage daily activity.
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        get_tag_daily_activity,
    )

    mock_user_auth = UserAPIKeyAuth(
        user_id="internal-user-123",
        user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch(
            "litellm.proxy.management_endpoints.tag_management_endpoints.get_daily_activity",
            new_callable=AsyncMock,
        ) as mock_get_daily_activity,
    ):
        mock_db = Mock()
        mock_prisma.db = mock_db

        owned_key_record = Mock()
        owned_key_record.token = "owned-key"
        fake_token_table = FakeVerificationTokenTable([owned_key_record])
        mock_db.litellm_verificationtoken = fake_token_table
        mock_get_daily_activity.return_value = "daily-activity-response"

        result = await get_tag_daily_activity(
            start_date="2025-01-01",
            end_date="2025-01-31",
            user_api_key_dict=mock_user_auth,
        )

        assert result == "daily-activity-response"
        assert fake_token_table.calls == [{"where": {"user_id": "internal-user-123"}}]
        mock_get_daily_activity.assert_awaited_once()
        assert mock_get_daily_activity.await_args.kwargs["api_key"] == ["owned-key"]


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", ["unowned-key", "unattributed", "raw:unattributed", "raw:raw:unattributed"])
async def test_internal_user_tag_daily_activity_rejects_unowned_api_key_filter(api_key: str):
    """
    If an internal user filters tag usage by an API key they do not own, the
    endpoint should return an empty scoped filter instead of exposing that key's
    tag spend.
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        get_tag_daily_activity,
    )

    mock_user_auth = UserAPIKeyAuth(
        user_id="internal-user-123",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch(
            "litellm.proxy.management_endpoints.tag_management_endpoints.get_daily_activity",
            new_callable=AsyncMock,
        ) as mock_get_daily_activity,
    ):
        mock_db = Mock()
        mock_prisma.db = mock_db

        owned_key_record = Mock()
        owned_key_record.token = "owned-key"
        fake_token_table = FakeVerificationTokenTable([owned_key_record])
        mock_db.litellm_verificationtoken = fake_token_table
        result = await get_tag_daily_activity(
            start_date="2025-01-01",
            end_date="2025-01-31",
            api_key=api_key,
            user_api_key_dict=mock_user_auth,
        )

        assert fake_token_table.calls == [{"where": {"user_id": "internal-user-123"}}]
        assert result.results == []
        assert result.metadata.total_spend == 0
        assert result.metadata.total_api_requests == 0
        mock_get_daily_activity.assert_not_awaited()


@pytest.mark.asyncio
async def test_internal_user_tag_daily_activity_scopes_to_current_key_without_user_id():
    """
    If an internal-user token has no user_id, it should still scope tag usage to
    the current request key instead of falling back to proxy-wide tag spend.
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        get_tag_daily_activity,
    )

    mock_user_auth = UserAPIKeyAuth(
        api_key="current-owned-key",
        user_id=None,
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch(
            "litellm.proxy.management_endpoints.tag_management_endpoints.get_daily_activity",
            new_callable=AsyncMock,
        ) as mock_get_daily_activity,
    ):
        mock_db = Mock()
        mock_prisma.db = mock_db
        fake_token_table = FakeVerificationTokenTable([])
        mock_db.litellm_verificationtoken = fake_token_table
        mock_get_daily_activity.return_value = "daily-activity-response"

        result = await get_tag_daily_activity(
            start_date="2025-01-01",
            end_date="2025-01-31",
            user_api_key_dict=mock_user_auth,
        )

        assert result == "daily-activity-response"
        assert fake_token_table.calls == []
        mock_get_daily_activity.assert_awaited_once()
        assert mock_get_daily_activity.await_args.kwargs["api_key"] == ["current-owned-key"]


@pytest.mark.asyncio
async def test_internal_user_tag_daily_activity_without_any_scoped_keys_returns_empty():
    """
    If an internal-user token has neither user_id nor api_key, the endpoint must
    return an empty response instead of dropping the API key filter.
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        get_tag_daily_activity,
    )

    mock_user_auth = UserAPIKeyAuth(
        user_id=None,
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch(
            "litellm.proxy.management_endpoints.tag_management_endpoints.get_daily_activity",
            new_callable=AsyncMock,
        ) as mock_get_daily_activity,
    ):
        mock_db = Mock()
        mock_prisma.db = mock_db
        fake_token_table = FakeVerificationTokenTable([])
        mock_db.litellm_verificationtoken = fake_token_table

        result = await get_tag_daily_activity(
            start_date="2025-01-01",
            end_date="2025-01-31",
            user_api_key_dict=mock_user_auth,
        )

        assert result.results == []
        assert result.metadata.total_spend == 0
        assert result.metadata.total_api_requests == 0
        assert fake_token_table.calls == []
        mock_get_daily_activity.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_tag_daily_activity_requires_database_connection():
    """
    Tag daily activity should fail with the same explicit DB error used by other
    tag endpoints instead of raising an AttributeError during scope resolution.
    """
    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        get_tag_daily_activity,
    )

    mock_user_auth = UserAPIKeyAuth(
        user_id="internal-user-123",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    with patch("litellm.proxy.proxy_server.prisma_client", None):
        with pytest.raises(HTTPException) as exc_info:
            await get_tag_daily_activity(
                start_date="2025-01-01",
                end_date="2025-01-31",
                user_api_key_dict=mock_user_auth,
            )

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Database not connected"


@pytest.mark.parametrize(
    ("query", "expected_take"),
    [("", None), ("?limit=25", 25)],
)
def test_list_tags_caps_the_dynamic_tags_only_when_a_limit_is_passed(query: str, expected_take: int | None) -> None:
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user-123", user_role=LitellmUserRoles.PROXY_ADMIN
    )
    try:
        with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
            mock_prisma.db = Mock()
            mock_prisma.db.litellm_tagtable.find_many = AsyncMock(return_value=[])
            group_by_mock: Final = AsyncMock(return_value=[])
            mock_prisma.db.litellm_dailytagspend.group_by = group_by_mock

            response: Final = client.get(f"/tag/list{query}")

            assert response.status_code == 200
            assert group_by_mock.await_args.kwargs["take"] == expected_take
    finally:
        app.dependency_overrides.clear()


def test_list_tags_rejects_a_limit_above_the_maximum() -> None:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user-123", user_role=LitellmUserRoles.PROXY_ADMIN
    )
    try:
        response: Final = client.get(f"/tag/list?limit={constants.USAGE_TOP_TAGS_MAX + 1}")
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_list_tags_without_date_range_omits_date_filter():
    """When no date range is passed, the WHERE clause must not carry a date key."""
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
            mock_db = Mock()
            mock_prisma.db = mock_db
            mock_db.litellm_tagtable.find_many = AsyncMock(return_value=[])
            group_by_mock = AsyncMock(return_value=[])
            mock_db.litellm_dailytagspend.group_by = group_by_mock

            headers = {"Authorization": "Bearer sk-9876"}
            response = client.get("/tag/list", headers=headers)

            assert response.status_code == 200
            group_by_mock.assert_awaited_once()
            where = group_by_mock.await_args.kwargs["where"]
            assert "date" not in where

    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "query, expected_detail_fragment",
    [
        ("?start_date=2026-04-01", "must be provided together"),
        ("?end_date=2026-04-29", "must be provided together"),
        ("?start_date=2026-04-29&end_date=2026-04-01", "on or before end_date"),
        ("?start_date=not-a-date&end_date=2026-04-29", "YYYY-MM-DD"),
    ],
)
@pytest.mark.asyncio
async def test_list_tags_rejects_invalid_date_range(query, expected_detail_fragment):
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    mock_user_auth = UserAPIKeyAuth(
        user_id="test-user-123",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    app.dependency_overrides[user_api_key_auth] = lambda: mock_user_auth

    try:
        with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
            mock_db = Mock()
            mock_prisma.db = mock_db
            mock_db.litellm_tagtable.find_many = AsyncMock(return_value=[])
            mock_db.litellm_dailytagspend.group_by = AsyncMock(return_value=[])

            headers = {"Authorization": "Bearer sk-9876"}
            response = client.get(f"/tag/list{query}", headers=headers)

            assert response.status_code == 400
            assert expected_detail_fragment in response.json()["detail"]

    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_get_deployments_by_model_id():
    """
    Test get_deployments_by_model when model is found by model_id
    """
    from unittest.mock import Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        get_deployments_by_model,
    )
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    # Create a mock router
    mock_router = Mock()

    # Setup mock to return deployment by model_id
    mock_deployment = Deployment(
        model_name="gpt-3.5-turbo",
        litellm_params=LiteLLM_Params(model="gpt-3.5-turbo"),
        model_info=ModelInfo(),
    )
    mock_router.registry.return_value.deployment.return_value = mock_deployment

    result = await get_deployments_by_model("model-123", mock_router)

    assert len(result) == 1
    assert result[0] == mock_deployment
    mock_router.registry.return_value.deployment.assert_called_once_with("model-123")


@pytest.mark.asyncio
async def test_get_deployments_by_model_name():
    """
    Test get_deployments_by_model when model is found by model_name
    """
    from unittest.mock import Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        get_deployments_by_model,
    )
    from litellm.types.router import Deployment

    # Create a mock router
    mock_router = Mock()

    # Setup mock to not find by model_id but find by model_name
    mock_router.registry.return_value.deployment.return_value = None
    mock_router.registry.return_value.deployments.return_value = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "test-key"},
            "model_info": {"id": "model-1", "description": "Test model"},
        }
    ]

    result = await get_deployments_by_model("gpt-3.5-turbo", mock_router)

    assert len(result) == 1
    assert result[0].model_name == "gpt-3.5-turbo"
    assert isinstance(result[0], Deployment)
    mock_router.registry.return_value.deployment.assert_called_once_with("gpt-3.5-turbo")
    mock_router.registry.return_value.deployments.assert_called_once_with("gpt-3.5-turbo")


@pytest.mark.asyncio
async def test_get_deployments_by_model_not_found():
    """
    Test get_deployments_by_model when model is not found
    """
    from unittest.mock import Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        get_deployments_by_model,
    )

    # Create a mock router
    mock_router = Mock()

    # Setup mock to not find model by either method
    mock_router.registry.return_value.deployment.return_value = None
    mock_router.registry.return_value.deployments.return_value = None

    result = await get_deployments_by_model("nonexistent-model", mock_router)

    assert len(result) == 0
    assert result == []
    mock_router.registry.return_value.deployment.assert_called_once_with("nonexistent-model")
    mock_router.registry.return_value.deployments.assert_called_once_with("nonexistent-model")


@pytest.mark.asyncio
async def test_add_tag_to_model_preserves_encrypted_fields():
    """
    Test that _add_tag_to_model preserves encrypted fields when adding tags
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        _add_tag_to_model,
    )
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
        # Setup prisma mocks
        mock_db = Mock()
        mock_prisma.db = mock_db

        # Mock the database model with encrypted fields
        db_model = Mock()
        db_model.model_id = "model-123"
        db_model.litellm_params = {
            "model": "gpt-3.5-turbo",
            "api_key": "encrypted_api_key_value",  # This should be preserved
            "api_base": "https://api.openai.com",
            "other_encrypted_field": "encrypted_value",
        }

        # Mock find_unique to return the db model
        mock_db.litellm_proxymodeltable.find_unique = AsyncMock(return_value=db_model)

        # Mock update
        mock_db.litellm_proxymodeltable.update = AsyncMock(return_value=db_model)

        # Create deployment
        deployment = Deployment(
            model_name="gpt-3.5-turbo",
            litellm_params=LiteLLM_Params(model="gpt-3.5-turbo"),
            model_info=ModelInfo(id="model-123"),
        )

        # Call the function
        await _add_tag_to_model(mock_db, deployment.model_info.id, "test-tag")

        # Verify find_unique was called
        mock_db.litellm_proxymodeltable.find_unique.assert_called_once_with(where={"model_id": "model-123"})

        # Verify update was called with preserved encrypted fields
        update_call = mock_db.litellm_proxymodeltable.update.call_args
        assert update_call[1]["where"] == {"model_id": "model-123"}

        # Parse the updated litellm_params
        updated_params = json.loads(update_call[1]["data"]["litellm_params"])

        # Verify tag was added
        assert "tags" in updated_params
        assert "test-tag" in updated_params["tags"]

        # Verify encrypted fields were preserved
        assert updated_params["api_key"] == "encrypted_api_key_value"
        assert updated_params["other_encrypted_field"] == "encrypted_value"
        assert updated_params["model"] == "gpt-3.5-turbo"
        assert updated_params["api_base"] == "https://api.openai.com"


@pytest.mark.asyncio
async def test_add_tag_to_model_with_string_params():
    """
    Test that _add_tag_to_model handles string litellm_params correctly
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        _add_tag_to_model,
    )
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
        # Setup prisma mocks
        mock_db = Mock()
        mock_prisma.db = mock_db

        # Mock the database model with litellm_params as string
        db_model = Mock()
        db_model.model_id = "model-456"
        db_model.litellm_params = json.dumps(
            {
                "model": "claude-3",
                "api_key": "encrypted_claude_key",
            }
        )

        # Mock find_unique to return the db model
        mock_db.litellm_proxymodeltable.find_unique = AsyncMock(return_value=db_model)

        # Mock update
        mock_db.litellm_proxymodeltable.update = AsyncMock(return_value=db_model)

        # Create deployment
        deployment = Deployment(
            model_name="claude-3",
            litellm_params=LiteLLM_Params(model="claude-3"),
            model_info=ModelInfo(id="model-456"),
        )

        # Call the function
        await _add_tag_to_model(mock_db, deployment.model_info.id, "test-tag-2")

        # Verify update was called
        update_call = mock_db.litellm_proxymodeltable.update.call_args
        updated_params = json.loads(update_call[1]["data"]["litellm_params"])

        # Verify tag was added and encrypted field preserved
        assert "tags" in updated_params
        assert "test-tag-2" in updated_params["tags"]
        assert updated_params["api_key"] == "encrypted_claude_key"


@pytest.mark.asyncio
async def test_add_tag_to_model_no_duplicate_tags():
    """
    Test that _add_tag_to_model doesn't add duplicate tags
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        _add_tag_to_model,
    )
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
        # Setup prisma mocks
        mock_db = Mock()
        mock_prisma.db = mock_db

        # Mock the database model with existing tags
        db_model = Mock()
        db_model.model_id = "model-789"
        db_model.litellm_params = {
            "model": "gpt-4",
            "api_key": "encrypted_key",
            "tags": ["existing-tag", "another-tag"],
        }

        # Mock find_unique to return the db model
        mock_db.litellm_proxymodeltable.find_unique = AsyncMock(return_value=db_model)

        # Mock update
        mock_db.litellm_proxymodeltable.update = AsyncMock(return_value=db_model)

        # Create deployment
        deployment = Deployment(
            model_name="gpt-4",
            litellm_params=LiteLLM_Params(model="gpt-4"),
            model_info=ModelInfo(id="model-789"),
        )

        # Try to add an existing tag
        await _add_tag_to_model(mock_db, deployment.model_info.id, "existing-tag")

        # Verify update was called
        update_call = mock_db.litellm_proxymodeltable.update.call_args
        updated_params = json.loads(update_call[1]["data"]["litellm_params"])

        # Verify no duplicate tags
        assert updated_params["tags"].count("existing-tag") == 1
        assert len(updated_params["tags"]) == 2
        assert "another-tag" in updated_params["tags"]


@pytest.mark.asyncio
async def test_add_tag_to_model_model_not_found():
    """
    Test that _add_tag_to_model raises HTTPException when model not found
    """
    from unittest.mock import AsyncMock, Mock

    from litellm.proxy.management_endpoints.tag_management_endpoints import (
        _add_tag_to_model,
    )
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma:
        # Setup prisma mocks
        mock_db = Mock()
        mock_prisma.db = mock_db

        # Mock find_unique to return None (model not found)
        mock_db.litellm_proxymodeltable.find_unique = AsyncMock(return_value=None)

        # Create deployment
        deployment = Deployment(
            model_name="nonexistent-model",
            litellm_params=LiteLLM_Params(model="nonexistent-model"),
            model_info=ModelInfo(id="model-999"),
        )

        with pytest.raises(HTTPException) as exc_info:
            await _add_tag_to_model(mock_db, deployment.model_info.id, "test-tag")

        assert exc_info.value.status_code == 404
        assert "not found in database" in str(exc_info.value.detail)


class _StoredTagTable:
    def __init__(self, model_info: object) -> None:
        self.model_info = model_info

    async def find_many(self, where: object = None, include: object = None) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                tag_name="routed-tag",
                description="Routes to one model",
                models=["model-1"],
                model_info=self.model_info,
                spend=1.25,
                budget_id=None,
                created_at=datetime(2025, 1, 1),
                updated_at=datetime(2025, 1, 2),
                created_by="user-123",
                litellm_budget_table=None,
            )
        ]


class _NoDynamicTagSpend:
    async def group_by(
        self, by: object, where: object, min: object, max: object, order: object, take: object
    ) -> list[object]:
        return []


@pytest.mark.parametrize(
    ("stored_model_info", "returned_model_info"),
    [
        ('{"model-1": "gpt-4o"}', {"model-1": "gpt-4o"}),
        ({"model-1": "gpt-4o"}, {"model-1": "gpt-4o"}),
        (None, {}),
    ],
)
def test_tag_info_and_tag_list_return_the_stored_model_info_decoded(
    monkeypatch, stored_model_info, returned_model_info
):
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(
            db=SimpleNamespace(
                litellm_tagtable=_StoredTagTable(stored_model_info),
                litellm_dailytagspend=_NoDynamicTagSpend(),
            )
        ),
    )
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user-123", user_role=LitellmUserRoles.PROXY_ADMIN
    )
    try:
        info_response = client.post("/tag/info", json={"names": ["routed-tag"]})
        list_response = client.get("/tag/list")
    finally:
        app.dependency_overrides.clear()

    assert info_response.status_code == 200
    assert info_response.json()["routed-tag"]["model_info"] == returned_model_info
    assert list_response.status_code == 200
    assert [tag["model_info"] for tag in list_response.json()] == [returned_model_info]


def test_tag_info_and_tag_list_return_the_spend_charged_to_the_tag(monkeypatch):
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(
            db=SimpleNamespace(
                litellm_tagtable=_StoredTagTable(None),
                litellm_dailytagspend=_NoDynamicTagSpend(),
            )
        ),
    )
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user-123", user_role=LitellmUserRoles.PROXY_ADMIN
    )
    try:
        info_response = client.post("/tag/info", json={"names": ["routed-tag"]})
        list_response = client.get("/tag/list")
    finally:
        app.dependency_overrides.clear()

    assert info_response.status_code == 200, info_response.text
    assert info_response.json()["routed-tag"]["spend"] == 1.25
    assert list_response.status_code == 200, list_response.text
    assert [tag["spend"] for tag in list_response.json()] == [1.25]


class _OneKeyTable:
    async def find_many(self, where: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(token="hashed-key")]


class _SharedTagSpend:
    async def group_by(self, by: object, where: object, min: object, max: object) -> list[dict[str, object]]:
        return [{"tag": "routed-tag", "_min": {"created_at": None}, "_max": {"updated_at": None}}]


def test_tag_info_and_tag_list_hide_the_tag_wide_spend_from_an_internal_user(monkeypatch):
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(
            db=SimpleNamespace(
                litellm_tagtable=_StoredTagTable(None),
                litellm_dailytagspend=_SharedTagSpend(),
                litellm_verificationtoken=_OneKeyTable(),
            )
        ),
    )
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user-123", user_role=LitellmUserRoles.INTERNAL_USER
    )
    try:
        info_response = client.post("/tag/info", json={"names": ["routed-tag"]})
        list_response = client.get("/tag/list")
    finally:
        app.dependency_overrides.clear()

    assert info_response.status_code == 200, info_response.text
    assert "spend" not in info_response.json()["routed-tag"]
    assert list_response.status_code == 200, list_response.text
    assert [tag["name"] for tag in list_response.json()] == ["routed-tag"]
    assert "spend" not in list_response.json()[0]


class _OnlyExistingTagTable:
    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        return SimpleNamespace(tag_name="existing-tag") if where["tag_name"] == "existing-tag" else None

    async def find_many(self, **_: object) -> list[SimpleNamespace]:
        return []


@pytest.mark.parametrize(
    ("path", "body", "status_code", "detail"),
    [
        ("/tag/info", {"names": ["missing-tag"]}, 404, "Tags not found: ['missing-tag']"),
        ("/tag/update", {"name": "missing-tag", "max_budget": 5}, 404, "Tag missing-tag not found"),
        ("/tag/delete", {"name": "missing-tag"}, 404, "Tag missing-tag not found"),
        ("/tag/new", {"name": "existing-tag"}, 400, "Tag existing-tag already exists"),
    ],
)
def test_tag_endpoints_answer_a_missing_or_duplicate_tag_with_its_own_status_not_500(
    monkeypatch: pytest.MonkeyPatch, path: str, body: Mapping[str, object], status_code: int, detail: str
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_tagtable=_OnlyExistingTagTable()))
    )
    monkeypatch.setattr(proxy_server, "llm_router", object())
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user-123", user_role=LitellmUserRoles.PROXY_ADMIN
    )
    try:
        response: Final = client.post(path, json=body)
    finally:
        app.dependency_overrides.clear()

    assert (response.status_code, response.json()) == (status_code, {"detail": detail}), response.text


@pytest.mark.asyncio
async def test_impersonated_internal_user_tag_activity_filter_excludes_actor_key() -> None:
    from litellm.proxy.management_endpoints.tag_management_endpoints import get_tag_daily_activity_api_key_filter

    actor_token = "service-key-hash"
    subject_token = "subject-key-hash"
    prisma = cast(
        PrismaClient,
        SimpleNamespace(
            db=SimpleNamespace(litellm_verificationtoken=FakeVerificationTokenTable((Mock(token=subject_token),)))
        ),
    )
    auth = UserAPIKeyAuth(
        api_key=actor_token,
        token=actor_token,
        user_id="internal-user",
        user_role=LitellmUserRoles.INTERNAL_USER,
    ).model_copy(update={"impersonated_by": "service-key"})

    api_keys = await get_tag_daily_activity_api_key_filter(prisma, auth, None)

    assert api_keys == [subject_token]
    assert actor_token not in api_keys
