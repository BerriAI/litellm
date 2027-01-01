"""
TAG MANAGEMENT

All /tag management endpoints

/tag/new
/tag/info
/tag/update
/tag/delete
/tag/list
"""

import json
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timedelta
from itertools import chain
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, overload, runtime_checkable

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ConfigDict, TypeAdapter

from litellm import constants
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    json_contains,
    require_attributes,
    set_item,
    subscript,
)
from litellm.proxy._types import UserAPIKeyAuth, user_api_key_has_admin_view
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.config_sync_pubsub import publish_model_rows_written
from litellm.proxy.management_endpoints.common_daily_activity import (
    SpendAnalyticsPaginatedResponse,
    get_daily_activity,
)
from litellm.proxy.management_endpoints.common_utils import validate_budget_duration, validate_finite_spend
from litellm.proxy.management_helpers.utils import handle_budget_for_entity
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters import (
    tag_counter,
)
from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE, find_many_in
from litellm.repositories.daily_activity_buckets import api_key_from_bucket
from litellm.repositories.model_repository import ModelRepository
from litellm.repositories.table_repositories import (
    DailyTagSpendRepository,
)
from litellm.repositories.tag_repository import TagRepository
from litellm.repositories.verification_token_repository import (
    VerificationTokenRepository,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.tag_management import (
    TagConfig,
    TagDeleteRequest,
    TagInfoRequest,
    TagNewRequest,
    TagUpdateRequest,
)

if TYPE_CHECKING:
    from prisma.models import LiteLLM_BudgetTable as PrismaBudgetTable
    from prisma.models import LiteLLM_TagTable as PrismaTagTable
    from prisma.models import LiteLLM_VerificationToken as PrismaVerificationToken

    from litellm import Router
    from litellm.proxy.utils import PrismaClient
    from litellm.types.router import Deployment

router: Final = APIRouter()

_DECODED_JSON: Final = TypeAdapter(object)
_NEW_TAG_TX_TIMEOUT: Final = timedelta(seconds=30)


class _TagRecord(Protocol):
    tag_name: str
    description: str | None
    models: Sequence[str]
    model_info: object
    spend: float
    budget_id: str | None
    created_at: datetime
    updated_at: datetime
    created_by: str | None
    litellm_budget_table: "PrismaBudgetTable | None"


class _TagTableClient(Protocol):
    async def find_unique(self, where: Mapping[str, object]) -> "_TagRecord | None": ...

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        include: Mapping[str, object] | None = None,
    ) -> "Sequence[_TagRecord]": ...

    async def create(self, data: Mapping[str, object]) -> "PrismaTagTable": ...

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> "PrismaTagTable": ...

    async def delete(self, where: Mapping[str, object]) -> "PrismaTagTable | None": ...


class _TaggableModelRow(Protocol):
    @property
    def litellm_params(self) -> object: ...


class _TaggableModelTable(Protocol):
    async def find_unique(self, where: Mapping[str, object]) -> "_TaggableModelRow | None": ...

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> object: ...


_LOCK_MODEL_ROWS: Final = (
    'SELECT model_id FROM "LiteLLM_ProxyModelTable" WHERE model_id = ANY($1::text[]) '
    'ORDER BY model_id COLLATE "C" FOR UPDATE'
)


class _NewTagTx(Protocol):
    @property
    def litellm_tagtable(self) -> _TagTableClient: ...

    @property
    def litellm_proxymodeltable(self) -> _TaggableModelTable: ...

    async def query_raw(self, query: str, *args: object) -> object: ...


@runtime_checkable
class _NewTagTxFactory(Protocol):
    def __call__(
        self, *, max_wait: timedelta = ..., timeout: timedelta = ...
    ) -> AbstractAsyncContextManager[_NewTagTx]: ...


class _NewTagTxClient(LiteLLMBaseModel):
    model_config = ConfigDict(
        arbitrary_types_allowed=True, frozen=True, from_attributes=True, hide_input_in_errors=True
    )

    tx: _NewTagTxFactory


class _VerificationTokenTableClient(Protocol):
    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
    ) -> "Sequence[PrismaVerificationToken]": ...


class _DailyTagSpendGroupByRow(TypedDict):
    tag: str | None
    _min: Mapping[str, object]
    _max: Mapping[str, object]


class _DailyTagSpendTableClient(Protocol):
    async def group_by(
        self,
        by: Sequence[str],
        where: Mapping[str, object] | None = None,
        min: Mapping[str, object] | None = None,
        max: Mapping[str, object] | None = None,
        order: Sequence[Mapping[str, object]] | None = None,
        take: int | None = None,
    ) -> "Sequence[_DailyTagSpendGroupByRow]": ...


@overload
def _table(repository: DailyTagSpendRepository) -> "_DailyTagSpendTableClient": ...


@overload
def _table(repository: TagRepository) -> "_TagTableClient": ...


@overload
def _table(repository: VerificationTokenRepository) -> "_VerificationTokenTableClient": ...


def _table(
    repository: DailyTagSpendRepository | TagRepository | VerificationTokenRepository,
) -> object:
    prisma_table: Final[object] = repository.table
    return prisma_table


async def _evict_tag_cache_keys(cache_keys: Sequence[str]) -> None:
    """
    Every endpoint that mutates a tag row must call this, or a deleted tag keeps its budget
    enforced and a newly created one stays invisible to the cached name registry until the TTL
    expires: auth reads tags cache-first, with no freshness check.
    """
    from litellm.proxy.common_utils.cache_invalidation_pubsub import (
        evict_and_broadcast,
    )
    from litellm.proxy.proxy_server import user_api_key_cache

    await evict_and_broadcast(cache_keys=cache_keys, user_api_key_cache=user_api_key_cache)


async def _get_internal_user_api_keys(
    prisma_client: "PrismaClient",
    user_api_key_dict: UserAPIKeyAuth,
) -> list[str]:
    user_role: Final = user_api_key_dict.user_role
    if user_role is None or not user_role.is_internal_user_role:
        return []

    user_api_keys: Final[set[str]] = set()
    if user_api_key_dict.api_key and user_api_key_dict.impersonated_by is None:
        user_api_keys.add(user_api_key_dict.api_key)

    user_id: Final = user_api_key_dict.user_id
    if user_id is None:
        return sorted(user_api_keys)

    key_records: Final = await _table(VerificationTokenRepository(prisma_client)).find_many(
        where={"user_id": user_id},
    )
    user_api_keys.update(key_record.token for key_record in key_records if getattr(key_record, "token", None))

    return sorted(user_api_keys)


async def _get_tag_list_scope(
    prisma_client: "PrismaClient",
    user_api_key_dict: UserAPIKeyAuth,
) -> Mapping[str, Mapping[str, Sequence[str]]] | None:
    user_role: Final = user_api_key_dict.user_role
    if user_api_key_has_admin_view(user_api_key_dict) or (user_role is None or not user_role.is_internal_user_role):
        return None

    scoped_api_keys: Final = await _get_internal_user_api_keys(
        prisma_client=prisma_client,
        user_api_key_dict=user_api_key_dict,
    )
    return {"api_key": {"in": scoped_api_keys}}


async def get_tag_daily_activity_api_key_filter(
    prisma_client: "PrismaClient",
    user_api_key_dict: UserAPIKeyAuth,
    requested_api_key: str | None,
) -> str | list[str] | None:
    selected_key: Final = api_key_from_bucket(requested_api_key) if requested_api_key else None
    user_role: Final = user_api_key_dict.user_role
    if user_api_key_has_admin_view(user_api_key_dict) or (user_role is None or not user_role.is_internal_user_role):
        return [selected_key] if selected_key is not None else None

    scoped_api_keys: Final = await _get_internal_user_api_keys(
        prisma_client=prisma_client,
        user_api_key_dict=user_api_key_dict,
    )
    if selected_key is not None:
        return [selected_key] if selected_key in scoped_api_keys else []
    return scoped_api_keys


async def _get_model_names(prisma_client: "PrismaClient", model_ids: Sequence[str]) -> dict[str, str]:
    """Helper function to get model names from model IDs"""
    try:
        models: Final = await ModelRepository(prisma_client).writer_table.find_many(
            where={"model_id": {"in": model_ids}}
        )
        return {model.model_id: model.model_name for model in models}
    except Exception as e:
        verbose_proxy_logger.error("Error getting model names: %s", e)
        return {}


async def get_deployments_by_model(model: str, llm_router: "Router") -> list["Deployment"]:
    """
    Get all deployments by model
    """
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    # Check if model id
    deployment: Final = llm_router.registry().deployment(model)
    if deployment is not None:
        return [deployment]

    # Check if model name
    deployments: Final = llm_router.registry().deployments(model)
    if deployments is None:
        return []
    return [
        Deployment(
            model_name=deployment["model_name"],
            litellm_params=LiteLLM_Params(**deployment["litellm_params"]),
            model_info=ModelInfo(**deployment.get("model_info") or {}),
        )
        for deployment in deployments
    ]


@router.post(
    "/tag/new",
    tags=["tag management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def new_tag(
    tag: TagNewRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create a new tag.

    Parameters:
    - name: str - The name of the tag
    - description: Optional[str] - Description of what this tag represents
    - models: List[str] - List of either 'model_id' or 'model_name' allowed for this tag
    - budget_id: Optional[str] - The id for a budget (tpm/rpm/max budget) for the tag

    ### IF NO BUDGET ID - CREATE ONE WITH THESE PARAMS ###
    - max_budget: Optional[float] - Max budget for tag
    - tpm_limit: Optional[int] - Max tpm limit for tag
    - rpm_limit: Optional[int] - Max rpm limit for tag
    - max_parallel_requests: Optional[int] - Max parallel requests for tag
    - soft_budget: Optional[float] - Get a slack alert when this soft budget is reached
    - model_max_budget: Optional[dict] - Max budget for a specific model
    - budget_duration: Optional[str] - Frequency of resetting tag budget
    """
    from litellm.proxy._types import CommonProxyErrors
    from litellm.proxy.proxy_server import (
        invalidate_spend_counter,
        litellm_proxy_admin_name,
        llm_router,
        prisma_client,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)
    if llm_router is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.no_llm_router.value)
    validate_budget_duration(tag.budget_duration)
    try:
        # Check if tag already exists
        existing_tag: Final = await _table(TagRepository(prisma_client)).find_unique(where={"tag_name": tag.name})
        if existing_tag is not None:
            raise HTTPException(status_code=400, detail=f"Tag {tag.name} already exists")

        model_ids: Final = await _deployment_model_ids(tag.models or [], llm_router)
        await _require_models_in_database(prisma_client, model_ids)

        # Handle budget creation/assignment using common helper
        budget_id: Final = await handle_budget_for_entity(
            data=tag,
            existing_budget_id=None,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            litellm_proxy_admin_name=litellm_proxy_admin_name,
        )

        # Get model names for model_info
        model_info: Final = await _get_model_names(prisma_client, tag.models or [])

        async with _NewTagTxClient.model_validate(prisma_client).tx(
            max_wait=_NEW_TAG_TX_TIMEOUT, timeout=_NEW_TAG_TX_TIMEOUT
        ) as transaction:
            new_tag_record: Final = await transaction.litellm_tagtable.create(
                data={
                    "tag_name": tag.name,
                    "description": tag.description,
                    "models": tag.models or [],
                    "model_info": json.dumps(model_info),
                    "spend": 0.0,
                    "budget_id": budget_id,
                    "created_by": user_api_key_dict.user_id,
                }
            )
            if model_ids:
                await transaction.query_raw(_LOCK_MODEL_ROWS, model_ids)
            for model_id in model_ids:
                await _add_tag_to_model(transaction=transaction, model_id=model_id, tag=tag.name)

        await _evict_tag_cache_keys((AuthObject.tag(tag.name).key, AuthObject.tag_registry().key))
        await invalidate_spend_counter(counter_key=tag_counter(tag.name))
        if model_ids:
            await publish_model_rows_written(model_ids)

        # Build response
        tag_config: Final = TagConfig(
            name=new_tag_record.tag_name,
            description=new_tag_record.description,
            models=new_tag_record.models,
            model_info=model_info,
            created_at=new_tag_record.created_at.isoformat(),
            updated_at=new_tag_record.updated_at.isoformat(),
            created_by=new_tag_record.created_by,
        )

        return {
            "message": f"Tag {tag.name} created successfully",
            "tag": tag_config,
        }
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error creating tag: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


def _decoded_litellm_params(stored: object) -> object:
    if isinstance(stored, str):
        return _DECODED_JSON.validate_python(json.loads(stored))
    stored_mapping: Final = as_str_mapping(stored)
    if stored_mapping is None or not isinstance(stored, dict):
        raise Exception(f"Unexpected litellm_params type: {type(stored)}")
    return stored_mapping


def _with_tags(params: object, tags: object) -> object:
    mapping: Final = as_str_mapping(params)
    if mapping is not None:
        return {**mapping, "tags": tags}
    set_item(params, "tags", tags)
    return params


class _AppendsTag(Protocol):
    def append(self, tag: str, /) -> None: ...


def _with_appended_tag(tags: object, tag: str) -> object:
    listed: Final = as_object_list(tags)
    if listed is not None:
        return [*listed, tag]
    appendable: Final = require_attributes(tags, _AppendsTag, "append")
    appendable.append(tag)
    return appendable


def _params_with_tag(params: object, tag: str) -> object:
    if not json_contains(params, "tags"):
        return _with_tags(params, [tag])
    current_tags: Final = subscript(params, "tags")
    if json_contains(current_tags, tag):
        return params
    return _with_tags(params, _with_appended_tag(current_tags, tag))


async def _deployment_model_ids(models: Sequence[str], llm_router: "Router") -> tuple[str, ...]:
    deployments_by_model: Final = [await get_deployments_by_model(model, llm_router) for model in models]
    return tuple(
        dict.fromkeys(
            deployment.model_info.id
            for deployment in chain.from_iterable(deployments_by_model)
            if deployment.model_info.id is not None
        )
    )


async def _require_models_in_database(prisma_client: "PrismaClient", model_ids: Sequence[str]) -> None:
    if not model_ids:
        return
    stored: Final = await find_many_in(ModelRepository(prisma_client).writer_table, "model_id", model_ids)
    stored_ids: Final = frozenset(model.model_id for model in stored)
    missing: Final = next((model_id for model_id in model_ids if model_id not in stored_ids), None)
    if missing is not None:
        raise HTTPException(status_code=404, detail=f"Model {missing} not found in database")


async def _add_tag_to_model(transaction: _NewTagTx, model_id: str, tag: str) -> None:
    db_model: Final = await transaction.litellm_proxymodeltable.find_unique(where={"model_id": model_id})
    if db_model is None:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found in database")

    tagged_params: Final = _params_with_tag(_decoded_litellm_params(db_model.litellm_params), tag)
    await transaction.litellm_proxymodeltable.update(
        where={"model_id": model_id},
        data={"litellm_params": json.dumps(tagged_params)},
    )


@router.post(
    "/tag/update",
    tags=["tag management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_tag(
    tag: TagUpdateRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update an existing tag.

    Parameters:
    - name: str - The name of the tag to update
    - spend: Optional[float] - Updated spend for the tag
    - description: Optional[str] - Updated description
    - models: List[str] - Updated list of allowed LLM models
    - budget_id: Optional[str] - The id for a budget to associate with the tag

    ### BUDGET UPDATE PARAMS ###
    - max_budget: Optional[float] - Max budget for tag
    - tpm_limit: Optional[int] - Max tpm limit for tag
    - rpm_limit: Optional[int] - Max rpm limit for tag
    - max_parallel_requests: Optional[int] - Max parallel requests for tag
    - soft_budget: Optional[float] - Get a slack alert when this soft budget is reached
    - model_max_budget: Optional[dict] - Max budget for a specific model
    - budget_duration: Optional[str] - Frequency of resetting tag budget
    """
    from litellm.proxy.proxy_server import prisma_client, set_spend_counter_with_floor_and_broadcast

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    validate_finite_spend(tag.spend)
    validate_budget_duration(tag.budget_duration)

    try:
        # Check if tag exists
        existing_tag: Final = await _table(TagRepository(prisma_client)).find_unique(where={"tag_name": tag.name})
        if existing_tag is None:
            raise HTTPException(status_code=404, detail=f"Tag {tag.name} not found")

        from litellm.proxy.proxy_server import litellm_proxy_admin_name

        # Handle budget updates using common helper
        budget_id: Final = await handle_budget_for_entity(
            data=tag,
            existing_budget_id=existing_tag.budget_id,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            litellm_proxy_admin_name=litellm_proxy_admin_name,
            cleared_budget_fields=frozenset(field for field in tag.model_fields_set if getattr(tag, field) is None),
        )

        models: Final = (tag.models or []) if "models" in tag.model_fields_set else (existing_tag.models or [])
        model_info: Final = await _get_model_names(prisma_client, models)

        update_data: Final = {
            **({"description": tag.description} if "description" in tag.model_fields_set else {}),
            **({"models": models, "model_info": json.dumps(model_info)} if "models" in tag.model_fields_set else {}),
            **({"spend": tag.spend} if tag.spend is not None else {}),
            **({"budget_id": budget_id} if budget_id != existing_tag.budget_id else {}),
        }

        # Update tag in database
        updated_tag_record: Final = await _table(TagRepository(prisma_client)).update(
            where={"tag_name": tag.name},
            data=update_data,
        )

        await _evict_tag_cache_keys((AuthObject.tag(tag.name).key,))

        if tag.spend is not None:
            await set_spend_counter_with_floor_and_broadcast(counter_key=f"spend:tag:{tag.name}", value=tag.spend)

        # Build response
        tag_config: Final = TagConfig(
            name=updated_tag_record.tag_name,
            description=updated_tag_record.description,
            models=updated_tag_record.models,
            model_info=model_info,
            created_at=updated_tag_record.created_at.isoformat(),
            updated_at=updated_tag_record.updated_at.isoformat(),
            created_by=updated_tag_record.created_by,
        )

        return {
            "message": f"Tag {tag.name} updated successfully",
            "tag": tag_config,
        }
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error updating tag: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/tag/info",
    tags=["tag management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def info_tag(
    data: TagInfoRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get information about specific tags.

    Parameters:
    - names: List[str] - List of tag names to get information for
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    try:
        # Query tags from database with budget info
        tag_records: Final = await _table(TagRepository(prisma_client)).find_many(
            where={"tag_name": {"in": data.names}},
            include={"litellm_budget_table": True},
        )

        # Check if any requested tags don't exist
        found_tag_names: Final = {tag.tag_name for tag in tag_records}
        missing_tags: Final = [name for name in data.names if name not in found_tag_names]
        if missing_tags:
            raise HTTPException(status_code=404, detail=f"Tags not found: {missing_tags}")

        # Build response
        requested_tags: Final[dict[str, Mapping[str, object]]] = {}
        for tag_record in tag_records:
            # Parse model_info from JSON
            model_info: object = {}
            if tag_record.model_info:
                if isinstance(tag_record.model_info, str):
                    model_info = _DECODED_JSON.validate_python(json.loads(tag_record.model_info))
                else:
                    model_info = tag_record.model_info

            tag_dict = {
                "name": tag_record.tag_name,
                "description": tag_record.description,
                "models": tag_record.models,
                "model_info": model_info,
                "created_at": tag_record.created_at.isoformat(),
                "updated_at": tag_record.updated_at.isoformat(),
                "created_by": tag_record.created_by,
            }
            if user_api_key_has_admin_view(user_api_key_dict):
                tag_dict["spend"] = tag_record.spend

            # Add budget info if available
            if hasattr(tag_record, "litellm_budget_table") and tag_record.litellm_budget_table:
                tag_dict["litellm_budget_table"] = tag_record.litellm_budget_table

            requested_tags[tag_record.tag_name] = tag_dict

        return requested_tags
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _validate_tag_list_date_range(start_date: str | None, end_date: str | None) -> None:
    """Require both dates together, and enforce YYYY-MM-DD format with start <= end."""
    if (start_date is None) != (end_date is None):
        raise HTTPException(
            status_code=400,
            detail="start_date and end_date must be provided together",
        )
    if start_date is None:
        return
    try:
        start: Final = datetime.strptime(start_date, "%Y-%m-%d")
        end: Final = datetime.strptime(end_date, "%Y-%m-%d")
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format, expected YYYY-MM-DD: {e}",
        )
    if start > end:
        raise HTTPException(
            status_code=400,
            detail="start_date must be on or before end_date",
        )


_STORED_TAGS_USED_BY_KEYS: Final = (
    'SELECT t.tag_name FROM "LiteLLM_TagTable" t WHERE EXISTS ('
    'SELECT 1 FROM "LiteLLM_DailyTagSpend" d WHERE d.tag = t.tag_name AND d.api_key = ANY($1::text[]) '
    "AND ($2::text IS NULL OR d.date >= $2) AND ($3::text IS NULL OR d.date <= $3)) "
    'ORDER BY t.tag_name COLLATE "C"'
)


async def _stored_tags_used_by_keys(
    prisma_client: "PrismaClient", api_keys: Sequence[str], start_date: str | None, end_date: str | None
) -> "Sequence[_TagRecord]":
    from litellm.proxy.utils import query_raw_rows

    dated: Final = start_date is not None and end_date is not None
    used_rows: Final = await query_raw_rows(
        prisma_client.db,
        _STORED_TAGS_USED_BY_KEYS,
        list(api_keys),
        start_date if dated else None,
        end_date if dated else None,
    )
    used_names: Final = [str(row["tag_name"]) for row in used_rows]
    tag_table: Final = _table(TagRepository(prisma_client))
    pages: Final = [
        await tag_table.find_many(
            # bounded-ok: one slice of at most IN_LIST_CHUNK_SIZE stored tag names
            where={"tag_name": {"in": used_names[start : start + IN_LIST_CHUNK_SIZE]}},
            include={"litellm_budget_table": True},
        )
        for start in range(0, len(used_names), IN_LIST_CHUNK_SIZE)
    ]
    return tuple(chain.from_iterable(pages))


@router.get(
    "/tag/list",
    tags=["tag management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def list_tags(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    start_date: str | None = Query(
        None,
        description=(
            "Optional start date (YYYY-MM-DD). When provided together with "
            "end_date, dynamic tags are limited to those active in the window. "
            "Stored tags are always returned."
        ),
    ),
    end_date: str | None = Query(
        None,
        description="Optional end date (YYYY-MM-DD). Must be given with start_date.",
    ),
    limit: int | None = Query(
        None,
        description="Number of dynamic tags to return, highest spend first. Omit to return every dynamic tag. "
        "Stored tags are always returned.",
        ge=1,
        le=constants.USAGE_TOP_TAGS_MAX,
    ),
):
    """
    List the available tags with their budget information.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    _validate_tag_list_date_range(start_date, end_date)

    try:
        tag_scope: Final = await _get_tag_list_scope(
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
        )

        ## QUERY DYNAMIC TAGS ##
        # Use group_by instead of find_many(distinct=["tag"]).
        # Prisma's distinct fetches all columns for all rows and deduplicates
        # in application code, which is extremely slow on large tables.
        # See: https://www.prisma.io/docs/orm/prisma-client/queries/aggregation-grouping-summarizing#distinct-under-the-hood
        dynamic_tag_where: dict[str, object] = {"tag": {"not": None}}
        if tag_scope:
            dynamic_tag_where = {**dynamic_tag_where, **tag_scope}
        if start_date is not None and end_date is not None:
            dynamic_tag_where["date"] = {"gte": start_date, "lte": end_date}

        dynamic_tag_rows: Final = await _table(DailyTagSpendRepository(prisma_client)).group_by(
            by=["tag"],
            where=dynamic_tag_where,
            min={"created_at": True},
            max={"updated_at": True},
            order=None
            if limit is None
            else [{"_sum": {"spend": "desc"}}, {"_sum": {"api_requests": "desc"}}, {"tag": "asc"}],
            take=limit,
        )

        ## QUERY STORED TAGS ##
        tag_records: Final = (
            await _table(TagRepository(prisma_client)).find_many(include={"litellm_budget_table": True})
            if tag_scope is None
            else await _stored_tags_used_by_keys(prisma_client, tag_scope["api_key"]["in"], start_date, end_date)
        )

        stored_tag_names: Final[set[str]] = set()
        list_of_tags: Final[list[Mapping[str, object]]] = []
        for tag_record in tag_records:
            stored_tag_names.add(tag_record.tag_name)
            # Parse model_info from JSON
            model_info: object = {}
            if tag_record.model_info:
                if isinstance(tag_record.model_info, str):
                    model_info = _DECODED_JSON.validate_python(json.loads(tag_record.model_info))
                else:
                    model_info = tag_record.model_info

            tag_dict = {
                "name": tag_record.tag_name,
                "description": tag_record.description,
                "models": tag_record.models,
                "model_info": model_info,
                "created_at": tag_record.created_at.isoformat(),
                "updated_at": tag_record.updated_at.isoformat(),
                "created_by": tag_record.created_by,
            }
            if user_api_key_has_admin_view(user_api_key_dict):
                tag_dict["spend"] = tag_record.spend

            # Add budget info if available
            if hasattr(tag_record, "litellm_budget_table") and tag_record.litellm_budget_table:
                tag_dict["litellm_budget_table"] = tag_record.litellm_budget_table

            list_of_tags.append(tag_dict)

        dynamic_tag_config: Final = [
            {
                "name": row["tag"],
                "description": "This is just a spend tag that was passed dynamically in a request. It does not control any LLM models.",
                "models": None,
                "created_at": row["_min"]["created_at"],
                "updated_at": row["_max"]["updated_at"],
            }
            for row in dynamic_tag_rows
            if row["tag"] not in stored_tag_names
        ]

        return list_of_tags + dynamic_tag_config
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/tag/delete",
    tags=["tag management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def delete_tag(
    data: TagDeleteRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Delete a tag.

    Parameters:
    - name: str - The name of the tag to delete
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    try:
        # Check if tag exists
        existing_tag: Final = await _table(TagRepository(prisma_client)).find_unique(where={"tag_name": data.name})
        if existing_tag is None:
            raise HTTPException(status_code=404, detail=f"Tag {data.name} not found")

        # Delete tag from database
        await _table(TagRepository(prisma_client)).delete(where={"tag_name": data.name})

        await _evict_tag_cache_keys((AuthObject.tag(data.name).key, AuthObject.tag_registry().key))

        return {"message": f"Tag {data.name} deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/tag/daily/activity",
    response_model=SpendAnalyticsPaginatedResponse,
    tags=["tag management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_tag_daily_activity(
    tags: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    page: int = 1,
    page_size: int = 10,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get daily activity for specific tags or all tags.

    Args:
        tags (Optional[str]): Comma-separated list of tags to filter by. If not provided, returns data for all tags.
        start_date (Optional[str]): Start date for the activity period (YYYY-MM-DD).
        end_date (Optional[str]): End date for the activity period (YYYY-MM-DD).
        model (Optional[str]): Filter by model name.
        api_key (Optional[str]): Filter by API key.
        page (int): Page number for pagination.
        page_size (int): Number of items per page.

    Returns:
        SpendAnalyticsPaginatedResponse: Paginated response containing daily activity data.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    # Convert comma-separated tags string to list if provided
    tag_list: Final = tags.split(",") if tags else None
    scoped_api_key_filter: Final = await get_tag_daily_activity_api_key_filter(
        prisma_client=prisma_client,
        user_api_key_dict=user_api_key_dict,
        requested_api_key=api_key,
    )
    if scoped_api_key_filter == []:
        return SpendAnalyticsPaginatedResponse(results=[])

    return await get_daily_activity(
        prisma_client=prisma_client,
        table_name="litellm_dailytagspend",
        entity_id_field="tag",
        entity_id=tag_list,
        entity_metadata_field=None,
        start_date=start_date,
        end_date=end_date,
        model=model,
        api_key=scoped_api_key_filter,
        page=page,
        page_size=page_size,
        # metadata_metrics_func=None because litellm_dailytagspend rows are
        # pre-aggregated per (date, tag, model, …) and have no request_id.
        # Deduplication across tags is therefore not possible at this level —
        # a request tagged with N tags contributes its spend to N separate rows,
        # so passing compute_tag_metadata_totals would double-count spend when
        # multiple tags are present.  The panel is primarily used to inspect
        # individual tags, making this trade-off acceptable.
        metadata_metrics_func=None,
    )
