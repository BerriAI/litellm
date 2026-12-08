from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, StrictBool

from litellm.integrations.lens.collection import (
    CONFIG_NAME,
    CollectionDecision,
    CollectionEntity,
    CollectionMode,
    CollectionSettings,
    GatewayReceipt,
    LensSubject,
    Scope,
    Writer,
    activate_collection,
    collection_decisions,
    find_entities,
    preserve_legacy_batch,
    read_collection_settings,
    update_collection,
    write_rule,
)
from litellm.integrations.lens.gateway_callback import default_gateway_message_content, gateway_content_locked
from litellm.integrations.lens.policy import CollectionState, collection_state
from litellm.integrations.lens.proxy.tracing_endpoints import (
    TraceQueryAccess,
    provide_trace_query_access,
    trace_query_scope,
)
from litellm.integrations.lens.proxy.tracing_runtime import gateway_logger_settings
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.mcp_server.ui_session_utils import is_ui_session_credential
from litellm.proxy.utils import PrismaClient
from litellm.repositories.config_repository import ConfigRepository
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

router: Final = APIRouter(prefix="/lens/collection", tags=["Lens collection"])


class GatewayCollection(BaseModel):
    model_config = ConfigDict(frozen=True)
    mode: CollectionMode | None
    message_content: bool
    content_locked: bool


class ModeChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    mode: CollectionMode


class RuleChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    enabled: StrictBool | None


class EntityRule(CollectionEntity):
    effective: CollectionDecision


def _admin(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> None:
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(403, "Gateway administrator access required.")


def _dashboard_owner(auth: UserAPIKeyAuth) -> str:
    if not auth.user_id or not is_ui_session_credential(auth):
        raise HTTPException(401, "A dashboard session is required.")
    return auth.user_id


def _db() -> PrismaClient:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(503, "Connect the gateway database to manage collection.")
    return prisma_client


@asynccontextmanager
async def _collection_edit(*, activating: bool) -> AsyncGenerator[Writer, None]:
    writer: Final = _db().writer_db
    while True:
        async with writer.tx() as tx:
            if activating and await preserve_legacy_batch(tx):
                continue
            yield tx
            return


def _enforced() -> CollectionState:
    state: Final = collection_state()
    if state is None:
        raise HTTPException(409, "Connect this gateway to Lens to manage collection.")
    return state


def _saved(stored: CollectionSettings, state: CollectionState) -> GatewayCollection:
    state.apply(stored)
    return _status(stored)


def _status(stored: CollectionSettings) -> GatewayCollection:
    settings: Final = gateway_logger_settings()
    locked: Final = gateway_content_locked(settings)
    content: Final = (
        stored.message_content if stored.message_content is not None else default_gateway_message_content(settings)
    )
    return GatewayCollection(
        mode=stored.mode,
        message_content=content and not locked,
        content_locked=locked,
    )


@router.get("", dependencies=[Depends(_admin)])
async def read_collection() -> GatewayCollection:
    entry: Final = await ConfigRepository(_db(), use_writer=True).get_param(CONFIG_NAME)
    settings: Final = CollectionSettings.model_validate(entry.param_value if entry else {})
    return _status(settings)


@router.put("", dependencies=[Depends(_admin)])
async def set_collection(change: ModeChange) -> GatewayCollection:
    state: Final = _enforced()
    async with _collection_edit(activating=True) as tx:
        stored: Final = await update_collection(tx, CollectionSettings(mode=change.mode))
    return _saved(stored, state)


class ContentChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    enabled: StrictBool


@router.put("/content", dependencies=[Depends(_admin)])
async def set_message_content(change: ContentChange) -> GatewayCollection:
    state: Final = _enforced()
    if _status(CollectionSettings()).content_locked:
        raise HTTPException(409, "Message capture is managed by the deployment configuration.")
    writer: Final = _db().writer_db
    if (await read_collection_settings(writer)).mode is None:
        raise HTTPException(409, "Choose a gateway default before changing message capture.")
    return _saved(await update_collection(writer, CollectionSettings(message_content=change.enabled)), state)


@router.get("/rules")
async def collection_rules(
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    query: Annotated[str, Query(max_length=200)] = "",
    rules_only: bool = True,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    kind: Scope | None = None,
    entity_id: Annotated[str | None, Query(max_length=512)] = None,
) -> tuple[EntityRule, ...]:
    admin: Final = auth.user_role == LitellmUserRoles.PROXY_ADMIN
    owner: Final = None if admin else _dashboard_owner(auth)
    if owner is not None and kind != "key":
        raise HTTPException(403, "Only your own virtual keys are available.")
    writer: Final = _db().writer_db
    entities: Final = await find_entities(
        writer,
        query,
        rules_only=rules_only,
        offset=offset,
        limit=limit,
        kind=kind,
        entity_id=entity_id,
        owner_id=owner,
        include_legacy_exclusions=admin and (await read_collection()).mode is None,
    )
    if not entities:
        return ()
    decisions: Final = await collection_decisions(
        writer, tuple(entity.subject() for entity in entities), automatic=True
    )
    return tuple(
        EntityRule(
            kind=e.kind,
            id=e.id,
            name=e.name,
            setting=e.setting,
            user_id=e.user_id,
            team_id=e.team_id,
            org_id=e.org_id,
            effective=decisions[e.subject()],
        )
        for e in entities
    )


@router.put("/rules/{kind}/{entity_id}", dependencies=[Depends(_admin)])
async def set_collection_rule(kind: Scope, entity_id: str, change: RuleChange) -> CollectionEntity:
    state: Final = _enforced()
    writer: Final = _db().writer_db
    async with _collection_edit(activating=change.enabled is not None) as tx:
        if change.enabled is not None:
            await activate_collection(tx, "selected")
        if not await write_rule(tx, kind, entity_id, change.enabled):
            raise HTTPException(404, "This collection scope no longer exists.")
    await state.refresh()
    entities: Final = await find_entities(
        writer, "", rules_only=False, offset=0, limit=1, kind=kind, entity_id=entity_id
    )
    if not entities:
        raise HTTPException(404, "This collection scope no longer exists.")
    return entities[0]


@router.get("/me")
async def my_collection(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> CollectionDecision:
    subject: Final = LensSubject(user_id=_dashboard_owner(auth))
    decisions: Final = await collection_decisions(_db().writer_db, (subject,), automatic=True)
    return decisions[subject]


class LatestGatewayTrace(BaseModel):
    model: str | None = None
    start_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    model_config = ConfigDict(frozen=True)
    trace_id: str | None = None
    trace_ref: str | None = None


@router.get("/latest", dependencies=[Depends(_admin)])
async def latest_gateway_trace(
    access: Annotated[TraceQueryAccess, Depends(provide_trace_query_access)],
) -> LatestGatewayTrace:
    entry: Final = await ConfigRepository(_db(), use_writer=True).get_param(GatewayReceipt.config_name)
    if entry is None:
        return LatestGatewayTrace()
    receipt: Final = GatewayReceipt.model_validate(entry.param_value)
    sql: Final = (
        "SELECT TraceId AS trace_id, hex(SHA256(concat(TeamId, char(0), ApiKeyHash, char(0), TraceId))) AS trace_ref "
        ", SpanAttributes['gen_ai.request.model'] AS model, toUnixTimestamp64Milli(Timestamp) AS start_ms, "
        "toUInt64OrNull(SpanAttributes['gen_ai.usage.input_tokens']) AS input_tokens, "
        "toUInt64OrNull(SpanAttributes['gen_ai.usage.output_tokens']) AS output_tokens "
        "FROM otel_traces WHERE ServiceName = 'litellm-gateway-lens' AND SpanName = 'litellm_request' "
        f"AND SpanId = '{receipt.span_id}' AND Timestamp >= fromUnixTimestamp64Milli({receipt.start_ms}) "
        f"AND Timestamp < fromUnixTimestamp64Milli({receipt.start_ms + 1}) LIMIT 1"
    )
    try:
        result: Final = await access.storage.query_sql(sql, trace_query_scope(access.scope), access.secret)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(503, "Could not check delivery with Lens.") from error
    return LatestGatewayTrace.model_validate(result.data[0] if result.data else {})
