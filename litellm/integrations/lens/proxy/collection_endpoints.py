import json
from typing import Annotated, Final, Literal, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, StrictBool, TypeAdapter

import litellm
from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.integrations.lens.collection import (
    MAX_RULES,
    CollectionDecision,
    CollectionMode,
    CollectionSettings,
    CollectionState,
    DecisionSource,
    Scope,
    Subject,
    Writer,
    capture_locked,
    collection_state,
    decide,
    lens_callback_settings,
    read_settings,
    save_rule,
    save_settings,
)
from litellm.integrations.lens.sdk_callback import LensLogger
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.mcp_server.ui_session_utils import is_ui_session_credential
from litellm.repositories.user_repository import UserRepository
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

router: Final = APIRouter(prefix="/lens/collection", tags=["Lens collection"])

ShownSource: TypeAlias = DecisionSource | Literal["excluded", "optedOut", "unconfigured"]


class GatewayCollection(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: CollectionMode | None
    message_content: bool
    content_locked: bool


class ModeChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: CollectionMode


class ContentChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: StrictBool


class RuleChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: StrictBool | None


class EffectiveCollection(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool
    source: ShownSource


class EntityRule(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Scope
    id: str
    name: str
    setting: bool | None
    effective: EffectiveCollection


class _Entity(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope: Scope
    id: str
    name: str | None
    found: bool
    user_id: str | None
    team_id: str | None
    organization_id: str | None
    key_off: bool
    team_off: bool

    def subject(self) -> Subject:
        return Subject(
            key=self.id if self.scope == "key" else None,
            user=self.user_id,
            team=self.team_id,
            organization=self.organization_id,
            key_off=self.key_off,
            team_off=self.team_off,
        )


_ENTITIES: Final = TypeAdapter(tuple[_Entity, ...])
_DESCRIBE: Final = """SELECT r.scope, r.id,
CASE r.scope WHEN 'key' THEN COALESCE(k.key_alias, k.key_name) WHEN 'team' THEN t.team_alias
     WHEN 'user' THEN COALESCE(u.user_email, u.user_alias) ELSE o.organization_alias END AS name,
CASE r.scope WHEN 'key' THEN k.token IS NOT NULL WHEN 'team' THEN t.team_id IS NOT NULL
     WHEN 'user' THEN u.user_id IS NOT NULL ELSE o.organization_id IS NOT NULL END AS found,
CASE r.scope WHEN 'key' THEN k.user_id WHEN 'user' THEN r.id END AS user_id,
CASE r.scope WHEN 'key' THEN k.team_id WHEN 'team' THEN r.id END AS team_id,
CASE r.scope WHEN 'organization' THEN r.id ELSE COALESCE(k.organization_id, t.organization_id) END AS organization_id,
COALESCE(k.metadata->'lens_enabled' = 'false'::jsonb, false) AS key_off,
COALESCE(t.metadata->'lens_enabled' = 'false'::jsonb, false) AS team_off
FROM {source} r
LEFT JOIN "LiteLLM_VerificationToken" k ON r.scope = 'key' AND k.token = r.id
LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = CASE r.scope WHEN 'team' THEN r.id WHEN 'key' THEN k.team_id END
LEFT JOIN "LiteLLM_UserTable" u ON r.scope = 'user' AND u.user_id = r.id
LEFT JOIN "LiteLLM_OrganizationTable" o ON r.scope = 'organization' AND o.organization_id = r.id
ORDER BY r.scope, name NULLS LAST, r.id"""
_NAMED: Final = _DESCRIBE.format(source="jsonb_to_recordset($1::jsonb) AS r(scope text, id text)")
_OWN_KEYS: Final = _DESCRIBE.format(
    source="""(SELECT 'key'::text AS scope, token AS id FROM "LiteLLM_VerificationToken"
WHERE user_id = $1 AND team_id IS DISTINCT FROM $2 ORDER BY token LIMIT $3 OFFSET $4)"""
)


def _admin(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> None:
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(403, "Gateway administrator access required.")


def _dashboard_owner(auth: UserAPIKeyAuth) -> str:
    if not auth.user_id or not is_ui_session_credential(auth):
        raise HTTPException(401, "A dashboard session is required.")
    return auth.user_id


def _state() -> CollectionState:
    state: Final = collection_state()
    if state is None:
        raise HTTPException(409, "Connect this gateway to Lens to manage collection.")
    return state


def _status(stored: CollectionSettings) -> GatewayCollection:
    locked: Final = capture_locked()
    return GatewayCollection(
        mode=stored.mode, message_content=stored.message_content is True and not locked, content_locked=locked
    )


def _saved(stored: CollectionSettings, state: CollectionState) -> GatewayCollection:
    state.apply(stored)
    return _status(stored)


def _callback_captures_messages() -> bool:
    """Whether a lens callback this deployment already configured sends message text, so turning collection on here
    keeps what its traces carry."""
    configured: Final = any(
        callback == "lens" or (isinstance(callback, LensLogger) and not callback.sends_as_gateway)
        for callback in litellm.callbacks
    )
    return configured and lens_callback_settings().get("message_logging") is not False


def _effective(settings: CollectionSettings, entity: _Entity) -> EffectiveCollection:
    if settings.mode is None:
        return EffectiveCollection(enabled=not (entity.key_off or entity.team_off), source="unconfigured")
    decision: Final[CollectionDecision] = decide(settings, entity.subject())
    return EffectiveCollection(enabled=decision.enabled, source=decision.source)


def _rule(settings: CollectionSettings, entity: _Entity) -> EntityRule:
    return EntityRule(
        kind=entity.scope,
        id=entity.id,
        name=entity.name or entity.id,
        setting=settings.rule(entity.scope, entity.id),
        effective=_effective(settings, entity),
    )


async def _described(writer: Writer, names: tuple[tuple[str, str], ...]) -> tuple[_Entity, ...]:
    if not names:
        return ()
    wanted: Final = json.dumps([{"scope": scope, "id": entity_id} for scope, entity_id in names])
    return _ENTITIES.validate_python(await writer.query_raw(_NAMED, wanted))


@router.get("", dependencies=[Depends(_admin)])
async def read_collection() -> GatewayCollection:
    """The gateway's Lens collection default and whether message text is captured."""
    return _status(await read_settings(_state().writer))


@router.put("", dependencies=[Depends(_admin)])
async def set_collection(change: ModeChange) -> GatewayCollection:
    """Choose who is collected by default: everyone, only the scopes with a rule turned on, or nobody."""
    state: Final = _state()
    stored: Final = await read_settings(state.writer)
    first: Final = stored.mode is None and stored.message_content is None
    saved: Final = await save_settings(
        state.writer,
        CollectionSettings(mode=change.mode, message_content=_callback_captures_messages())
        if first
        else CollectionSettings(mode=change.mode),
    )
    return _saved(saved, state)


@router.put("/content", dependencies=[Depends(_admin)])
async def set_message_content(change: ContentChange) -> GatewayCollection:
    """Turn the capture of prompts and responses on or off for everything the gateway collects."""
    state: Final = _state()
    if capture_locked():
        raise HTTPException(409, "Message capture is managed by the deployment configuration.")
    if (await read_settings(state.writer)).mode is None:
        raise HTTPException(409, "Choose a gateway default before changing message capture.")
    return _saved(await save_settings(state.writer, CollectionSettings(message_content=change.enabled)), state)


@router.get("/rules")
async def collection_rules(
    auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    kind: Scope | None = None,
    entity_id: Annotated[str | None, Query(max_length=512)] = None,
    offset: Annotated[int, Query(ge=0, le=10_000)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> tuple[EntityRule, ...]:
    """An administrator sees every saved rule, or one key, user, team, or organization by id. Anyone else sees their
    own virtual keys."""
    state: Final = _state()
    settings: Final = await read_settings(state.writer)
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        if kind != "key" or entity_id is not None:
            raise HTTPException(403, "Only your own virtual keys are available.")
        own: Final = await state.writer.query_raw(
            _OWN_KEYS, _dashboard_owner(auth), UI_SESSION_TOKEN_TEAM_ID, limit, offset
        )
        return tuple(_rule(settings, entity) for entity in _ENTITIES.validate_python(own))
    names: Final = (
        ((kind, entity_id),)
        if kind is not None and entity_id is not None
        else tuple((scope, name) for scope, _, name in (key.partition(":") for key in settings.rules))
    )
    return tuple(
        _rule(settings, entity)
        for entity in await _described(state.writer, names)
        if kind is None or entity.scope == kind
    )


@router.put("/rules/{kind}/{entity_id:path}", dependencies=[Depends(_admin)])
async def set_collection_rule(kind: Scope, entity_id: str, change: RuleChange) -> EntityRule:
    """Turn collection on or off for one key, user, team, or organization. A null value removes the rule."""
    state: Final = _state()
    if (await read_settings(state.writer)).mode is None:
        raise HTTPException(409, "Choose a gateway default before adding rules.")
    described: Final = await _described(state.writer, ((kind, entity_id),))
    if change.enabled is not None and not described[0].found:
        raise HTTPException(404, "This key, user, team, or organization does not exist.")
    saved: Final = await save_rule(state.writer, kind, entity_id, change.enabled)
    if saved is None:
        raise HTTPException(409, f"A gateway holds at most {MAX_RULES} collection rules. Remove one first.")
    state.apply(saved)
    return _rule(saved, described[0])


@router.get("/me")
async def my_collection(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> EffectiveCollection:
    """Whether the signed-in dashboard user's own requests are collected, and which setting decides it."""
    from litellm.proxy.proxy_server import prisma_client

    owner: Final = _dashboard_owner(auth)
    state: Final = _state()
    privacy: Final = (
        await UserRepository(prisma_client, use_writer=True).lens_privacy(owner) if prisma_client is not None else None
    )
    if privacy is not None and privacy.excluded:
        return EffectiveCollection(enabled=False, source="excluded")
    if privacy is not None and privacy.opted_out:
        return EffectiveCollection(enabled=False, source="optedOut")
    settings: Final = await read_settings(state.writer)
    if settings.mode is None:
        return EffectiveCollection(enabled=True, source="unconfigured")
    decision: Final = decide(settings, Subject(user=owner))
    return EffectiveCollection(enabled=decision.enabled, source=decision.source)
