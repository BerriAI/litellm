import json
from typing import Annotated, Final, Literal, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, StrictBool, TypeAdapter

import litellm
from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.integrations.lens.collection import (
    MAX_RULES,
    UNMANAGED,
    CollectionMode,
    CollectionSettings,
    CollectionState,
    DecisionSource,
    RuleScope,
    Scope,
    Subject,
    Writer,
    capture_locked,
    collection_state,
    decide,
    lens_callback_settings,
    message_capture,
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


class MyCollection(EffectiveCollection):
    gateway_default: CollectionMode | None
    can_change_switches: bool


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
    organization_id: str | None
    key_rule: bool | None
    team_rule: bool | None
    excluded: bool
    opted_out: bool

    def subject(self) -> Subject:
        return Subject(
            key_rule=self.key_rule, user=self.user_id, team_rule=self.team_rule, organization=self.organization_id
        )


_ENTITIES: Final = TypeAdapter(tuple[_Entity, ...])
_DESCRIBE: Final = """SELECT r.scope, r.id,
CASE r.scope WHEN 'key' THEN COALESCE(k.key_alias, k.key_name) WHEN 'team' THEN t.team_alias
     WHEN 'user' THEN COALESCE(u.user_email, u.user_alias) ELSE o.organization_alias END AS name,
CASE r.scope WHEN 'key' THEN k.token IS NOT NULL WHEN 'team' THEN t.team_id IS NOT NULL
     WHEN 'user' THEN u.user_id IS NOT NULL ELSE o.organization_id IS NOT NULL END AS found,
CASE r.scope WHEN 'key' THEN k.user_id WHEN 'user' THEN r.id END AS user_id,
CASE r.scope WHEN 'organization' THEN r.id ELSE COALESCE(k.organization_id, t.organization_id) END AS organization_id,
CASE WHEN jsonb_typeof(k.metadata->'lens_enabled') = 'boolean' THEN (k.metadata->>'lens_enabled')::boolean END
     AS key_rule,
CASE WHEN jsonb_typeof(t.metadata->'lens_enabled') = 'boolean' THEN (t.metadata->>'lens_enabled')::boolean END
     AS team_rule,
COALESCE(u.lens_admin_excluded, false) AS excluded, COALESCE(u.lens_self_opted_out, false) AS opted_out
FROM {source} r
LEFT JOIN "LiteLLM_VerificationToken" k ON r.scope = 'key' AND k.token = r.id
LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = CASE r.scope WHEN 'team' THEN r.id WHEN 'key' THEN k.team_id END
LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = CASE r.scope WHEN 'user' THEN r.id WHEN 'key' THEN k.user_id END
LEFT JOIN "LiteLLM_OrganizationTable" o ON r.scope = 'organization' AND o.organization_id = r.id
{narrowed}ORDER BY array_position(ARRAY['organization','team','user','key'], r.scope), name NULLS LAST, r.id"""
_NAMED: Final = _DESCRIBE.format(
    source="(SELECT s.scope, s.id FROM jsonb_to_recordset($1::jsonb) AS s(scope text, id text))", narrowed=""
)
_OWN_KEYS: Final = _DESCRIBE.format(
    source="""(SELECT 'key'::text AS scope, token AS id FROM "LiteLLM_VerificationToken"
WHERE user_id = $1 AND team_id IS DISTINCT FROM $2 ORDER BY token LIMIT $3 OFFSET $4)""",
    narrowed="",
)
_EVERY_SETTING: Final = (
    _DESCRIBE.format(
        source="""(SELECT s.scope, s.id FROM jsonb_to_recordset($1::jsonb) AS s(scope text, id text)
UNION ALL SELECT 'team', team_id FROM "LiteLLM_TeamTable" WHERE jsonb_typeof(metadata->'lens_enabled') = 'boolean'
UNION ALL SELECT 'key', token FROM "LiteLLM_VerificationToken"
WHERE jsonb_typeof(metadata->'lens_enabled') = 'boolean')""",
        narrowed="WHERE $4::text IS NULL OR r.scope = $4\n",
    )
    + " LIMIT $2 OFFSET $3"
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
    """message_content is what Lens receives, including when the deployment's own configuration decides it."""
    return GatewayCollection(
        mode=stored.mode, message_content=message_capture(stored) is not False, content_locked=capture_locked()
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


def _effective(settings: CollectionSettings, subject: Subject) -> EffectiveCollection:
    if settings.mode is None:
        return EffectiveCollection(enabled=decide(UNMANAGED, subject).enabled, source="unconfigured")
    decision: Final = decide(settings, subject)
    return EffectiveCollection(enabled=decision.enabled, source=decision.source)


def _setting(settings: CollectionSettings, entity: _Entity) -> bool | None:
    if entity.scope == "key":
        return entity.key_rule
    if entity.scope == "team":
        return entity.team_rule
    return settings.rule(entity.scope, entity.id)


def _rule(settings: CollectionSettings, entity: _Entity) -> EntityRule:
    """A user who opted out or was excluded is not collected whatever the settings say, and neither are their keys."""
    private: Final = entity.excluded or entity.opted_out
    return EntityRule(
        kind=entity.scope,
        id=entity.id,
        name=entity.name or entity.id,
        setting=_setting(settings, entity),
        effective=EffectiveCollection(enabled=False, source="excluded" if entity.excluded else "optedOut")
        if private
        else _effective(settings, entity.subject()),
    )


async def _described(writer: Writer, scope: Scope, entity_id: str) -> _Entity:
    rows: Final = await writer.query_raw(_NAMED, json.dumps([{"scope": scope, "id": entity_id}]))
    return _ENTITIES.validate_python(rows)[0]


def _saved_rules(settings: CollectionSettings) -> str:
    names: Final = (name.partition(":") for name in settings.rules)
    return json.dumps([{"scope": scope, "id": name} for scope, _, name in names if scope in ("user", "organization")])


@router.get("", dependencies=[Depends(_admin)])
async def read_collection() -> GatewayCollection:
    """The gateway's Lens collection default and whether message text is captured."""
    return _status(await read_settings(_state().writer))


@router.put("", dependencies=[Depends(_admin)])
async def set_collection(change: ModeChange) -> GatewayCollection:
    """Choose who is collected by default: everyone, only the scopes turned on, or nobody."""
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
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> tuple[EntityRule, ...]:
    """An administrator sees every key, team, user, and organization that has its own setting, narrowed to one kind
    when asked, or one of them by kind and id. Anyone else sees their own virtual keys, or one of them by id."""
    state: Final = _state()
    settings: Final = await read_settings(state.writer)
    if kind is not None and entity_id is not None:
        entity: Final = await _described(state.writer, kind, entity_id)
        if auth.user_role != LitellmUserRoles.PROXY_ADMIN and (
            kind != "key" or entity.user_id != _dashboard_owner(auth)
        ):
            raise HTTPException(403, "Only your own virtual keys are available.")
        return (_rule(settings, entity),)
    if auth.user_role == LitellmUserRoles.PROXY_ADMIN:
        every: Final = await state.writer.query_raw(_EVERY_SETTING, _saved_rules(settings), limit, offset, kind)
        return tuple(_rule(settings, row) for row in _ENTITIES.validate_python(every))
    if kind != "key":
        raise HTTPException(403, "Only your own virtual keys are available.")
    own: Final = await state.writer.query_raw(
        _OWN_KEYS, _dashboard_owner(auth), UI_SESSION_TOKEN_TEAM_ID, limit, offset
    )
    return tuple(_rule(settings, row) for row in _ENTITIES.validate_python(own))


@router.put("/rules/{kind}/{entity_id:path}", dependencies=[Depends(_admin)])
async def set_collection_rule(kind: RuleScope, entity_id: str, change: RuleChange) -> EntityRule:
    """Turn collection on or off for one user or organization. A null value removes the rule. A key or team is
    switched with lens_enabled on the key or team itself."""
    state: Final = _state()
    if (await read_settings(state.writer)).mode is None:
        raise HTTPException(409, "Choose a gateway default before adding rules.")
    described: Final = await _described(state.writer, kind, entity_id)
    if change.enabled is not None and not described.found:
        raise HTTPException(404, "This user or organization does not exist.")
    saved: Final = await save_rule(state.writer, kind, entity_id, change.enabled)
    if saved is None:
        raise HTTPException(409, f"A gateway holds at most {MAX_RULES} collection rules. Remove one first.")
    state.apply(saved)
    return _rule(saved, described)


@router.get("/me")
async def my_collection(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> MyCollection:
    """Whether the signed-in dashboard user's own requests are collected, which setting decides it, and whether they
    may change the Lens switch on a key or team. Once a default is saved only an administrator may."""
    from litellm.proxy.proxy_server import prisma_client

    owner: Final = _dashboard_owner(auth)
    state: Final = _state()
    settings: Final = await read_settings(state.writer)
    can_change_switches: Final = auth.user_role == LitellmUserRoles.PROXY_ADMIN or settings.mode is None
    privacy: Final = (
        await UserRepository(prisma_client, use_writer=True).lens_privacy(owner) if prisma_client is not None else None
    )
    mine: Final = (
        EffectiveCollection(enabled=False, source="excluded" if privacy.excluded else "optedOut")
        if privacy is not None and (privacy.excluded or privacy.opted_out)
        else _effective(settings, Subject(user=owner))
    )
    return MyCollection(
        enabled=mine.enabled,
        source=mine.source,
        gateway_default=settings.mode,
        can_change_switches=can_change_switches,
    )
