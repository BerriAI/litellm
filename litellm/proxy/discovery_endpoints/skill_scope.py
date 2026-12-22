from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.models.plugin_upload import PluginSnapshot
from litellm.proxy._types import UI_TEAM_ID, UserAPIKeyAuth
from litellm.proxy.auth.auth_exception_handler import DB_UNAVAILABLE_FALLBACK_USER_ID
from litellm.proxy.common_utils.resource_ownership import is_proxy_admin
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET
from litellm.proxy.management.teams.authz import is_team_admin, is_team_member

if TYPE_CHECKING:
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.utils import PrismaClient

SkillScope: TypeAlias = Literal["personal", "team", "org"]

_SCOPE_KEY: Final = "_litellm_scope"


@dataclass(frozen=True, slots=True)
class SkillScopeRecord:
    scope: SkillScope
    owner_user_id: str | None = None
    owner_team_id: str | None = None


@dataclass(frozen=True, slots=True)
class SkillScopeTarget:
    scope: SkillScope
    enabled: bool
    immediate_publish: bool
    owner_user_id: str | None = None
    owner_team_id: str | None = None


@dataclass(frozen=True, slots=True)
class SkillScopeError:
    status: int
    message: str


_SCOPE_RECORD: Final = TypeAdapter(SkillScopeRecord)
_STR_TUPLE: Final = TypeAdapter(tuple[str, ...])
_MANIFEST_ADAPTER: Final = TypeAdapter(dict[str, object])


class _AsyncDeleteCache(Protocol):
    async def async_delete_cache(self, key: str) -> object: ...


def read_skill_scope_record(manifest: Mapping[str, object] | None) -> SkillScopeRecord | None:
    if manifest is None:
        return None
    raw: Final = manifest.get(_SCOPE_KEY)
    if raw is None:
        return None
    try:
        return _SCOPE_RECORD.validate_python(raw)
    except ValidationError:
        return None


def read_skill_scope(manifest: Mapping[str, object] | None, *, enabled: bool) -> SkillScope | None:
    record: Final = read_skill_scope_record(manifest)
    if record is None:
        return None
    if enabled and record.scope == "org":
        return "org"
    return record.scope


def scope_enabled_from_manifest(manifest: Mapping[str, object] | None) -> bool | None:
    record: Final = read_skill_scope_record(manifest)
    if record is None:
        return None
    return record.scope == "org"


def stamp_scope_manifest(manifest: Mapping[str, object], target: SkillScopeTarget) -> Mapping[str, object]:
    payload: Final[Mapping[str, object]] = {
        "scope": target.scope,
        **({"owner_user_id": target.owner_user_id} if target.owner_user_id is not None else {}),
        **({"owner_team_id": target.owner_team_id} if target.owner_team_id is not None else {}),
    }
    return {**manifest, _SCOPE_KEY: payload}


def _parse_skill_names(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    try:
        return _STR_TUPLE.validate_python(raw)
    except ValidationError:
        return ()


def _has_real_user_id(caller: UserAPIKeyAuth) -> bool:
    return bool(caller.user_id and caller.user_id != DB_UNAVAILABLE_FALLBACK_USER_ID)


class SkillScopeManager:
    """Resolves personal/team/org skill publish scope and applies private visibility grants."""

    async def resolve(
        self,
        scope: SkillScope | None,
        caller: UserAPIKeyAuth,
        *,
        team_id: str | None = None,
        existing: PluginSnapshot | None = None,
    ) -> SkillScopeTarget | SkillScopeError:
        effective_scope: Final[SkillScope] = self._effective_scope(scope, existing)
        if effective_scope == "personal":
            return self._resolve_personal(caller, existing)
        if effective_scope == "team":
            return await self._resolve_team(caller, team_id, existing)
        return self._resolve_org(caller, existing=existing, explicit_scope=scope is not None)

    def _effective_scope(self, scope: SkillScope | None, existing: PluginSnapshot | None) -> SkillScope:
        if scope is not None:
            return scope
        if existing is not None:
            existing_scope: Final = read_skill_scope(existing.manifest, enabled=existing.enabled)
            if existing_scope is not None:
                return existing_scope
        return "org"

    def _resolve_personal(
        self, caller: UserAPIKeyAuth, existing: PluginSnapshot | None
    ) -> SkillScopeTarget | SkillScopeError:
        if not _has_real_user_id(caller) or caller.user_id is None:
            return SkillScopeError(403, "Personal skills require a user identity.")
        if existing is not None and not is_proxy_admin(caller):
            record: Final = read_skill_scope_record(existing.manifest)
            is_owner: Final = (
                not existing.enabled
                and record is not None
                and record.scope == "personal"
                and record.owner_user_id == caller.user_id
            )
            if not is_owner:
                return SkillScopeError(403, "You can only update your own personal skills directly.")
        return SkillScopeTarget(
            scope="personal",
            enabled=False,
            immediate_publish=True,
            owner_user_id=caller.user_id,
        )

    async def _resolve_team(
        self, caller: UserAPIKeyAuth, requested_team_id: str | None, existing: PluginSnapshot | None
    ) -> SkillScopeTarget | SkillScopeError:
        existing_record: Final = read_skill_scope_record(existing.manifest) if existing is not None else None
        target_team_id: Final = (
            requested_team_id
            or (existing_record.owner_team_id if existing_record and existing_record.scope == "team" else None)
            or (caller.team_id if caller.team_id and caller.team_id != UI_TEAM_ID else None)
        )
        if not target_team_id:
            return SkillScopeError(400, "Team scope requires a team_id.")
        if is_proxy_admin(caller):
            return SkillScopeTarget(
                scope="team",
                enabled=False,
                immediate_publish=True,
                owner_team_id=target_team_id,
            )
        team_obj: Final = await self._load_team(caller, target_team_id)
        if team_obj is None:
            return SkillScopeError(404, f"Team '{target_team_id}' not found.")
        if is_team_admin(caller, team_obj):
            can_publish: Final = existing is None or (
                not existing.enabled
                and existing_record is not None
                and existing_record.scope == "team"
                and existing_record.owner_team_id == target_team_id
            )
            return SkillScopeTarget(
                scope="team",
                enabled=False,
                immediate_publish=can_publish,
                owner_team_id=target_team_id,
            )
        if is_team_member(caller, team_obj):
            return SkillScopeTarget(
                scope="team",
                enabled=False,
                immediate_publish=False,
                owner_team_id=target_team_id,
            )
        return SkillScopeError(403, "You must belong to the target team to publish a team skill.")

    def _resolve_org(
        self, caller: UserAPIKeyAuth, *, existing: PluginSnapshot | None = None, explicit_scope: bool = True
    ) -> SkillScopeTarget:
        enabled: Final[bool] = existing.enabled if (not explicit_scope and existing is not None) else True
        return SkillScopeTarget(
            scope="org",
            enabled=enabled,
            immediate_publish=is_proxy_admin(caller),
        )

    async def _load_team(self, caller: UserAPIKeyAuth, team_id: str) -> LiteLLM_TeamTable | None:
        from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_team_object
        from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

        if prisma_client is None:
            return None
        try:
            team_obj: Final = await get_team_object(
                team_id=team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=caller.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=True,
            )
        except TeamNotFoundError:
            return None
        return None if team_obj.blocked else team_obj

    async def apply_grant(self, skill_name: str, target: SkillScopeTarget) -> None:
        if target.scope == "personal" and target.owner_user_id is not None:
            await self._grant_user_skill(target.owner_user_id, skill_name)
        elif target.scope == "team" and target.owner_team_id is not None:
            await self._grant_team_skill(target.owner_team_id, skill_name)

    async def reconcile_grant(
        self,
        skill_name: str,
        target: SkillScopeTarget,
        *,
        previous_manifest: Mapping[str, object] | None = None,
    ) -> None:
        await self._revoke_stale_grant(
            skill_name,
            previous_manifest,
            new_scope=target.scope,
            new_user_id=target.owner_user_id,
            new_team_id=target.owner_team_id,
        )
        await self.apply_grant(skill_name, target)

    async def apply_grant_from_manifest(
        self,
        skill_name: str,
        manifest: Mapping[str, object] | None,
        *,
        previous_manifest: Mapping[str, object] | None = None,
    ) -> None:
        record: Final = read_skill_scope_record(manifest)
        new_scope: Final[SkillScope | None] = None if record is None else record.scope
        await self._revoke_stale_grant(
            skill_name,
            previous_manifest,
            new_scope=new_scope,
            new_user_id=None if record is None else record.owner_user_id,
            new_team_id=None if record is None else record.owner_team_id,
        )
        if record is None or record.scope == "org":
            return
        await self.apply_grant(
            skill_name,
            SkillScopeTarget(
                scope=record.scope,
                enabled=False,
                immediate_publish=True,
                owner_user_id=record.owner_user_id,
                owner_team_id=record.owner_team_id,
            ),
        )

    async def load_plugin_manifest(self, skill_name: str) -> Mapping[str, object] | None:
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            return None
        row: Final = await prisma_client.db.litellm_claudecodeplugintable.find_unique(where={"name": skill_name})
        if row is None or not isinstance(row.manifest_json, str) or not row.manifest_json:
            return None
        try:
            return _MANIFEST_ADAPTER.validate_json(row.manifest_json)
        except ValidationError:
            return None

    async def _revoke_stale_grant(
        self,
        skill_name: str,
        previous_manifest: Mapping[str, object] | None,
        *,
        new_scope: SkillScope | None,
        new_user_id: str | None,
        new_team_id: str | None,
    ) -> None:
        previous: Final = read_skill_scope_record(previous_manifest)
        if previous is None:
            return
        if (
            previous.scope == "personal"
            and previous.owner_user_id is not None
            and not (new_scope == "personal" and new_user_id == previous.owner_user_id)
        ):
            await self._revoke_user_skill(previous.owner_user_id, skill_name)
        elif (
            previous.scope == "team"
            and previous.owner_team_id is not None
            and not (new_scope == "team" and new_team_id == previous.owner_team_id)
        ):
            await self._revoke_team_skill(previous.owner_team_id, skill_name)

    async def _revoke_user_skill(self, user_id: str, skill_name: str) -> None:
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if prisma_client is None:
            return
        user_row: Final = await prisma_client.db.litellm_usertable.find_unique(where={"user_id": user_id})
        if user_row is None or user_row.object_permission_id is None:
            return
        if await self._remove_skill_permission(prisma_client, user_row.object_permission_id, skill_name):
            await self._invalidate_cache(user_api_key_cache, user_id, user_row.object_permission_id)

    async def _revoke_team_skill(self, team_id: str, skill_name: str) -> None:
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if prisma_client is None:
            return
        team_row: Final = await prisma_client.db.litellm_teamtable.find_unique(where={"team_id": team_id})
        if team_row is None or team_row.object_permission_id is None:
            return
        if await self._remove_skill_permission(prisma_client, team_row.object_permission_id, skill_name):
            await self._invalidate_cache(user_api_key_cache, f"team_id:{team_id}", team_row.object_permission_id)

    async def _remove_skill_permission(self, prisma_client: PrismaClient, existing_id: str, skill_name: str) -> bool:
        perm: Final = await prisma_client.db.litellm_objectpermissiontable.find_unique(
            where={"object_permission_id": existing_id}
        )
        if perm is None:
            return False
        current: Final = _parse_skill_names(perm.skills)
        if skill_name not in current:
            return False
        await prisma_client.db.litellm_objectpermissiontable.update(
            where={"object_permission_id": existing_id},
            data={"skills": [name for name in current if name != skill_name]},
        )
        return True

    async def _grant_user_skill(self, user_id: str, skill_name: str) -> None:
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if prisma_client is None:
            return
        user_row: Final = await prisma_client.db.litellm_usertable.find_unique(where={"user_id": user_id})
        if user_row is None:
            verbose_proxy_logger.warning("Cannot grant personal skill '%s': user '%s' not found", skill_name, user_id)
            return
        perm_id: Final = await self._upsert_skill_permission(prisma_client, user_row.object_permission_id, skill_name)
        if user_row.object_permission_id != perm_id:
            await prisma_client.db.litellm_usertable.update(
                where={"user_id": user_id},
                data={"object_permission_id": perm_id},
            )
        await self._invalidate_cache(user_api_key_cache, user_id, perm_id)

    async def _grant_team_skill(self, team_id: str, skill_name: str) -> None:
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if prisma_client is None:
            return
        team_row: Final = await prisma_client.db.litellm_teamtable.find_unique(where={"team_id": team_id})
        if team_row is None:
            verbose_proxy_logger.warning("Cannot grant team skill '%s': team '%s' not found", skill_name, team_id)
            return
        perm_id: Final = await self._upsert_skill_permission(prisma_client, team_row.object_permission_id, skill_name)
        if team_row.object_permission_id != perm_id:
            await prisma_client.db.litellm_teamtable.update(
                where={"team_id": team_id},
                data={"object_permission_id": perm_id},
            )
        await self._invalidate_cache(user_api_key_cache, f"team_id:{team_id}", perm_id)

    async def _upsert_skill_permission(
        self, prisma_client: PrismaClient, existing_id: str | None, skill_name: str
    ) -> str:
        if existing_id is not None:
            perm: Final = await prisma_client.db.litellm_objectpermissiontable.find_unique(
                where={"object_permission_id": existing_id}
            )
            if perm is not None:
                current: Final = _parse_skill_names(perm.skills)
                if skill_name not in current:
                    await prisma_client.db.litellm_objectpermissiontable.update(
                        where={"object_permission_id": existing_id},
                        data={"skills": [*current, skill_name]},
                    )
                return existing_id
        new_id: Final = str(uuid.uuid4())
        await prisma_client.db.litellm_objectpermissiontable.create(
            data={"object_permission_id": new_id, "skills": [skill_name]}
        )
        return new_id

    @with_service_target(AUTH_OBJECTS_TARGET)
    async def _invalidate_cache(self, cache: _AsyncDeleteCache | None, entity_key: str, perm_id: str) -> None:
        if cache is None:
            return
        for key in (entity_key, perm_id, f"object_permission:{perm_id}"):
            try:
                await cache.async_delete_cache(key)
            except Exception:  # noqa: BLE001  # cache eviction is best-effort after durable DB write
                verbose_proxy_logger.debug("Best-effort cache eviction failed for key %s", key)


default_skill_scope_manager: Final = SkillScopeManager()
