"""Creator attribution for the spend row a managed-object cost poll writes.

A batch or a background response is billed by a poll job that runs long after the creating
request returned, so the managed object row's creator columns are the only record of which
key, team, organization, user, end user, and tags carry the spend.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
from typing import TYPE_CHECKING, Final, Protocol, TypeGuard, TypeVar, cast

from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.constants import CLI_SESSION_KEY_PREFIX
from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.repositories.project_repository import ProjectRepository
from litellm.repositories.table_repositories import (
    DeletedVerificationTokenRepository,
    DeprecatedVerificationTokenRepository,
)
from litellm.repositories.tag_repository import TagRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import VerificationTokenRepository
from litellm.types.proxy.auth.user_api_key_auth import is_own_jwt_session_key

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import PrismaClient
    from litellm.repositories.prisma_protocols import TableActions


_Row = TypeVar("_Row")


class ManagedObjectRow(Protocol):
    @property
    def created_at(self) -> datetime: ...

    @property
    def updated_at(self) -> datetime: ...

    @property
    def id(self) -> str: ...

    @property
    def unified_object_id(self) -> str: ...

    @property
    def model_object_id(self) -> str: ...

    @property
    def created_by(self) -> str | None: ...

    @property
    def status(self) -> str | None: ...

    @property
    def batch_processed(self) -> bool: ...

    @property
    def file_object(self) -> object: ...

    @property
    def org_id(self) -> str | None: ...

    @property
    def api_key(self) -> str | None: ...

    @property
    def team_id(self) -> str | None: ...

    @property
    def project_id(self) -> str | None: ...

    @property
    def request_tags(self) -> object: ...

    @property
    def end_user_id(self) -> str | None: ...

    @property
    def creator_billing_context(self) -> object: ...


_TAG_LIST_ADAPTER: Final[TypeAdapter[list[object]]] = TypeAdapter(list[object])
_KEY_OWNER_SCOPE_PREFIX: Final = "key:"
_MAX_ROTATION_HOPS: Final = 16


def _string_tags(request_tags: object) -> list[str] | None:
    if not isinstance(request_tags, list):
        return None
    return [tag for tag in _TAG_LIST_ADAPTER.validate_python(request_tags) if isinstance(tag, str)] or None


def _creator_user_id(created_by: str | None) -> str | None:
    if created_by is None or created_by.startswith(_KEY_OWNER_SCOPE_PREFIX):
        return None
    return created_by


def _user_table(prisma_client: PrismaClient) -> TableActions[prisma_models.LiteLLM_UserTable]:
    return UserRepository(prisma_client).table


def _token_table(prisma_client: PrismaClient) -> TableActions[prisma_models.LiteLLM_VerificationToken]:
    return VerificationTokenRepository(prisma_client).table


def _team_table(prisma_client: PrismaClient) -> TableActions[prisma_models.LiteLLM_TeamTable]:
    return TeamRepository(prisma_client).table


def _rotated_token_table(
    prisma_client: PrismaClient,
) -> TableActions[prisma_models.LiteLLM_DeprecatedVerificationToken]:
    return DeprecatedVerificationTokenRepository(prisma_client).table


def _deleted_token_table(prisma_client: PrismaClient) -> TableActions[prisma_models.LiteLLM_DeletedVerificationToken]:
    return DeletedVerificationTokenRepository(prisma_client).table


def _deleted_team_table(prisma_client: PrismaClient) -> TableActions[prisma_models.LiteLLM_DeletedTeamTable]:
    return TeamRepository(prisma_client).deleted_table


def _project_table(prisma_client: PrismaClient) -> TableActions[prisma_models.LiteLLM_ProjectTable]:
    return ProjectRepository(prisma_client).table


@dataclass(frozen=True, slots=True)
class _CreatorRows:
    key: prisma_models.LiteLLM_VerificationToken | None
    team: prisma_models.LiteLLM_TeamTable | None
    user: prisma_models.LiteLLM_UserTable | None
    project_id: str | None
    project: prisma_models.LiteLLM_ProjectTable | None


@dataclass(frozen=True, slots=True)
class ResponseCreator:
    metadata: Mapping[str, object]
    key_metadata: Mapping[str, object]
    team_id: str | None
    team_metadata: Mapping[str, object]
    settings_read: bool = True


_CONTEXT_FIELDS: Final = TypeAdapter(Mapping[str, object])
_CONTEXT_TIME: Final = TypeAdapter(datetime)


def _as_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def creator_billing_context(auth: UserAPIKeyAuth) -> Mapping[str, object] | None:
    request_started_at: Final = auth.customer_hierarchy_started_at
    team_seen_at: Final = max(
        (_as_utc(seen) for seen in (request_started_at, auth.team_created_at) if seen is not None), default=None
    )
    creator_context: Final[Mapping[str, object]] = {
        **({"via_oauth2_introspection": True} if auth.via_oauth2_introspection else {}),
        **({"team_auth_started_at": team_seen_at.isoformat()} if auth.team_id and team_seen_at else {}),
    }
    if auth.customer_hierarchy is None:
        return creator_context or None
    started_at: Final = request_started_at or datetime.now(timezone.utc)
    return {
        **creator_context,
        "hierarchy": auth.customer_hierarchy.model_dump(mode="json"),
        "started_at": started_at.isoformat(),
    }


def _billing_context(job: ManagedObjectRow) -> Mapping[str, object]:
    context: Final = getattr(job, "creator_billing_context", None)
    return _CONTEXT_FIELDS.validate_python(context) if isinstance(context, Mapping) else {}


def creator_used_oauth2_introspection(job: ManagedObjectRow) -> bool:
    return _billing_context(job).get("via_oauth2_introspection") is True


def creator_team_auth_started_at(job: ManagedObjectRow) -> datetime | None:
    value: Final = _billing_context(job).get("team_auth_started_at")
    return _CONTEXT_TIME.validate_python(value) if value is not None else None


def creator_billing_started_at(job: ManagedObjectRow) -> datetime | None:
    value: Final = _billing_context(job).get("started_at")
    return _CONTEXT_TIME.validate_python(value) if value is not None else None


def _customer_metadata(job: ManagedObjectRow) -> Mapping[str, object]:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth

    snapshot: Final = _billing_context(job).get("hierarchy")
    if snapshot is None:
        return {}
    auth: Final = UserAPIKeyAuth(customer_hierarchy=CustomerHierarchyAuth.model_validate(snapshot))
    metadata: Final = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(auth)
    return {
        key: value for key, value in metadata.items() if key.startswith(("user_api_key_customer_", "user_api_key_app_"))
    }


class ManagedObjectCreatorAttribution:
    """Rebuilds the spend-tracking metadata of whoever created a managed object, so the poll
    job's spend row is attributed like the creating request: key hash, team, organization,
    user, aliases, tags, and the creator's project and its alias.

    Rows created before api_key and request_tags were persisted carry only created_by and
    team_id, and fall back to those. A named creating key owns user_api_key_alias; when it
    has no alias, or the key has since been rotated or deleted, the field keeps the creating
    user's alias, because a resolvable name is more useful on the spend row than a null.
    user_api_key_org_id is resolved too: the spend update writer reads it off this metadata
    to increment organization spend, so leaving it out drops the cost from org accounting.
    The project is the one the creator had at create, stored on the row because a JWT or
    custom auth creator has no key row to read it from; rows from before that column fall
    back to the creating key's current project.
    A background response also carries its end user,
    and the key, team, and user budgets and per-model budgets, the way the read that billed it
    before did, and never names a key-scoped creator as its user. A key that sets no budget of
    its own takes its budget tier's, the same rule auth applies. Its creator's key and team
    metadata come along too, so the billed event reaches the key's and team's logging callbacks
    like that read did. A rotated key's metadata is read from the live key its rotations lead
    to, and a deleted key's or team's from its deleted row. A lookup that fails leaves the
    creator's settings unread and the attribution to the rows that still load, so the
    response still bills and still counts toward their budgets.
    """

    def __init__(self, prisma_client: PrismaClient, poller_name: str) -> None:
        self._prisma_client: Final = prisma_client
        self._poller_name: Final = poller_name

    async def batch_metadata(self, job: ManagedObjectRow, object_id: str) -> Mapping[str, object]:
        rows: Final = await self._rows(job, object_id)
        return {"user_api_key_user_id": job.created_by, **_shared_metadata(job, rows), **_end_user_metadata(job)}

    async def response_creator(self, job: ManagedObjectRow, object_id: str) -> ResponseCreator:
        try:
            return await self._read_response_creator(job, object_id)
        except Exception as e:
            verbose_proxy_logger.error(
                f"{self._poller_name}: could not read the creator of {object_id}, so it bills without their "
                f"settings: {e}"
            )
            return ResponseCreator(
                metadata=await self._response_creator_metadata(job, object_id, await self._rows(job, object_id)),
                key_metadata={},
                team_id=getattr(job, "team_id", None),
                team_metadata={},
                settings_read=False,
            )

    async def _read_response_creator(self, job: ManagedObjectRow, object_id: str) -> ResponseCreator:
        api_key: Final = getattr(job, "api_key", None)
        team_id: Final = getattr(job, "team_id", None)
        key: Final = await self._live_key_row(api_key, job.created_by)
        project_id: Final = _creator_project_id(job, key)
        rows: Final = _CreatorRows(
            key=key,
            team=await self.live_team_row(team_id, job.created_at),
            user=await self._user_row(object_id, _creator_user_id(job.created_by)),
            project_id=project_id,
            project=await self._project_row(object_id, project_id, key),
        )
        return ResponseCreator(
            metadata=await self._response_creator_metadata(job, object_id, rows),
            key_metadata=row_metadata(rows.key) if rows.key is not None else await self._retired_key_metadata(api_key),
            team_id=team_id,
            team_metadata=(
                row_metadata(rows.team) if rows.team is not None else await self._deleted_team_metadata(team_id)
            ),
        )

    async def _response_creator_metadata(
        self, job: ManagedObjectRow, object_id: str, rows: _CreatorRows
    ) -> Mapping[str, object]:
        return {
            **_response_creator_metadata(job, rows),
            **_project_model_budget_metadata(rows),
            **await self._organization_and_tag_model_budget_metadata(job, object_id, rows),
        }

    async def _organization_and_tag_model_budget_metadata(
        self, job: ManagedObjectRow, object_id: str, rows: _CreatorRows
    ) -> Mapping[str, object]:
        org_id: Final = _creator_organization_id(job, rows)
        tags: Final = _string_tags(getattr(job, "request_tags", None))
        try:
            organization: Final = (
                await OrganizationRepository(self._prisma_client).table.find_unique(
                    where={"organization_id": org_id}, include={"litellm_budget_table": True}
                )
                if org_id
                else None
            )
            tag_rows: Final = tuple(
                chain.from_iterable(
                    [
                        await TagRepository(self._prisma_client).table.find_many(
                            # bounded-ok: sliced to IN_LIST_CHUNK_SIZE values per statement
                            where={"tag_name": {"in": (tags or [])[start : start + IN_LIST_CHUNK_SIZE]}},
                            include={"litellm_budget_table": True},
                        )
                        for start in range(0, len(tags or []), IN_LIST_CHUNK_SIZE)
                    ]
                )
            )
        except Exception as e:
            verbose_proxy_logger.error(
                f"{self._poller_name}: could not look up the organization or tag model budgets for {object_id}: {e}"
            )
            return {}
        return {
            "user_api_key_organization_model_max_budgets": _model_budgets_by_id(((org_id, organization),)),
            "user_api_key_tag_model_max_budgets": _model_budgets_by_id(
                (getattr(tag_row, "tag_name", None), tag_row) for tag_row in tag_rows
            ),
        }

    async def _retired_key_metadata(self, api_key: str | None) -> Mapping[str, object]:
        if not _names_a_key_row(api_key):
            return {}
        current_token: Final = await self._token_rotated_to(api_key, _MAX_ROTATION_HOPS)
        current_key: Final = (
            await _token_table(self._prisma_client).find_unique(where={"token": current_token})
            if current_token != api_key
            else None
        )
        if current_key is not None:
            return row_metadata(current_key)
        return row_metadata(
            await _deleted_token_table(self._prisma_client).find_first(
                where={"token": current_token}, order={"deleted_at": "desc"}
            )
        )

    async def _token_rotated_to(self, token: str, hops_left: int) -> str:
        rotation: Final = await _rotated_token_table(self._prisma_client).find_unique(where={"token": token})
        if rotation is None or hops_left == 0:
            return token
        return await self._token_rotated_to(rotation.active_token_id, hops_left - 1)

    async def _deleted_team_metadata(self, team_id: str | None) -> Mapping[str, object]:
        if not team_id:
            return {}
        return row_metadata(
            await _deleted_team_table(self._prisma_client).find_first(
                where={"team_id": team_id}, order={"deleted_at": "desc"}
            )
        )

    async def _rows(self, job: ManagedObjectRow, object_id: str) -> _CreatorRows:
        key: Final = await self._key_row(object_id, getattr(job, "api_key", None), job.created_by)
        project_id: Final = _creator_project_id(job, key)
        return _CreatorRows(
            key=key,
            team=await self._team_row(object_id, getattr(job, "team_id", None)),
            user=await self._user_row(object_id, _creator_user_id(job.created_by)),
            project_id=project_id,
            project=await self._project_row(object_id, project_id, key),
        )

    async def _project_row(
        self, object_id: str, project_id: str | None, key: prisma_models.LiteLLM_VerificationToken | None
    ) -> prisma_models.LiteLLM_ProjectTable | None:
        if not project_id:
            return None
        if key is not None and key.project_id == project_id and key.litellm_project_table is not None:
            return key.litellm_project_table
        return await self._logged_lookup(
            f"project {project_id}",
            object_id,
            lambda: _project_table(self._prisma_client).find_unique(
                where={"project_id": project_id}, include={"litellm_budget_table": True}
            ),
        )

    async def _user_row(self, object_id: str, user_id: str | None) -> prisma_models.LiteLLM_UserTable | None:
        """Objects created by a team or service account key carry no user id, and
        find_unique(where={"user_id": None}) raises, so those resolve no row."""
        if not user_id:
            return None
        return await self._logged_lookup(
            f"user {user_id}",
            object_id,
            lambda: _user_table(self._prisma_client).find_unique(where={"user_id": user_id}),
        )

    async def _key_row(
        self, object_id: str, api_key: str | None, created_by: str | None
    ) -> prisma_models.LiteLLM_VerificationToken | None:
        return await self._logged_lookup("the creating key", object_id, lambda: self._live_key_row(api_key, created_by))

    async def _live_key_row(
        self, api_key: str | None, created_by: str | None
    ) -> prisma_models.LiteLLM_VerificationToken | None:
        if not api_key or _is_cli_session_key(api_key, created_by) or _is_jwt_session_key(api_key, created_by):
            return None
        return await _token_table(self._prisma_client).find_unique(
            where={"token": api_key},
            include={
                "litellm_budget_table": True,
                "litellm_project_table": {"include": {"litellm_budget_table": True}},
            },
        )

    async def _team_row(self, object_id: str, team_id: str | None) -> prisma_models.LiteLLM_TeamTable | None:
        return await self._logged_lookup(f"team {team_id}", object_id, lambda: self.live_team_row(team_id))

    async def _logged_lookup(
        self, what: str, object_id: str, lookup: Callable[[], Awaitable[_Row | None]]
    ) -> _Row | None:
        try:
            return await lookup()
        except Exception as e:
            verbose_proxy_logger.error(f"{self._poller_name}: could not look up {what} for {object_id}: {e}")
            return None

    async def live_team_row(
        self, team_id: str | None, created_before: datetime | None = None
    ) -> prisma_models.LiteLLM_TeamTable | None:
        if not team_id:
            return None
        team: Final = await _team_table(self._prisma_client).find_unique(where={"team_id": team_id})
        created_at: Final = team.created_at if team is not None and hasattr(team, "created_at") else None
        if created_at is not None and created_before is not None and created_at > created_before:
            return None
        return team


def _end_user_metadata(job: ManagedObjectRow) -> Mapping[str, object]:
    end_user_id: Final = getattr(job, "end_user_id", None)
    return {"user_api_key_end_user_id": end_user_id} if end_user_id else {}


def _response_creator_metadata(job: ManagedObjectRow, rows: _CreatorRows) -> Mapping[str, object]:
    return {
        "user_api_key_user_id": _creator_user_id(job.created_by),
        **_shared_metadata(job, rows),
        **_end_user_metadata(job),
        **_key_budget_fields(rows.key),
        **_budget_fields(
            rows.team,
            "user_api_key_team_spend",
            "user_api_key_team_max_budget",
            "user_api_key_team_model_max_budget",
        ),
        **_budget_fields(
            rows.user,
            "user_api_key_user_spend",
            "user_api_key_user_max_budget",
            "user_api_key_user_model_max_budget",
        ),
    }


def _creator_organization_id(job: ManagedObjectRow, rows: _CreatorRows) -> str | None:
    return getattr(job, "org_id", None) or _organization_id(rows.key) or _organization_id(rows.team)


def _model_budgets_by_id(rows_by_id: Iterable[tuple[object, object]]) -> Mapping[str, object]:
    return {
        entity_id: model_max_budget
        for entity_id, model_max_budget in (
            (entity_id, getattr(getattr(row, "litellm_budget_table", None), "model_max_budget", None))
            for entity_id, row in rows_by_id
        )
        if isinstance(entity_id, str) and model_max_budget
    }


def _creator_project_id(job: ManagedObjectRow, key: object) -> str | None:
    return getattr(job, "project_id", None) or getattr(key, "project_id", None)


def _project_model_budget_metadata(rows: _CreatorRows) -> Mapping[str, object]:
    return {"user_api_key_project_model_max_budgets": _model_budgets_by_id(((rows.project_id, rows.project),))}


def _shared_metadata(job: ManagedObjectRow, rows: _CreatorRows) -> Mapping[str, object]:
    api_key: Final = getattr(job, "api_key", None)
    team_id: Final = getattr(job, "team_id", None)
    key_alias: Final = _key_alias(api_key, job.created_by, rows.key)
    team_alias: Final = getattr(rows.team, "team_alias", None)
    org_id: Final = _creator_organization_id(job, rows)
    tags: Final = _string_tags(getattr(job, "request_tags", None))
    return {
        "user_api_key": api_key,
        "user_api_key_hash": api_key,
        "user_api_key_team_id": team_id,
        "user_api_key_project_id": rows.project_id,
        "user_api_key_project_alias": getattr(rows.project, "project_alias", None),
        **(
            {
                "user_api_key_user_email": getattr(rows.user, "user_email", None),
                "user_api_key_alias": getattr(rows.user, "user_alias", None),
            }
            if rows.user is not None
            else {}
        ),
        **({"user_api_key_alias": key_alias} if key_alias is not None else {}),
        **({"user_api_key_team_alias": team_alias} if team_alias is not None else {}),
        **({"user_api_key_org_id": org_id} if org_id is not None else {}),
        **({"tags": tags} if tags else {}),
        **_customer_metadata(job),
    }


def row_metadata(row: object) -> Mapping[str, object]:
    metadata: Final = getattr(row, "metadata", None)
    if not isinstance(metadata, dict):
        return {}
    return cast(Mapping[str, object], metadata)  # cast-ok: prisma Json object column


def _names_a_key_row(api_key: object) -> TypeGuard[str]:
    from litellm.litellm_core_utils.litellm_logging import is_valid_sha256_hash

    return isinstance(api_key, str) and is_valid_sha256_hash(api_key)


def _is_cli_session_key(api_key: str, created_by: str | None) -> bool:
    return bool(created_by) and api_key == f"{CLI_SESSION_KEY_PREFIX}-{created_by}"


def _is_jwt_session_key(api_key: str, created_by: str | None) -> bool:
    return is_own_jwt_session_key(api_key, created_by)


def _key_alias(
    api_key: str | None, created_by: str | None, key_row: prisma_models.LiteLLM_VerificationToken | None
) -> str | None:
    if api_key and _is_cli_session_key(api_key, created_by):
        return api_key
    return getattr(key_row, "key_alias", None) if key_row is not None else None


def _organization_id(row: object) -> str | None:
    return cast("str | None", getattr(row, "organization_id", None)) if row is not None else None


def _budget_fields(row: object, spend_key: str, max_budget_key: str, model_max_budget_key: str) -> Mapping[str, object]:
    if row is None:
        return {}
    return {
        spend_key: getattr(row, "spend", None),
        max_budget_key: getattr(row, "max_budget", None),
        model_max_budget_key: getattr(row, "model_max_budget", None),
    }


def _key_budget_fields(key: object) -> Mapping[str, object]:
    if key is None:
        return {}
    tier: Final = getattr(key, "litellm_budget_table", None)
    return {
        "user_api_key_spend": getattr(key, "spend", None),
        "user_api_key_max_budget": _own_or_tier_budget(key, tier, "max_budget"),
        "user_api_key_model_max_budget": _own_or_tier_budget(key, tier, "model_max_budget"),
    }


def _own_or_tier_budget(key: object, tier: object, field: str) -> object:
    own: Final = getattr(key, field, None)
    tier_value: Final = getattr(tier, field, None)
    return own if tier_value is None or own not in (None, {}) else tier_value
