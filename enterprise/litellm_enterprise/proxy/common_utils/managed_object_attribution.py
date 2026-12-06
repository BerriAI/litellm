"""Creator attribution for the spend row a managed-object cost poll writes.

A batch or a background response is billed by a poll job that runs long after the creating
request returned, so the managed object row's creator columns are the only record of which
key, team, organization, user, end user, and tags carry the spend.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Final, Protocol, TypeVar, cast

from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.constants import CLI_SESSION_KEY_PREFIX
from litellm.repositories.project_repository import ProjectRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import VerificationTokenRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models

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


_TAG_LIST_ADAPTER: Final[TypeAdapter[list[object]]] = TypeAdapter(list[object])
_KEY_OWNER_SCOPE_PREFIX: Final = "key:"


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


def _project_table(prisma_client: PrismaClient) -> TableActions[prisma_models.LiteLLM_ProjectTable]:
    return ProjectRepository(prisma_client).table


@dataclass(frozen=True, slots=True)
class _CreatorRows:
    key: prisma_models.LiteLLM_VerificationToken | None
    team: prisma_models.LiteLLM_TeamTable | None
    user: prisma_models.LiteLLM_UserTable | None
    project_id: str | None
    project: prisma_models.LiteLLM_ProjectTable | None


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
    A background response also carries its end user and the key, team, and user budgets, the
    way the read that billed it before did, and never names a key-scoped creator as its user.
    """

    def __init__(self, prisma_client: PrismaClient, poller_name: str) -> None:
        self._prisma_client: Final = prisma_client
        self._poller_name: Final = poller_name

    async def batch_metadata(self, job: ManagedObjectRow, object_id: str) -> Mapping[str, object]:
        rows: Final = await self._rows(job, object_id)
        return {"user_api_key_user_id": job.created_by, **_shared_metadata(job, rows)}

    async def response_metadata(self, job: ManagedObjectRow, object_id: str) -> Mapping[str, object]:
        rows: Final = await self._rows(job, object_id)
        end_user_id: Final = getattr(job, "end_user_id", None)
        return {
            "user_api_key_user_id": _creator_user_id(job.created_by),
            **_shared_metadata(job, rows),
            **({"user_api_key_end_user_id": end_user_id} if end_user_id else {}),
            **_budget_fields(rows.key, "user_api_key_spend", "user_api_key_max_budget"),
            **_budget_fields(rows.team, "user_api_key_team_spend", "user_api_key_team_max_budget"),
            **_budget_fields(rows.user, "user_api_key_user_spend", "user_api_key_user_max_budget"),
        }

    async def _rows(self, job: ManagedObjectRow, object_id: str) -> _CreatorRows:
        key: Final = await self._key_row(object_id, getattr(job, "api_key", None), job.created_by)
        project_id: Final = _creator_project_id(job, key)
        return _CreatorRows(
            key=key,
            team=await self._team_row(object_id, getattr(job, "team_id", None)),
            user=await self._user_row(object_id, _creator_user_id(job.created_by)),
            project_id=project_id,
            project=await self._project_row(object_id, project_id),
        )

    async def _project_row(self, object_id: str, project_id: str | None) -> prisma_models.LiteLLM_ProjectTable | None:
        if not project_id:
            return None
        return await self._logged_lookup(
            f"project {project_id}",
            object_id,
            lambda: _project_table(self._prisma_client).find_unique(where={"project_id": project_id}),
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
        if not api_key or _is_cli_session_key(api_key, created_by):
            return None
        return await self._logged_lookup(
            "the creating key",
            object_id,
            lambda: _token_table(self._prisma_client).find_unique(where={"token": api_key}),
        )

    async def _team_row(self, object_id: str, team_id: str | None) -> prisma_models.LiteLLM_TeamTable | None:
        if not team_id:
            return None
        return await self._logged_lookup(
            f"team {team_id}",
            object_id,
            lambda: _team_table(self._prisma_client).find_unique(where={"team_id": team_id}),
        )

    async def _logged_lookup(
        self, what: str, object_id: str, lookup: Callable[[], Awaitable[_Row | None]]
    ) -> _Row | None:
        try:
            return await lookup()
        except Exception as e:
            verbose_proxy_logger.error(f"{self._poller_name}: could not look up {what} for {object_id}: {e}")
            return None


def _creator_project_id(job: ManagedObjectRow, key: object) -> str | None:
    return getattr(job, "project_id", None) or getattr(key, "project_id", None)


def _shared_metadata(job: ManagedObjectRow, rows: _CreatorRows) -> Mapping[str, object]:
    api_key: Final = getattr(job, "api_key", None)
    team_id: Final = getattr(job, "team_id", None)
    key_alias: Final = _key_alias(api_key, job.created_by, rows.key)
    team_alias: Final = getattr(rows.team, "team_alias", None)
    org_id: Final = getattr(job, "org_id", None) or _organization_id(rows.key) or _organization_id(rows.team)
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
    }


def _is_cli_session_key(api_key: str, created_by: str | None) -> bool:
    return bool(created_by) and api_key == f"{CLI_SESSION_KEY_PREFIX}-{created_by}"


def _key_alias(
    api_key: str | None, created_by: str | None, key_row: prisma_models.LiteLLM_VerificationToken | None
) -> str | None:
    if api_key and _is_cli_session_key(api_key, created_by):
        return api_key
    return getattr(key_row, "key_alias", None) if key_row is not None else None


def _organization_id(row: object) -> str | None:
    return cast("str | None", getattr(row, "organization_id", None)) if row is not None else None


def _budget_fields(row: object, spend_key: str, max_budget_key: str) -> Mapping[str, object]:
    if row is None:
        return {}
    return {spend_key: getattr(row, "spend", None), max_budget_key: getattr(row, "max_budget", None)}
