import asyncio
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from itertools import chain
from threading import Event
from typing import Final, Protocol, TypeVar

from fastapi import Request
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    _default_internal_user_params,  # pyright: ignore[reportPrivateUsage]  # the proxy's typed view of the untyped global
)
from litellm.proxy.auth.litellm_license import LicenseCheck
from litellm.proxy.common_utils.ldap_directory import (
    DirectoryError,
    DirectoryGroup,
    DirectoryUser,
    LDAPConnection,
    SelectedGroup,
    open_ldap_connection,
    read_group,
    select_groups,
    users_matching,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.proxy.list_api.common import ManagementProblem
from litellm.proxy.management_endpoints.team_endpoints import new_team
from litellm.proxy.management_helpers.bulk_user_creation import bulk_create_users
from litellm.proxy.management_helpers.team_roster_sync import (
    ROSTER_TX_TIMEOUT,
    MembersMissing,
    RosterSync,
    RosterTarget,
    new_team_request_with_defaults,
    sync_team_roster,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.types.proxy.ldap_sync import LDAPSyncSettings
from litellm.types.proxy.management_endpoints.internal_user_endpoints import (
    MAX_BULK_NEW_USERS,
    BulkNewUserItem,
    BulkNewUserResponse,
)

LDAP_SYNC_JOB_ID: Final = "ldap_team_sync"
_DIRECTORY_READERS: Final = 4
# One roster transaction plus as much again for team creation, the transaction slot wait, and post-commit work.
_WRITE_RESERVE_SECONDS: Final = 2 * ROSTER_TX_TIMEOUT.total_seconds()
_OUT_OF_BUDGET: Final = "LDAP group read did not finish within the sync time budget; retrying next interval"
_T = TypeVar("_T")


class LDAPScheduler(Protocol):
    def add_job(
        self,
        func: Callable[[], Awaitable[None]],
        trigger: str,
        *,
        minutes: float,
        next_run_time: datetime,
        id: str,
        replace_existing: bool,
        max_instances: int,
        coalesce: bool,
    ) -> object: ...


def _match_key(settings: LDAPSyncSettings, identity: str) -> str:
    return identity.casefold() if settings.litellm_match_field == "user_email" else identity


async def _matching_rows(
    users: UserRepository, identities: Sequence[str], settings: LDAPSyncSettings
) -> tuple[Sequence[LiteLLM_UserTable], tuple[str, ...]]:
    rows: Final = (
        await users.find_by_emails(identities)
        if settings.litellm_match_field == "user_email"
        else await users.find_many_in(settings.litellm_match_field, identities)
    )
    matched: Final = tuple(
        row.user_email
        if settings.litellm_match_field == "user_email"
        else row.user_id
        if settings.litellm_match_field == "user_id"
        else row.sso_user_id
        for row in rows
    )
    return rows, tuple(_match_key(settings, identity) for identity in matched if identity is not None)


async def resolve_user_ids(
    users: UserRepository, group: DirectoryGroup, settings: LDAPSyncSettings
) -> frozenset[str] | DirectoryError:
    rows, normalized = await _matching_rows(users, group.identities, settings)
    if len(normalized) != len(frozenset(normalized)):
        return DirectoryError("Multiple LiteLLM users match one LDAP identity")
    expected: Final = frozenset(_match_key(settings, identity) for identity in group.identities)
    verbose_proxy_logger.info(
        "LDAP sync team_id=%s matched_users=%d unmatched_users=%d",
        group.team_id,
        len(rows),
        len(expected - frozenset(normalized)),
    )
    return frozenset(row.user_id for row in rows)


def _one_per_identity(settings: LDAPSyncSettings, groups: Sequence[DirectoryGroup]) -> tuple[DirectoryUser, ...]:
    users: Final = chain.from_iterable(group.users for group in groups)
    return tuple({_match_key(settings, user.identity): user for user in users}.values())


def _new_user_id(settings: LDAPSyncSettings, user: DirectoryUser) -> str | None:
    return user.identity if settings.litellm_match_field == "user_id" else user.user_id


def _new_user(settings: LDAPSyncSettings, user: DirectoryUser, role: object) -> BulkNewUserItem | None:
    try:
        return BulkNewUserItem.model_validate(
            {
                "user_id": _new_user_id(settings, user),
                "user_email": user.identity if settings.litellm_match_field == "user_email" else user.user_email,
                "sso_user_id": user.identity if settings.litellm_match_field == "sso_user_id" else None,
                "user_role": role,
                "auto_create_key": False,
                "metadata": {"created_via": "ldap_sync"},
            }
        )
    except ValidationError:
        return None


async def _in_thread(call: Callable[[Event], _T], timeout: float, executor: Executor) -> _T | None:
    cancellation: Final = Event()
    try:
        return await asyncio.wait_for(
            asyncio.get_running_loop().run_in_executor(executor, call, cancellation), timeout=timeout
        )
    except asyncio.TimeoutError:
        return None
    finally:
        cancellation.set()


class LDAPSync:
    def __init__(
        self,
        settings: LDAPSyncSettings,
        prisma_client: PrismaClient,
        pod_lock_manager: PodLockManager,
        user_api_key_cache: UserApiKeyCache,
        proxy_logging_obj: ProxyLogging | None,
        *,
        license_check: LicenseCheck,
        litellm_proxy_admin_name: str,
        connect: Callable[[LDAPSyncSettings], LDAPConnection] = open_ldap_connection,
    ) -> None:
        self.connect = connect
        self.license_check = license_check
        self.litellm_proxy_admin_name = litellm_proxy_admin_name
        self.settings = settings
        self.lease_seconds = math.ceil(settings.interval_minutes * 60) - 1
        self.time_budget_seconds = min(600, self.lease_seconds / 2)
        self.prisma_client = prisma_client
        self.pod_lock_manager = pod_lock_manager
        self.user_api_key_cache = user_api_key_cache
        self.proxy_logging_obj = proxy_logging_obj
        self.teams = TeamRepository(prisma_client, use_writer=True)
        self.users = UserRepository(prisma_client, use_writer=True)

    async def sync_group(self, group: DirectoryGroup, deadline: float) -> None:
        if group.ignored_members:
            verbose_proxy_logger.info(
                "LDAP sync group_dn=%s ignored_members=%d", group.group_dn, len(group.ignored_members)
            )
            verbose_proxy_logger.debug(
                "LDAP sync group_dn=%s ignored_member_examples=%s", group.group_dn, list(group.ignored_members[:3])
            )
        member_ids: Final = await resolve_user_ids(self.users, group, self.settings)
        if isinstance(member_ids, DirectoryError):
            verbose_proxy_logger.warning("LDAP sync skipped team_id=%s: %s", group.team_id, member_ids.reason)
            return
        team: Final = await self.teams.find_by_id(group.team_id, id_field="team_id")
        existing: Final[frozenset[str]] = (
            frozenset(member.user_id for member in team.members_with_roles if member.user_id is not None)
            if team is not None
            else frozenset()
        )
        if not member_ids and existing and not self.settings.allow_empty_groups:
            # An unreadable or misconfigured membership attribute looks exactly like an empty group.
            verbose_proxy_logger.warning(
                "LDAP sync skipped team_id=%s: group resolved to no LiteLLM users but the team has %d members; "
                "set allow_empty_groups to remove them",
                group.team_id,
                len(existing),
            )
            return
        if self.settings.dry_run:
            verbose_proxy_logger.info(
                "LDAP sync dry_run team_id=%s create_team=%s add=%s remove=%s",
                group.team_id,
                team is None,
                sorted(member_ids - existing),
                sorted(existing - member_ids),
            )
            return
        # Like spend log cleanup, issue no write once the run budget is spent; the lock outlives the budget.
        if asyncio.get_running_loop().time() >= deadline:
            verbose_proxy_logger.warning(
                "LDAP sync reached its time budget before updating team_id=%s; retrying next interval", group.team_id
            )
            return
        actor: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
        if team is None:
            await new_team(
                data=new_team_request_with_defaults(group.team_id, group.name, ()),
                http_request=Request(scope={"type": "http", "path": "/team/new"}),
                user_api_key_dict=actor,
            )
        outcome: Final = await sync_team_roster(
            self.prisma_client,
            group.team_id,
            RosterTarget(member_ids),
            actor,
            "ldap_sync",
            self.user_api_key_cache,
            self.proxy_logging_obj,
        )
        if isinstance(outcome, RosterSync):
            verbose_proxy_logger.info(
                "LDAP sync team_id=%s created=%s added=%d removed=%d",
                group.team_id,
                team is None,
                len(outcome.added),
                len(outcome.removed),
            )
            return
        verbose_proxy_logger.warning(
            "LDAP sync skipped team_id=%s: %s",
            group.team_id,
            "user disappeared before membership update" if isinstance(outcome, MembersMissing) else "team disappeared",
        )

    async def _over_seat_limit(self, new_users: int) -> bool:
        if self.license_check.user_seat_limit() is None:
            return False
        return self.license_check.is_over_limit(total_users=await self.users.count_billable_users() + new_users)

    async def _passing_provision_filter(
        self,
        candidates: tuple[DirectoryUser, ...],
        directory_settings: LDAPSyncSettings,
        deadline: float,
        executor: Executor,
    ) -> tuple[DirectoryUser, ...] | None:
        required: Final = self.settings.provision_filter
        if required is None or not candidates:
            return candidates
        dns: Final = tuple(user.dn for user in candidates)
        matched: Final = await _in_thread(
            lambda stop: users_matching(directory_settings, required, dns, self.connect, stop),
            deadline - asyncio.get_running_loop().time(),
            executor,
        )
        if not isinstance(matched, frozenset):
            verbose_proxy_logger.warning(
                "LDAP sync skipped provisioning: provision_filter search failed (%s); existing users still sync",
                "timed out" if matched is None else matched.reason,
            )
            return None
        return tuple(user for user in candidates if user.dn in matched)

    async def _without_conflicts(self, items: Sequence[BulkNewUserItem]) -> tuple[BulkNewUserItem, ...]:
        user_ids: Final = tuple(item.user_id for item in items if item.user_id is not None)
        emails: Final = tuple(item.user_email for item in items if item.user_email is not None)
        taken_ids: Final = frozenset(row.user_id for row in await self.users.find_many_in("user_id", user_ids))
        taken_emails: Final = frozenset(
            row.user_email.casefold() for row in await self.users.find_by_emails(emails) if row.user_email is not None
        )
        return tuple(
            item
            for item in items
            if item.user_id not in taken_ids
            and (item.user_email is None or item.user_email.casefold() not in taken_emails)
        )

    async def _create_users(
        self, items: Sequence[BulkNewUserItem], deadline: float
    ) -> AsyncIterator[BulkNewUserResponse]:
        loop: Final = asyncio.get_running_loop()
        for start in range(0, len(items), MAX_BULK_NEW_USERS):
            if loop.time() >= deadline:
                verbose_proxy_logger.warning(
                    "LDAP sync reached its time budget while provisioning; remaining users are created next interval"
                )
                return
            try:
                response = await bulk_create_users(
                    users=items[start : start + MAX_BULK_NEW_USERS],
                    user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
                    prisma_client=self.prisma_client,
                    license_check=self.license_check,
                    litellm_proxy_admin_name=self.litellm_proxy_admin_name,
                    user_api_key_cache=self.user_api_key_cache,
                )
            except ManagementProblem:
                verbose_proxy_logger.warning(
                    "LDAP sync stopped provisioning at the license seat limit; existing users still sync"
                )
                return
            yield response

    async def _provision(
        self,
        groups: Sequence[DirectoryGroup],
        directory_settings: LDAPSyncSettings,
        deadline: float,
        executor: Executor,
    ) -> None:
        users: Final = _one_per_identity(self.settings, groups)
        _, matched = await _matching_rows(self.users, tuple(user.identity for user in users), self.settings)
        known: Final = frozenset(matched)
        unmatched: Final = tuple(user for user in users if _match_key(self.settings, user.identity) not in known)
        candidates: Final = tuple(user for user in unmatched if _new_user_id(self.settings, user) is not None)
        if len(candidates) < len(unmatched):
            verbose_proxy_logger.warning(
                "LDAP sync cannot provision %d users without a single-valued %s",
                len(unmatched) - len(candidates),
                self.settings.user_id_attribute,
            )
        allowed: Final = await self._passing_provision_filter(candidates, directory_settings, deadline, executor)
        if not allowed:
            return
        role: Final = _default_internal_user_params().get("user_role") or LitellmUserRoles.INTERNAL_USER
        valid: Final = tuple(new for user in allowed if (new := _new_user(self.settings, user, role)) is not None)
        items: Final = await self._without_conflicts(valid)
        if items and await self._over_seat_limit(len(items)):
            verbose_proxy_logger.warning(
                "LDAP sync skipped provisioning: %d new users would exceed the license seat limit; "
                "existing users still sync",
                len(items),
            )
            return
        if self.settings.dry_run:
            verbose_proxy_logger.info(
                "LDAP sync dry_run would_create=%d user_ids=%s",
                len(items),
                sorted(item.user_id for item in items if item.user_id is not None),
            )
            return
        responses: Final = tuple([response async for response in self._create_users(items, deadline)])
        verbose_proxy_logger.info(
            "LDAP sync provisioning created=%d skipped=%d",
            sum(response.meta.created for response in responses),
            sum(response.meta.failed for response in responses) + len(allowed) - len(items),
        )

    async def _provision_with_half_the_budget(
        self,
        groups: Sequence[DirectoryGroup],
        directory_settings: LDAPSyncSettings,
        deadline: float,
        executor: Executor,
    ) -> None:
        started: Final = asyncio.get_running_loop().time()
        try:
            await self._provision(groups, directory_settings, started + (deadline - started) / 2, executor)
        except Exception as exc:  # noqa: BLE001  # a provisioning failure must not stop existing users from syncing
            verbose_proxy_logger.warning(
                "LDAP sync skipped provisioning (%s); existing users still sync", type(exc).__name__
            )

    async def _read_within_budget(
        self,
        group: SelectedGroup | DirectoryError,
        directory_settings: LDAPSyncSettings,
        read_deadline: float,
        executor: Executor,
    ) -> DirectoryGroup | DirectoryError:
        if isinstance(group, DirectoryError):
            return group
        remaining: Final = read_deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return DirectoryError(_OUT_OF_BUDGET, group.dn)
        read: Final = await _in_thread(
            lambda stop: read_group(directory_settings, group, self.connect, stop), remaining, executor
        )
        return read if read is not None else DirectoryError(_OUT_OF_BUDGET, group.dn)

    async def _sync(self, started: float, executor: Executor) -> None:
        loop: Final = asyncio.get_running_loop()
        read_deadline: Final = started + self.time_budget_seconds
        run_deadline: Final = started + self.lease_seconds - _WRITE_RESERVE_SECONDS
        directory_settings: Final = self.settings.model_copy(
            update={"timeout_seconds": min(self.settings.timeout_seconds, max(1, self.lease_seconds // 4))}
        )
        # Only reads are cut off at the budget; they perform no writes.
        selection: Final = await _in_thread(
            lambda stop: select_groups(directory_settings, self.connect, stop), read_deadline - loop.time(), executor
        )
        if selection is None:
            verbose_proxy_logger.warning("LDAP sync timed out reading the directory; retrying next interval")
            return
        if isinstance(selection, DirectoryError):
            verbose_proxy_logger.warning("LDAP sync aborted: %s", selection.reason)
            return
        snapshot: Final = tuple(
            await asyncio.gather(
                *(self._read_within_budget(group, directory_settings, read_deadline, executor) for group in selection)
            )
        )
        write_deadline: Final = min(loop.time() + self.time_budget_seconds, run_deadline)
        if self.settings.provision_users:
            await self._provision_with_half_the_budget(
                tuple(group for group in snapshot if isinstance(group, DirectoryGroup)),
                directory_settings,
                write_deadline,
                executor,
            )
        for group in snapshot:
            # Stop between teams rather than cancelling a team's write midway.
            if loop.time() >= write_deadline:
                verbose_proxy_logger.warning("LDAP sync reached its time budget; remaining groups retry next interval")
                return
            if isinstance(group, DirectoryError):
                verbose_proxy_logger.warning("LDAP sync skipped group_dn=%s: %s", group.group_dn, group.reason)
                continue
            try:
                await self.sync_group(group, write_deadline)
            except Exception as exc:  # noqa: BLE001  # isolate failed groups so later groups can still synchronize
                verbose_proxy_logger.warning(
                    "LDAP sync failed team_id=%s (%s); retrying next interval", group.team_id, type(exc).__name__
                )

    async def run(self) -> None:
        started: Final = asyncio.get_running_loop().time()
        if (
            await self.pod_lock_manager.acquire_lock(
                cronjob_id=LDAP_SYNC_JOB_ID,
                ttl=self.lease_seconds,
                allow_reentrant=False,
            )
            is not True
        ):
            return
        # The lock is left to expire, so one replica syncs per interval; others firing within it skip.
        executor: Final = ThreadPoolExecutor(max_workers=_DIRECTORY_READERS, thread_name_prefix="ldap-sync")
        try:
            await self._sync(started, executor)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)


class _EnabledFlag(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    enabled: bool = False


def ldap_sync_settings(general_settings: Mapping[str, object]) -> LDAPSyncSettings | None:
    """The validated ``ldap_sync`` settings when the sync is enabled; a disabled block is not validated further."""
    raw: Final = general_settings.get("ldap_sync")
    if raw is None or not _EnabledFlag.model_validate(raw).enabled:
        return None
    return LDAPSyncSettings.model_validate(raw)


def initialize_ldap_sync(
    scheduler: LDAPScheduler,
    settings: LDAPSyncSettings,
    prisma_client: PrismaClient,
    pod_lock_manager: PodLockManager,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    license_check: LicenseCheck,
    litellm_proxy_admin_name: str,
) -> None:
    if pod_lock_manager.redis_cache is None:
        raise ValueError("ldap_sync requires shared Redis for cross-worker coordination")
    job: Final = LDAPSync(
        settings,
        prisma_client,
        pod_lock_manager,
        user_api_key_cache,
        proxy_logging_obj,
        license_check=license_check,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
    )
    scheduler.add_job(
        job.run,
        "interval",
        minutes=settings.interval_minutes,
        next_run_time=datetime.now(timezone.utc) + timedelta(seconds=1),
        id=LDAP_SYNC_JOB_ID,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
