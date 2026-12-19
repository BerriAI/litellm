import asyncio
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import Event
from types import MappingProxyType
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
_STUCK_RUN_SECONDS: Final = 3600.0
_LONGEST_TEAM_WRITE_SECONDS: Final = 2 * ROSTER_TX_TIMEOUT.total_seconds()
_STUCK: Final = "LDAP group read did not finish within 1 hour; retrying next interval"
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


def _one_account_per_identity(settings: LDAPSyncSettings, group: DirectoryGroup) -> tuple[DirectoryUser, ...]:
    accounts: Final = (user for user in group.users if user.provisionable)
    return tuple({_match_key(settings, user.identity): user for user in accounts}.values())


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


@dataclass(frozen=True, slots=True)
class _Run:
    directory_settings: LDAPSyncSettings
    deadline: float
    readers: Executor
    filter_reader: Executor
    writer: asyncio.Lock


async def _set_within(event: asyncio.Event, seconds: float) -> bool:
    try:
        return await asyncio.wait_for(event.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        return False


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
        self.lock_held_until = -math.inf
        self.synced_at: Mapping[str, float] = MappingProxyType({})
        self.prisma_client = prisma_client
        self.pod_lock_manager = pod_lock_manager
        self.user_api_key_cache = user_api_key_cache
        self.proxy_logging_obj = proxy_logging_obj
        self.teams = TeamRepository(prisma_client, use_writer=True)
        self.users = UserRepository(prisma_client, use_writer=True)

    async def sync_group(self, group: DirectoryGroup) -> bool:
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
            return False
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
            return False
        if self.settings.dry_run:
            verbose_proxy_logger.info(
                "LDAP sync dry_run team_id=%s create_team=%s add=%s remove=%s",
                group.team_id,
                team is None,
                sorted(member_ids - existing),
                sorted(existing - member_ids),
            )
            return True
        if not self._holds_lock_for_a_write():
            verbose_proxy_logger.warning(
                "LDAP sync cannot update team_id=%s before its job lock expires; retrying next interval", group.team_id
            )
            return False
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
            return True
        verbose_proxy_logger.warning(
            "LDAP sync skipped team_id=%s: %s",
            group.team_id,
            "user disappeared before membership update" if isinstance(outcome, MembersMissing) else "team disappeared",
        )
        return False

    async def _over_seat_limit(self, new_users: int) -> bool:
        if self.license_check.user_seat_limit() is None:
            return False
        return self.license_check.is_over_limit(total_users=await self.users.count_billable_users() + new_users)

    async def _passing_provision_filter(
        self, candidates: tuple[DirectoryUser, ...], run: _Run
    ) -> tuple[DirectoryUser, ...] | None:
        required: Final = self.settings.provision_filter
        if required is None or not candidates:
            return candidates
        dns: Final = tuple(user.dn for user in candidates)
        matched: Final = await _in_thread(
            lambda stop: users_matching(run.directory_settings, required, dns, self.connect, stop),
            run.deadline - asyncio.get_running_loop().time(),
            run.filter_reader,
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

    async def _create_users(self, items: Sequence[BulkNewUserItem]) -> AsyncIterator[BulkNewUserResponse]:
        for start in range(0, len(items), MAX_BULK_NEW_USERS):
            if not self._holds_lock_for_a_write():
                verbose_proxy_logger.warning(
                    "LDAP sync cannot provision more users before its job lock expires; remaining users are created "
                    "next interval"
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

    async def _unknown(self, users: Sequence[DirectoryUser]) -> tuple[DirectoryUser, ...]:
        _, matched = await _matching_rows(self.users, tuple(user.identity for user in users), self.settings)
        known: Final = frozenset(matched)
        return tuple(user for user in users if _match_key(self.settings, user.identity) not in known)

    async def _provisionable(self, group: DirectoryGroup, run: _Run) -> tuple[DirectoryUser, ...]:
        unmatched: Final = await self._unknown(_one_account_per_identity(self.settings, group))
        candidates: Final = tuple(user for user in unmatched if _new_user_id(self.settings, user) is not None)
        if len(candidates) < len(unmatched):
            verbose_proxy_logger.warning(
                "LDAP sync cannot provision %d users without a single-valued %s",
                len(unmatched) - len(candidates),
                self.settings.user_id_attribute,
            )
        return await self._passing_provision_filter(candidates, run) or ()

    async def _provision(self, allowed: tuple[DirectoryUser, ...]) -> None:
        missing: Final = await self._unknown(allowed) if allowed else ()
        if not missing:
            return
        role: Final = _default_internal_user_params().get("user_role") or LitellmUserRoles.INTERNAL_USER
        valid: Final = tuple(new for user in missing if (new := _new_user(self.settings, user, role)) is not None)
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
        responses: Final = tuple([response async for response in self._create_users(items)])
        verbose_proxy_logger.info(
            "LDAP sync provisioning created=%d skipped=%d",
            sum(response.meta.created for response in responses),
            sum(response.meta.failed for response in responses) + len(missing) - len(items),
        )

    async def _provision_safely(self, group: DirectoryGroup, run: _Run) -> None:
        try:
            allowed: Final = await self._provisionable(group, run)
            async with run.writer:
                await self._provision(allowed)
        except Exception as exc:  # noqa: BLE001  # a provisioning failure must not stop existing users from syncing
            verbose_proxy_logger.warning(
                "LDAP sync skipped provisioning (%s); existing users still sync", type(exc).__name__
            )

    def _holds_lock_for_a_write(self) -> bool:
        return asyncio.get_running_loop().time() + _LONGEST_TEAM_WRITE_SECONDS <= self.lock_held_until

    async def _renewed(self) -> bool:
        asked: Final = asyncio.get_running_loop().time()
        if await self.pod_lock_manager.extend_lock(LDAP_SYNC_JOB_ID, self.lease_seconds):
            self.lock_held_until = asked + self.lease_seconds
            return True
        self.lock_held_until = -math.inf
        verbose_proxy_logger.warning("LDAP sync lost its job lock; teams not yet updated retry next interval")
        return False

    async def _keep_lock(self, run_ended: asyncio.Event) -> None:
        while not await _set_within(run_ended, self.lease_seconds / 3) and await self._renewed():
            pass

    async def _end_lock_at_interval(self, started: float) -> None:
        remaining: Final = math.floor(started + self.lease_seconds - asyncio.get_running_loop().time())
        if remaining > 0:
            _ = await self.pod_lock_manager.extend_lock(LDAP_SYNC_JOB_ID, remaining)
            return
        await self.pod_lock_manager.release_lock(LDAP_SYNC_JOB_ID)

    def _last_synced(self, group: SelectedGroup | DirectoryError) -> float:
        return self.synced_at.get(group.dn, -math.inf) if isinstance(group, SelectedGroup) else -math.inf

    async def _read_before(self, group: SelectedGroup | DirectoryError, run: _Run) -> DirectoryGroup | DirectoryError:
        if isinstance(group, DirectoryError):
            return group
        read: Final = await _in_thread(
            lambda stop: read_group(run.directory_settings, group, self.connect, stop),
            run.deadline - asyncio.get_running_loop().time(),
            run.readers,
        )
        return read if read is not None else DirectoryError(_STUCK, group.dn)

    async def _read_then_write(self, group: SelectedGroup | DirectoryError, run: _Run) -> tuple[str, float] | None:
        read: Final = await self._read_before(group, run)
        if isinstance(read, DirectoryError):
            verbose_proxy_logger.warning("LDAP sync skipped group_dn=%s: %s", read.group_dn, read.reason)
            return None
        if self.settings.provision_users:
            await self._provision_safely(read, run)
        async with run.writer:
            try:
                synced: Final = await self.sync_group(read)
            except Exception as exc:  # noqa: BLE001  # isolate failed groups so other groups can still synchronize
                verbose_proxy_logger.warning(
                    "LDAP sync failed team_id=%s (%s); retrying next interval", read.team_id, type(exc).__name__
                )
                return None
            return (read.group_dn, asyncio.get_running_loop().time()) if synced else None

    async def _sync(self, started: float, readers: Executor, filter_reader: Executor) -> None:
        run: Final = _Run(
            directory_settings=self.settings.model_copy(
                update={"timeout_seconds": min(self.settings.timeout_seconds, max(1, self.lease_seconds // 4))}
            ),
            deadline=started + _STUCK_RUN_SECONDS,
            readers=readers,
            filter_reader=filter_reader,
            writer=asyncio.Lock(),
        )
        selection: Final = await _in_thread(
            lambda stop: select_groups(run.directory_settings, self.connect, stop),
            run.deadline - asyncio.get_running_loop().time(),
            readers,
        )
        if selection is None:
            verbose_proxy_logger.warning("LDAP sync timed out reading the directory; retrying next interval")
            return
        if isinstance(selection, DirectoryError):
            verbose_proxy_logger.warning("LDAP sync aborted: %s", selection.reason)
            return
        synced: Final = await asyncio.gather(
            *(self._read_then_write(group, run) for group in sorted(selection, key=self._last_synced))
        )
        self.synced_at = MappingProxyType({**self.synced_at, **dict(done for done in synced if done is not None)})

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
            verbose_proxy_logger.info("LDAP sync skipped: a run is already in progress or finished this interval")
            return
        self.lock_held_until = started + self.lease_seconds
        run_ended: Final = asyncio.Event()
        renewal: Final = asyncio.create_task(self._keep_lock(run_ended))
        readers: Final = ThreadPoolExecutor(max_workers=_DIRECTORY_READERS, thread_name_prefix="ldap-sync")
        filter_reader: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ldap-sync-provision")
        try:
            await self._sync(started, readers, filter_reader)
        finally:
            run_ended.set()
            readers.shutdown(wait=False, cancel_futures=True)
            filter_reader.shutdown(wait=False, cancel_futures=True)
            _ = await asyncio.gather(renewal, return_exceptions=True)
            await self._end_lock_at_interval(started)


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
