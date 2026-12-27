import asyncio
import math
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from functools import partial
from threading import Event
from typing import Final, Protocol, TypeVar

from fastapi import Request
from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_proxy_logger
from litellm.constants import APSCHEDULER_MISFIRE_GRACE_TIME
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import LitellmTableNames, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.host.facts import deactivated
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.ldap_directory import (
    DirectoryError,
    DirectoryGroup,
    LDAPConnection,
    normalized_identity,
    read_directory,
    read_disabled_identities,
    read_shared_identities,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.proxy.management_endpoints.scim.scim_v2 import (
    _set_user_keys_blocked,  # pyright: ignore[reportPrivateUsage]  # same key block SCIM deactivation applies
)
from litellm.proxy.management_endpoints.team_endpoints import new_team
from litellm.proxy.management_helpers.audit_logs import create_object_audit_log, is_audit_logging_enabled
from litellm.proxy.management_helpers.team_roster_sync import (
    MembersMissing,
    RosterSync,
    RosterTarget,
    new_team_request_with_defaults,
    sync_team_roster,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.types.proxy.ldap_sync import CronScheduleTrigger, LDAPSyncSettings, ldap_cron_trigger

LDAP_SYNC_JOB_ID: Final = "ldap_team_sync"
LOCK_EXTEND_TTL_SECONDS: Final = 60
LOCK_EXTEND_INTERVAL_SECONDS: Final = 30.0
LDAP_SYNC_ACTOR_NAME: Final = "ldap_sync"
# Bounds the directory lookups one run spends on disabled users, so team rosters still sync within the time budget.
DEACTIVATIONS_PER_RUN: Final = 200
SHARED_CHECK_BATCH: Final = 20


class _UserMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    metadata: Mapping[str, object] | None = None


_ReadT = TypeVar("_ReadT")


class LDAPScheduler(Protocol):
    def add_job(
        self,
        func: Callable[[], Awaitable[None]],
        trigger: CronScheduleTrigger,
        *,
        id: str,
        replace_existing: bool,
        max_instances: int,
        coalesce: bool,
        misfire_grace_time: int,
    ) -> object: ...


def _lease_seconds(trigger: CronScheduleTrigger, now: datetime, fallback_seconds: int) -> int:
    next_fire: Final = trigger.get_next_fire_time(None, now + timedelta(microseconds=1))
    if next_fire is None:
        return max(1, fallback_seconds)
    return max(0, math.floor((next_fire - now).total_seconds()) - 1)


async def _wait_for_stop(stop: asyncio.Event, timeout: float) -> bool:
    try:
        await asyncio.wait_for(stop.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        return False
    return True


async def _matched_users(
    users: UserRepository, identities: Sequence[str], settings: LDAPSyncSettings
) -> tuple[tuple[str, LiteLLM_UserTable], ...]:
    """Each LiteLLM user matching one of the directory ``identities``, paired with its normalized identity."""
    rows: Final = (
        await users.find_by_emails(identities)
        if settings.litellm_match_field == "user_email"
        else await users.find_by_ids(identities)
        if settings.litellm_match_field == "user_id"
        else await users.find_by_sso_ids(identities)
    )
    identified: Final = (
        (
            row.user_email
            if settings.litellm_match_field == "user_email"
            else row.user_id
            if settings.litellm_match_field == "user_id"
            else row.sso_user_id,
            row,
        )
        for row in rows
    )
    return tuple((normalized_identity(identity, settings), row) for identity, row in identified if identity is not None)


async def resolve_user_ids(
    users: UserRepository, group: DirectoryGroup, settings: LDAPSyncSettings
) -> frozenset[str] | DirectoryError:
    matched: Final = await _matched_users(users, group.identities, settings)
    normalized: Final = tuple(identity for identity, _ in matched)
    if len(normalized) != len(frozenset(normalized)):
        return DirectoryError("Multiple LiteLLM users match one LDAP identity")
    expected: Final = frozenset(normalized_identity(identity, settings) for identity in group.identities)
    verbose_proxy_logger.info(
        "LDAP sync team_id=%s matched_users=%d unmatched_users=%d",
        group.team_id,
        len(matched),
        len(expected - frozenset(normalized)),
    )
    return frozenset(row.user_id for _, row in matched)


class LDAPSync:
    def __init__(
        self,
        settings: LDAPSyncSettings,
        prisma_client: PrismaClient,
        pod_lock_manager: PodLockManager,
        user_api_key_cache: UserApiKeyCache,
        proxy_logging_obj: ProxyLogging | None,
        *,
        directory_connection: LDAPConnection | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.directory_connection = directory_connection
        self.settings = settings
        self.trigger = ldap_cron_trigger(settings.schedule)
        self.clock = clock
        self.prisma_client = prisma_client
        self.pod_lock_manager = pod_lock_manager
        self.user_api_key_cache = user_api_key_cache
        self.proxy_logging_obj = proxy_logging_obj
        self.teams = TeamRepository(prisma_client, use_writer=True)
        self.users = UserRepository(prisma_client, use_writer=True)
        # The run in which each still-active user was last left active: its identity is shared with an enabled
        # directory account, the directory could not answer for it, or a dry run only listed it.
        self.left_active_last_run: Mapping[str, int] = {}
        self.deprovision_runs = 0

    async def sync_group(self, group: DirectoryGroup, deadline: float) -> None:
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
                "LDAP sync reached its time budget before updating team_id=%s; retrying next scheduled run",
                group.team_id,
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
            LDAP_SYNC_ACTOR_NAME,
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

    async def _deactivate(self, user: LiteLLM_UserTable) -> None:
        before: Final = _UserMetadata.model_validate(user, from_attributes=True).metadata or {}
        # Keys are blocked first so a failure before the user is marked deactivated is retried on the next run.
        blocked_keys: Final = await _set_user_keys_blocked(user_id=user.user_id, blocked=True)
        metadata: Final = await self.users.deactivate(user.user_id)
        if metadata is None:
            verbose_proxy_logger.warning("LDAP sync skipped user_id=%s: user disappeared", user.user_id)
            return
        await evict_and_broadcast(cache_keys=(user.user_id,), user_api_key_cache=self.user_api_key_cache)
        await create_object_audit_log(
            object_id=user.user_id,
            action="updated",
            litellm_changed_by=None,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
            litellm_proxy_admin_name=LDAP_SYNC_ACTOR_NAME,
            table_name=LitellmTableNames.USER_TABLE_NAME,
            before_value=safe_dumps({"metadata": before}),
            after_value=safe_dumps({"metadata": metadata}),
        )
        verbose_proxy_logger.info(
            "LDAP sync deactivated user_id=%s and blocked %d key(s): directory account is disabled",
            user.user_id,
            blocked_keys,
        )

    async def deprovision_disabled(
        self, identities: frozenset[str], settings: LDAPSyncSettings, deadline: float
    ) -> None:
        matched: Final = await _matched_users(self.users, sorted(identities), self.settings)
        matches_per_identity: Final = Counter(identity for identity, _ in matched)
        pending: Final = tuple((identity, user) for identity, user in matched if not deactivated(user))
        for identity, user in pending:
            if matches_per_identity[identity] > 1:
                verbose_proxy_logger.warning(
                    "LDAP sync left user_id=%s active: multiple LiteLLM users match one disabled LDAP identity",
                    user.user_id,
                )
        unambiguous: Final = tuple(
            (identity, user) for identity, user in pending if matches_per_identity[identity] == 1
        )
        if len(unambiguous) > DEACTIVATIONS_PER_RUN:
            verbose_proxy_logger.warning(
                "LDAP sync found %d disabled users and deactivates %d per run; the rest follow on later runs",
                len(unambiguous),
                DEACTIVATIONS_PER_RUN,
            )
        # Users left active go to the back, so they cannot keep later users out of every run or every dry run.
        candidates: Final = sorted(unambiguous, key=lambda pair: self.left_active_last_run.get(pair[1].user_id, 0))[
            :DEACTIVATIONS_PER_RUN
        ]
        self.deprovision_runs += 1
        still_pending: Final = frozenset(user.user_id for _, user in unambiguous)
        self.left_active_last_run = {
            user_id: run for user_id, run in self.left_active_last_run.items() if user_id in still_pending
        }
        # Small batches, so a slow directory still deactivates the users it already answered for.
        for start in range(0, len(candidates), SHARED_CHECK_BATCH):
            if not await self._deprovision_batch(candidates[start : start + SHARED_CHECK_BATCH], settings, deadline):
                return

    async def _deprovision_batch(
        self, batch: Sequence[tuple[str, LiteLLM_UserTable]], settings: LDAPSyncSettings, deadline: float
    ) -> bool:
        """Deactivate the users of ``batch`` whose identity no enabled account shares. False stops the run."""
        checked: Final = await self._read(
            partial(read_shared_identities, identities=tuple(identity for identity, _ in batch)),
            settings,
            deadline,
        )
        if checked is None:
            return False
        skipped: Final = checked.shared | checked.unanswered
        self.left_active_last_run = {
            **self.left_active_last_run,
            **{
                user.user_id: self.deprovision_runs
                for identity, user in batch
                if self.settings.dry_run or identity in skipped
            },
        }
        for identity, user in batch:
            if identity in checked.unanswered:
                verbose_proxy_logger.warning(
                    "LDAP sync left user_id=%s active: the directory did not answer whether another account "
                    "has the same %s; retrying on a later run",
                    user.user_id,
                    self.settings.user_match_attribute,
                )
                continue
            if identity in checked.shared:
                verbose_proxy_logger.warning(
                    "LDAP sync left user_id=%s active: "
                    "an account the disabled_user_filter does not select has the same %s",
                    user.user_id,
                    self.settings.user_match_attribute,
                )
                continue
            if self.settings.dry_run:
                verbose_proxy_logger.info("LDAP sync dry_run deactivate user_id=%s", user.user_id)
                continue
            if asyncio.get_running_loop().time() >= deadline:
                verbose_proxy_logger.warning(
                    "LDAP sync reached its time budget before deactivating every disabled user; "
                    "retrying next scheduled run"
                )
                return False
            try:
                await self._deactivate(user)
            except Exception as exc:  # noqa: BLE001  # isolate failed users so later users are still deactivated
                verbose_proxy_logger.warning(
                    "LDAP sync failed to deactivate user_id=%s (%s); retrying next scheduled run",
                    user.user_id,
                    type(exc).__name__,
                )
        return True

    async def _read(
        self,
        reader: Callable[[LDAPSyncSettings, LDAPConnection | None, Event], _ReadT | DirectoryError],
        settings: LDAPSyncSettings,
        deadline: float,
    ) -> _ReadT | None:
        cancellation: Final = Event()
        try:
            # Only the read is cancelled on timeout; it performs no writes.
            snapshot: Final = await asyncio.wait_for(
                asyncio.to_thread(reader, settings, self.directory_connection, cancellation),
                timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
            )
        except asyncio.TimeoutError:
            verbose_proxy_logger.warning("LDAP sync timed out reading the directory; retrying next scheduled run")
            return None
        finally:
            cancellation.set()
        if isinstance(snapshot, DirectoryError):
            verbose_proxy_logger.warning("LDAP sync aborted: %s", snapshot.reason)
            return None
        return snapshot

    async def _sync(self, *, lease_seconds: int, time_budget_seconds: float) -> None:
        loop: Final = asyncio.get_running_loop()
        deadline: Final = loop.time() + time_budget_seconds
        directory_settings: Final = self.settings.model_copy(
            update={"timeout_seconds": min(self.settings.timeout_seconds, max(1, lease_seconds // 4))}
        )
        snapshot: Final = await self._read(read_directory, directory_settings, deadline)
        if snapshot is None:
            return
        if self.settings.disabled_user_filter is not None:
            # Disabled users get at most half of what is left, so team rosters still sync in the same run.
            disabled_deadline: Final = loop.time() + (deadline - loop.time()) / 2
            disabled: Final = await self._read(read_disabled_identities, directory_settings, disabled_deadline)
            if disabled:
                try:
                    await self.deprovision_disabled(disabled, directory_settings, disabled_deadline)
                except Exception as exc:  # noqa: BLE001  # a failed user lookup must not stop the roster sync
                    verbose_proxy_logger.warning(
                        "LDAP sync failed to deactivate disabled users (%s); retrying next scheduled run",
                        type(exc).__name__,
                    )
        for group in snapshot:
            # Stop between teams rather than cancelling a team's write midway.
            if loop.time() >= deadline:
                verbose_proxy_logger.warning(
                    "LDAP sync reached its time budget; remaining groups retry next scheduled run"
                )
                return
            if isinstance(group, DirectoryError):
                verbose_proxy_logger.warning("LDAP sync skipped group_dn=%s: %s", group.group_dn, group.reason)
                continue
            try:
                await self.sync_group(group, deadline)
            except Exception as exc:  # noqa: BLE001  # isolate failed groups so later groups can still synchronize
                verbose_proxy_logger.warning(
                    "LDAP sync failed team_id=%s (%s); retrying next scheduled run", group.team_id, type(exc).__name__
                )

    async def _renew_lock(
        self, initial_wait: float, original_expiry: float, stop: asyncio.Event, extended: asyncio.Event
    ) -> None:
        if await _wait_for_stop(stop, initial_wait):
            return
        loop: Final = asyncio.get_running_loop()
        while not stop.is_set():
            if not await self.pod_lock_manager.extend_lock(
                LDAP_SYNC_JOB_ID,
                ttl=max(LOCK_EXTEND_TTL_SECONDS, math.ceil(original_expiry - loop.time())),
            ):
                return
            extended.set()
            if await _wait_for_stop(stop, LOCK_EXTEND_INTERVAL_SECONDS):
                return

    async def run(self) -> None:
        lease_seconds: Final = _lease_seconds(self.trigger, self.clock(), self.settings.max_run_seconds * 2)
        if lease_seconds <= 0:
            return
        if (
            await self.pod_lock_manager.acquire_lock(
                cronjob_id=LDAP_SYNC_JOB_ID,
                ttl=lease_seconds,
                allow_reentrant=False,
            )
            is not True
        ):
            return
        # The lock is left to expire before the next cron tick, so one replica syncs per occurrence,
        # while a renewal task keeps it alive if an in-flight write outlives a short lease.
        loop: Final = asyncio.get_running_loop()
        original_expiry: Final = loop.time() + lease_seconds
        time_budget_seconds: Final = min(self.settings.max_run_seconds, lease_seconds / 2)
        stop_renewal: Final = asyncio.Event()
        extended: Final = asyncio.Event()
        renewer: Final = asyncio.create_task(
            self._renew_lock(lease_seconds / 2, original_expiry, stop_renewal, extended)
        )
        try:
            await self._sync(lease_seconds=lease_seconds, time_budget_seconds=time_budget_seconds)
        finally:
            stop_renewal.set()
            await renewer
            if extended.is_set():
                remaining: Final = math.floor(original_expiry - loop.time())
                if remaining > 0:
                    await self.pod_lock_manager.extend_lock(LDAP_SYNC_JOB_ID, ttl=remaining)
                else:
                    await self.pod_lock_manager.release_lock(LDAP_SYNC_JOB_ID)


class _EnabledFlag(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    enabled: bool = False


def ldap_sync_settings(general_settings: Mapping[str, object]) -> LDAPSyncSettings | None:
    """The validated ``ldap_sync`` settings when the sync is enabled; a disabled block is not validated further."""
    raw: Final = general_settings.get("ldap_sync")
    if raw is None or not _EnabledFlag.model_validate(raw).enabled:
        return None
    return LDAPSyncSettings.model_validate(raw)


def _audit_entries_are_written() -> bool:
    from litellm.proxy.proxy_server import premium_user

    return premium_user is True and is_audit_logging_enabled()


def initialize_ldap_sync(
    scheduler: LDAPScheduler,
    settings: LDAPSyncSettings,
    prisma_client: PrismaClient,
    pod_lock_manager: PodLockManager,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    if pod_lock_manager.redis_cache is None:
        raise ValueError("ldap_sync requires shared Redis for cross-worker coordination")
    if settings.disabled_user_filter is not None and not _audit_entries_are_written():
        verbose_proxy_logger.warning(
            "LDAP sync will deactivate disabled users without writing audit log entries, because audit logging is "
            "off. Audit logging needs an enterprise license and litellm_settings.store_audit_logs: true"
        )
    trigger: Final = ldap_cron_trigger(settings.schedule)
    job: Final = LDAPSync(settings, prisma_client, pod_lock_manager, user_api_key_cache, proxy_logging_obj)
    scheduler.add_job(
        job.run,
        trigger,
        id=LDAP_SYNC_JOB_ID,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=APSCHEDULER_MISFIRE_GRACE_TIME,
    )
