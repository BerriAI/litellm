from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Final, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.constants import DEFAULT_SHARED_HEALTH_CHECK_LOCK_TTL
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.db.health_check_latest import LatestHealthCheckRow, query_latest_health_checks
from litellm.proxy.db.scheduled_job_runs import IntervalSchedule, JobResult, ScheduledJob, ScheduledJobRunner
from litellm.proxy.health_check import clean_endpoint_data

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

BACKGROUND_HEALTH_CHECK_JOB_NAME: Final = "background_health_check"

Endpoints: TypeAlias = list[Mapping[str, object]]
HealthCheckOutcome: TypeAlias = tuple[Endpoints, Endpoints, dict[str, object]]
Probe: TypeAlias = Callable[[Sequence[Mapping[str, object]]], Awaitable[HealthCheckOutcome]]
Save: TypeAlias = Callable[[Endpoints, Endpoints, str], Awaitable[bool]]


def _deployment_id(deployment: Mapping[str, object]) -> str | None:
    info: Final = as_str_mapping(deployment.get("model_info"))
    model_id: Final = info.get("id") if info is not None else None
    return str(model_id) if model_id else None


def _exception_status(row: LatestHealthCheckRow) -> int:
    status: Final = row.details.get("exception_status") if isinstance(row.details, dict) else None
    return status if isinstance(status, int) else 500


def endpoints_from_latest_checks(
    model_list: Sequence[Mapping[str, object]],
    rows: Sequence[LatestHealthCheckRow],
    *,
    details: bool,
    not_before: datetime,
) -> tuple[Endpoints, Endpoints]:
    """
    Rebuild this pod's healthy and unhealthy endpoints from the newest saved check of each deployment.

    A deployment whose newest check was last confirmed before not_before, or that was never checked, is left out of
    both lists, so a pod never routes on a verdict the fleet has stopped refreshing.
    """
    newest: Final[Mapping[str, LatestHealthCheckRow]] = {
        row.model_id: row
        for row in sorted(rows, key=lambda row: row.checked_at)
        if row.model_id and row.updated_at >= not_before
    }
    saved: Final = [
        (row, {**clean_endpoint_data(params, details), "model_id": model_id})
        for deployment in model_list
        if (model_id := _deployment_id(deployment)) is not None
        and (row := newest.get(model_id)) is not None
        and (params := as_str_mapping(deployment.get("litellm_params"))) is not None
    ]
    healthy: Final[Endpoints] = [endpoint for row, endpoint in saved if row.status == "healthy"]
    unhealthy: Final[Endpoints] = [
        {**endpoint, "error": row.error_message, "exception_status": _exception_status(row)}
        for row, endpoint in saved
        if row.status != "healthy"
    ]
    return healthy, unhealthy


async def with_own_deployments_covered(
    model_list: Sequence[Mapping[str, object]], shared: HealthCheckOutcome, probe: Probe
) -> HealthCheckOutcome:
    """
    Another pod's results narrowed to this pod's deployments, with the ones that pod did not cover probed here.

    Pods can resolve the same config to different deployments, for example a per-region api_base, and a deployment
    only this pod has would otherwise never be health checked.
    """
    healthy, unhealthy, exceptions = shared
    own_ids: Final = {_deployment_id(deployment) for deployment in model_list}
    own_healthy: Final = [endpoint for endpoint in healthy if endpoint.get("model_id") in own_ids]
    own_unhealthy: Final = [endpoint for endpoint in unhealthy if endpoint.get("model_id") in own_ids]
    shared_ids: Final = {endpoint.get("model_id") for endpoint in (*own_healthy, *own_unhealthy)}
    unshared: Final = [deployment for deployment in model_list if _deployment_id(deployment) not in shared_ids]
    if not unshared:
        return own_healthy, own_unhealthy, exceptions
    probed_healthy, probed_unhealthy, probed_exceptions = await probe(unshared)
    return [*own_healthy, *probed_healthy], [*own_unhealthy, *probed_unhealthy], {**exceptions, **probed_exceptions}


class PostgresSharedHealthCheck:
    """
    Runs the background health check on one pod per interval, fleet-wide, using Postgres alone.

    Every pod ticks the same lease-based scheduled job. The pod that claims an occurrence probes the deployments and
    saves the verdicts to LiteLLM_HealthCheckTable before the run is marked finished. Every other pod reads those
    verdicts back instead of probing.
    """

    def __init__(self, interval_seconds: Callable[[], float]) -> None:
        self._interval_seconds = interval_seconds
        self._save: Save | None = None
        self._probe: Probe | None = None
        self._model_list: Sequence[Mapping[str, object]] = ()
        self._outcome: HealthCheckOutcome | None = None
        self._newest_counted_confirmation: datetime | None = None
        self.reused_already_counted_verdicts = False
        self._runner = ScheduledJobRunner(
            ScheduledJob(
                name=BACKGROUND_HEALTH_CHECK_JOB_NAME,
                lock_group=BACKGROUND_HEALTH_CHECK_JOB_NAME,
                schedule=lambda: IntervalSchedule(seconds=self._interval_seconds()),
                lease=self._lease,
                run=self._probe_and_save,
            )
        )

    def _lease(self) -> timedelta:
        return timedelta(seconds=max(self._interval_seconds(), DEFAULT_SHARED_HEALTH_CHECK_LOCK_TTL))

    @property
    def worker_id(self) -> str:
        return self._runner.worker_id

    async def _probe_and_save(self, _prisma_client: "PrismaClient") -> JobResult:
        if self._probe is None or self._save is None:
            return "FAILED"
        healthy, unhealthy, exceptions = await self._probe(self._model_list)
        self._outcome = (healthy, unhealthy, exceptions)
        saved: Final = await self._save(healthy, unhealthy, self.worker_id)
        return "SUCCEEDED" if saved else "FAILED"

    async def run_cycle(
        self,
        prisma_client: "PrismaClient",
        model_list: Sequence[Mapping[str, object]],
        *,
        details: bool,
        probe: Probe,
        save: Save,
    ) -> HealthCheckOutcome:
        """
        This cycle's results: probed here when this pod claimed the occurrence, otherwise read from Postgres.

        A deployment with no verdict confirmed within one interval plus one lease is probed here, which covers a pod
        whose deployments differ from the claiming pod's.

        When the saved verdicts cannot be read, every deployment is probed here, so a database outage never hides a
        provider outage.
        """
        self._probe, self._save, self._outcome, self._model_list = probe, save, None, model_list
        self.reused_already_counted_verdicts = False
        try:
            await self._runner.tick(prisma_client)
        finally:
            self._probe, self._save, self._model_list = None, None, ()
        if self._outcome is not None:
            self._newest_counted_confirmation = datetime.now(timezone.utc)
            return self._outcome
        try:
            rows: Final = await query_latest_health_checks(prisma_client)
        except Exception as e:  # noqa: BLE001 - the next cycle reads again
            verbose_proxy_logger.warning(
                "Could not read shared health check results from Postgres, probing here instead: %s", e
            )
            probed_here: Final = await probe(model_list)
            self._newest_counted_confirmation = datetime.now(timezone.utc)
            return probed_here
        not_before: Final = datetime.now(timezone.utc) - timedelta(seconds=self._interval_seconds()) - self._lease()
        healthy, unhealthy = endpoints_from_latest_checks(model_list, rows, details=details, not_before=not_before)
        own_ids: Final = {_deployment_id(deployment) for deployment in model_list}
        newest_confirmation: Final = max(
            (row.updated_at for row in rows if row.model_id in own_ids and row.updated_at >= not_before), default=None
        )
        if newest_confirmation is None:
            all_probed_here: Final = await with_own_deployments_covered(model_list, (healthy, unhealthy, {}), probe)
            self._newest_counted_confirmation = datetime.now(timezone.utc)
            return all_probed_here
        else:
            counted: Final = self._newest_counted_confirmation
            self.reused_already_counted_verdicts = counted is not None and newest_confirmation <= counted
            self._newest_counted_confirmation = (
                newest_confirmation if counted is None else max(counted, newest_confirmation)
            )
        return await with_own_deployments_covered(model_list, (healthy, unhealthy, {}), probe)
