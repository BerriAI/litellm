from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Final, cast

import pytest

from litellm.proxy.db.health_check_latest import LatestHealthCheckRow
from litellm.proxy.db.postgres_shared_health_check import (
    HealthCheckOutcome,
    PostgresSharedHealthCheck,
    endpoints_from_latest_checks,
    with_own_deployments_covered,
)

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

NOW: Final = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
MODEL_LIST: Final[list[Mapping[str, object]]] = [
    {"model_name": "image", "litellm_params": {"model": "gemini/image-model"}, "model_info": {"id": "image-1"}},
    {"model_name": "chat", "litellm_params": {"model": "openai/chat-model"}, "model_info": {"id": "chat-1"}},
]


def _saved_check(model_id: str, status: str, *, checked_at: datetime, **fields: object) -> dict[str, object]:
    return {
        "health_check_id": f"{model_id}-{checked_at.isoformat()}",
        "model_name": model_id,
        "model_id": model_id,
        "status": status,
        "checked_at": checked_at,
        "created_at": checked_at,
        "updated_at": checked_at,
        **fields,
    }


class _ScriptedDatabase:
    """Answers the job runner and the latest-check read the way Postgres would for one due run."""

    def __init__(
        self, *, wins_the_run: bool, saved_checks: tuple[dict[str, object], ...] = (), read_fails: bool = False
    ) -> None:
        self.wins_the_run = wins_the_run
        self.saved_checks = saved_checks
        self.read_fails = read_fails
        self.db = self

    @asynccontextmanager
    async def tx(self, timeout: timedelta) -> AsyncIterator["_ScriptedDatabase"]:
        yield self

    async def query_raw(self, sql: str, *args: object) -> list[dict[str, object]]:
        if "pg_try_advisory_xact_lock" in sql:
            return [{"locked": self.wins_the_run}]
        if "SELECT now()" in sql:
            return [
                {
                    "now": NOW,
                    "group_running": False,
                    "job_running": False,
                    "last_finished_at": None,
                    "last_scheduled_for": None,
                }
            ]
        if "'RUNNING', \"claimed_by\"" in sql:
            return [{"id": args[0], "job_name": "background_health_check"}]
        if "LiteLLM_HealthCheckTable" in sql:
            if self.read_fails:
                raise ConnectionError("database unreachable")
            return list(self.saved_checks)
        return []

    async def execute_raw(self, sql: str, *args: object) -> int:
        if 'SET "status" = $3' in sql:
            self.wins_the_run = False
        return 1

    def client(self) -> "PrismaClient":
        return cast("PrismaClient", self)  # cast-ok: the code under test only reaches the client through .db


class _Pod:
    def __init__(self) -> None:
        self.probes = 0
        self.probed: tuple[str, ...] = ()
        self.saves: tuple[tuple[object, ...], ...] = ()
        self.shared: Final = PostgresSharedHealthCheck(lambda: 300.0)

    async def probe(self, model_list: Sequence[Mapping[str, object]]) -> HealthCheckOutcome:
        self.probes += 1
        self.probed = tuple(str(deployment["model_name"]) for deployment in model_list)
        return [{"model": "openai/chat-model", "model_id": "chat-1"}], [], {}

    async def save(self, healthy: object, unhealthy: object, checked_by: str) -> bool:
        self.saves = (*self.saves, (healthy, unhealthy, checked_by))
        return True

    async def cycle(self, database: _ScriptedDatabase) -> HealthCheckOutcome:
        return await self.shared.run_cycle(
            database.client(), MODEL_LIST, details=True, probe=self.probe, save=self.save
        )


async def test_the_pod_that_claims_the_interval_probes_once_and_saves_what_it_found_for_the_others() -> None:
    pod: Final = _Pod()
    outcome: Final = await pod.cycle(_ScriptedDatabase(wins_the_run=True))

    probed: Final = [{"model": "openai/chat-model", "model_id": "chat-1"}]
    assert pod.probes == 1
    assert outcome == (probed, [], {})
    assert pod.saves == ((probed, [], pod.shared.worker_id),)


async def test_a_pod_that_loses_the_interval_never_probes_and_reports_what_the_winner_saved() -> None:
    recent: Final = datetime.now(timezone.utc) - timedelta(seconds=30)
    database: Final = _ScriptedDatabase(
        wins_the_run=False,
        saved_checks=(
            _saved_check("chat-1", "healthy", checked_at=recent),
            _saved_check(
                "image-1",
                "unhealthy",
                checked_at=recent,
                error_message="quota exceeded",
                details={"exception_status": 429},
            ),
        ),
    )
    pod: Final = _Pod()
    outcome: Final = await pod.cycle(database)

    assert pod.probes == 0
    assert pod.saves == ()
    assert outcome == (
        [{"model": "openai/chat-model", "model_id": "chat-1"}],
        [{"model": "gemini/image-model", "model_id": "image-1", "error": "quota exceeded", "exception_status": 429}],
        {},
    )


async def test_a_pod_that_loses_the_interval_probes_only_the_deployments_nobody_saved_a_verdict_for() -> None:
    recent: Final = datetime.now(timezone.utc) - timedelta(seconds=30)
    database: Final = _ScriptedDatabase(
        wins_the_run=False,
        saved_checks=(
            _saved_check(
                "image-1", "unhealthy", checked_at=recent, error_message="quota", details={"exception_status": 429}
            ),
        ),
    )
    pod: Final = _Pod()
    outcome: Final = await pod.cycle(database)

    assert pod.probed == ("chat",)
    assert pod.saves == ()
    assert outcome == (
        [{"model": "openai/chat-model", "model_id": "chat-1"}],
        [{"model": "gemini/image-model", "model_id": "image-1", "error": "quota", "exception_status": 429}],
        {},
    )


async def test_a_pod_that_loses_the_interval_probes_a_deployment_whose_verdict_nobody_has_confirmed_lately() -> None:
    now: Final = datetime.now(timezone.utc)
    database: Final = _ScriptedDatabase(
        wins_the_run=False,
        saved_checks=(
            _saved_check("chat-1", "healthy", checked_at=now - timedelta(minutes=20)),
            _saved_check(
                "image-1", "healthy", checked_at=now - timedelta(minutes=50), updated_at=now - timedelta(seconds=30)
            ),
        ),
    )
    pod: Final = _Pod()
    outcome: Final = await pod.cycle(database)

    assert pod.probed == ("chat",)
    assert outcome == (
        [{"model": "gemini/image-model", "model_id": "image-1"}, {"model": "openai/chat-model", "model_id": "chat-1"}],
        [],
        {},
    )


async def test_results_shared_by_a_pod_with_other_deployments_are_narrowed_to_this_pod_and_the_rest_probed() -> None:
    pod: Final = _Pod()
    other_pods_results: Final[HealthCheckOutcome] = (
        [{"model": "gemini/image-model", "model_id": "image-1"}, {"model": "openai/chat-model", "model_id": "chat-9"}],
        [{"model": "openai/other", "model_id": "other-9", "error": "down", "exception_status": 500}],
        {},
    )

    outcome: Final = await with_own_deployments_covered(MODEL_LIST, other_pods_results, pod.probe)

    assert pod.probed == ("chat",)
    assert outcome == (
        [{"model": "gemini/image-model", "model_id": "image-1"}, {"model": "openai/chat-model", "model_id": "chat-1"}],
        [],
        {},
    )


async def test_a_pod_that_cannot_read_the_saved_checks_probes_every_deployment_itself() -> None:
    pod: Final = _Pod()
    outcome: Final = await pod.cycle(_ScriptedDatabase(wins_the_run=False, read_fails=True))
    assert outcome == ([{"model": "openai/chat-model", "model_id": "chat-1"}], [], {})
    assert pod.probed == ("image", "chat")
    assert pod.saves == ()


@pytest.mark.parametrize("first_cycle", ["read_fails", "nothing_saved"])
async def test_a_verdict_saved_before_this_pod_probed_for_itself_is_not_counted_as_a_new_failure(
    first_cycle: str,
) -> None:
    pod: Final = _Pod()
    saved_before_the_local_probe: Final = datetime.now(timezone.utc) - timedelta(seconds=30)
    await pod.cycle(_ScriptedDatabase(wins_the_run=False, read_fails=first_cycle == "read_fails"))

    await pod.cycle(
        _ScriptedDatabase(
            wins_the_run=False,
            saved_checks=(
                _saved_check("chat-1", "unhealthy", checked_at=saved_before_the_local_probe),
                _saved_check("image-1", "unhealthy", checked_at=saved_before_the_local_probe),
            ),
        )
    )

    assert pod.probes == 1
    assert pod.shared.reused_already_counted_verdicts is True


def _row(model_id: str, status: str, checked_at: datetime, **fields: object) -> LatestHealthCheckRow:
    return LatestHealthCheckRow.model_validate(_saved_check(model_id, status, checked_at=checked_at, **fields))


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            (_row("chat-1", "healthy", NOW),),
            ([{"model": "openai/chat-model", "model_id": "chat-1"}], []),
            id="a-deployment-nobody-has-checked-is-in-neither-list",
        ),
        pytest.param(
            (_row("chat-1", "healthy", NOW - timedelta(hours=3)), _row("image-1", "healthy", NOW)),
            ([{"model": "gemini/image-model", "model_id": "image-1"}], []),
            id="a-check-older-than-the-cutoff-is-not-trusted",
        ),
        pytest.param(
            (_row("chat-1", "unhealthy", NOW, error_message="boom"),),
            ([], [{"model": "openai/chat-model", "model_id": "chat-1", "error": "boom", "exception_status": 500}]),
            id="a-failure-saved-without-a-status-code-counts-as-a-500",
        ),
        pytest.param(
            (_row("chat-1", "unhealthy", NOW - timedelta(minutes=5)), _row("chat-1", "healthy", NOW)),
            ([{"model": "openai/chat-model", "model_id": "chat-1"}], []),
            id="the-newest-check-of-a-deployment-wins",
        ),
        pytest.param(
            (_row("retired-1", "healthy", NOW),),
            ([], []),
            id="a-check-of-a-deployment-this-pod-does-not-serve-is-ignored",
        ),
    ],
)
def test_endpoints_from_latest_checks(
    rows: tuple[LatestHealthCheckRow, ...], expected: tuple[list[object], list[object]]
) -> None:
    assert endpoints_from_latest_checks(MODEL_LIST, rows, details=True, not_before=NOW - timedelta(hours=1)) == expected
