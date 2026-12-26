from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Final

import psycopg
import pytest
from integration._support.database import scratch_database
from integration._support.prisma_clients import connected_proxy_prisma

from litellm.proxy.db.postgres_shared_health_check import HealthCheckOutcome, PostgresSharedHealthCheck
from litellm.proxy.health_endpoints._health_endpoints import save_background_health_checks_to_db

_MIGRATIONS: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/migrations"
_MODEL_LIST: Final[list[dict[str, object]]] = [
    {"model_name": "image", "litellm_params": {"model": "openai/image-model"}, "model_info": {"id": "image-1"}},
    {"model_name": "chat", "litellm_params": {"model": "openai/chat-model"}, "model_info": {"id": "chat-1"}},
]


async def _rate_limited_image_and_healthy_chat(_model_list: object = None) -> HealthCheckOutcome:
    return (
        [{"model": "openai/chat-model", "model_id": "chat-1"}],
        [{"model": "openai/image-model", "model_id": "image-1", "error": "rate limited", "exception_status": 429}],
        {},
    )


async def _must_not_probe(_model_list: object) -> HealthCheckOutcome:
    raise AssertionError("the pod that lost the interval sent its own probe")


async def test_a_pod_that_loses_the_interval_reports_the_unhealthy_verdict_and_status_code_the_winner_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with scratch_database("shared_health_check") as url:
        monkeypatch.setenv("DATABASE_URL", url)
        with psycopg.connect(url, autocommit=True) as setup:
            for migration in ("*_add_health_check_table", "*_scheduled_job_runs"):
                setup.execute(next(_MIGRATIONS.glob(f"{migration}/migration.sql")).read_text())
        async with connected_proxy_prisma(url) as winner, connected_proxy_prisma(url) as loser:
            started: Final = datetime.now(timezone.utc).timestamp()
            won: Final = await PostgresSharedHealthCheck(lambda: 300.0).run_cycle(
                winner,
                _MODEL_LIST,
                details=True,
                probe=_rate_limited_image_and_healthy_chat,
                save=lambda healthy, unhealthy, checked_by: save_background_health_checks_to_db(
                    winner, _MODEL_LIST, healthy, unhealthy, started, checked_by=checked_by
                ),
            )
            reused: Final = await PostgresSharedHealthCheck(lambda: 300.0).run_cycle(
                loser,
                _MODEL_LIST,
                details=True,
                probe=_must_not_probe,
                save=partial(save_background_health_checks_to_db, loser, _MODEL_LIST),
            )

    assert won == await _rate_limited_image_and_healthy_chat()
    assert reused == (
        [{"model": "openai/chat-model", "model_id": "chat-1"}],
        [{"model": "openai/image-model", "model_id": "image-1", "error": "rate limited", "exception_status": 429}],
        {},
    )


async def test_a_verdict_confirmed_again_is_marked_fresh_without_adding_a_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    healthy, unhealthy, _ = await _rate_limited_image_and_healthy_chat()
    with scratch_database("shared_health_check_refresh") as url:
        monkeypatch.setenv("DATABASE_URL", url)
        with psycopg.connect(url, autocommit=True) as setup:
            setup.execute(next(_MIGRATIONS.glob("*_add_health_check_table/migration.sql")).read_text())
        async with connected_proxy_prisma(url) as pod:
            started: Final = datetime.now(timezone.utc).timestamp()
            first: Final = await save_background_health_checks_to_db(
                pod, _MODEL_LIST, healthy, unhealthy, started, refresh_unchanged=True
            )
            with psycopg.connect(url, autocommit=True) as age:
                age.execute("""UPDATE "LiteLLM_HealthCheckTable" SET "updated_at" = "updated_at" - interval '10 minutes'""")
            second: Final = await save_background_health_checks_to_db(
                pod, _MODEL_LIST, healthy, unhealthy, started, refresh_unchanged=True
            )
        with psycopg.connect(url, autocommit=True) as read:
            rows: Final = read.execute(
                """SELECT "model_id", now() - "updated_at" < interval '1 minute' FROM "LiteLLM_HealthCheckTable" ORDER BY 1"""
            ).fetchall()

    assert (first, second) == (True, True)
    assert rows == [("chat-1", True), ("image-1", True)]
