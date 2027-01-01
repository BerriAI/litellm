"""Behavior pins for proxy_server background health-check helpers.

Pins covered:
- ``_get_process_rss_mb``
- ``_rss_mb_for_log``
- ``_run_direct_health_check_with_instrumentation``
- ``_schedule_background_health_check_db_save``
- ``_get_endpoint_exception_status``
- ``_write_health_state_to_router_cache``
- ``_adaptive_router_flusher_loop``
- ``_run_background_health_check``
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final, NoReturn
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from fastapi import Response
from pydantic import TypeAdapter

import litellm
from litellm.types.router import AllowedFailsPolicy
from litellm.caching.redis_cache import RedisCache
from litellm.constants import BACKGROUND_HEALTH_CHECK_DB_SAVE_JOB_NAME, DEFAULT_SHARED_HEALTH_CHECK_TTL
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.health_endpoints._health_endpoints import health_endpoint
from litellm.proxy.proxy_server import (
    _adaptive_router_flusher_loop,
    _get_endpoint_exception_status,
    _get_process_rss_mb,
    _rss_mb_for_log,
    _run_background_health_check,
    _run_direct_health_check_with_instrumentation,
    _schedule_background_health_check_db_save,
    _write_health_state_to_router_cache,
)
from litellm.router_api import RouterSettings

from .conftest import normalize

# ---------------------------------------------------------------------------
# _get_process_rss_mb
# ---------------------------------------------------------------------------


def test_get_process_rss_mb_returns_positive_float():
    value = _get_process_rss_mb()
    assert value is not None
    assert normalize(
        {
            "value_present": value is not None,
            "value_type": type(value).__name__,
            "positive": value > 0,
        }
    ) == {
        "value_present": True,
        "value_type": "float",
        "positive": True,
    }


def test_get_process_rss_mb_returns_none_when_resource_raises(monkeypatch):
    import resource

    def _boom(*_args, **_kwargs):
        raise OSError("nope")

    monkeypatch.setattr(resource, "getrusage", _boom)
    assert _get_process_rss_mb() is None


# ---------------------------------------------------------------------------
# _rss_mb_for_log
# ---------------------------------------------------------------------------


def test_rss_mb_for_log_formats_numeric_value(monkeypatch):
    monkeypatch.setattr(proxy_server, "_get_process_rss_mb", lambda: 100.5)
    result = _rss_mb_for_log()
    assert normalize(
        {
            "format": result,
            "is_string": isinstance(result, str),
            "contains_mb": "100.50" in result,
        }
    ) == {
        "format": "100.50",
        "is_string": True,
        "contains_mb": True,
    }


def test_rss_mb_for_log_unknown_when_rss_missing(monkeypatch):
    monkeypatch.setattr(proxy_server, "_get_process_rss_mb", lambda: None)
    assert _rss_mb_for_log() == "unknown"


# ---------------------------------------------------------------------------
# _run_direct_health_check_with_instrumentation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_direct_health_check_with_instrumentation_returns_results(
    monkeypatch,
):
    expected = (["healthy_ep"], ["unhealthy_ep"], {"m1": Exception("boom")})

    async def _fake_perform(model_list, details, max_concurrency, **kwargs):
        return expected

    monkeypatch.setattr(proxy_server, "perform_health_check", _fake_perform)
    monkeypatch.setattr(
        proxy_server,
        "health_check_filter_kwargs_from_general_settings",
        lambda _gs: {},
    )

    healthy, unhealthy, exceptions = await _run_direct_health_check_with_instrumentation(
        model_list=[{"model_name": "gpt-4"}],
        details=False,
        max_concurrency=1,
        instrumentation_context={"source": "test"},
    )

    assert normalize(
        {
            "healthy": healthy,
            "unhealthy": unhealthy,
            "exception_keys": list(exceptions.keys()),
        }
    ) == {
        "healthy": ["healthy_ep"],
        "unhealthy": ["unhealthy_ep"],
        "exception_keys": ["m1"],
    }


@pytest.mark.asyncio
async def test_run_direct_health_check_raises_non_kwarg_typeerror(monkeypatch):
    async def _boom(model_list, details, max_concurrency, **kwargs):
        raise TypeError("totally unrelated")

    monkeypatch.setattr(proxy_server, "perform_health_check", _boom)
    monkeypatch.setattr(
        proxy_server,
        "health_check_filter_kwargs_from_general_settings",
        lambda _gs: {},
    )

    with pytest.raises(TypeError):
        await _run_direct_health_check_with_instrumentation(
            model_list=[],
            details=False,
            max_concurrency=1,
            instrumentation_context={},
        )


# ---------------------------------------------------------------------------
# _schedule_background_health_check_db_save
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_schedule_background_health_check_db_save_creates_task(monkeypatch):
    captured = {}

    async def _fake_save(
        prisma_client,
        model_list,
        healthy,
        unhealthy,
        start_time,
        checked_by,
    ):
        captured["prisma_client"] = prisma_client
        captured["model_list"] = model_list
        captured["healthy"] = healthy
        captured["unhealthy"] = unhealthy
        captured["checked_by"] = checked_by

    import litellm.proxy.health_endpoints._health_endpoints as he

    monkeypatch.setattr(he, "save_background_health_checks_to_db", _fake_save)

    prisma_client = MagicMock()
    shared_manager = SimpleNamespace(pod_id="pod-xyz")

    _schedule_background_health_check_db_save(
        prisma_client=prisma_client,
        shared_health_manager=shared_manager,
        model_list=[{"model_name": "gpt-4"}],
        healthy_endpoints=[{"model_id": "h1"}],
        unhealthy_endpoints=[{"model_id": "u1"}],
    )

    await asyncio.sleep(0)

    assert normalize(
        {
            "prisma_present": captured.get("prisma_client") is prisma_client,
            "checked_by": captured.get("checked_by"),
            "healthy": captured.get("healthy"),
            "unhealthy": captured.get("unhealthy"),
        }
    ) == {
        "prisma_present": True,
        "checked_by": "pod-xyz",
        "healthy": [{"model_id": "h1"}],
        "unhealthy": [{"model_id": "u1"}],
    }


def test_schedule_background_health_check_db_save_noop_when_prisma_none():
    _schedule_background_health_check_db_save(
        prisma_client=None,
        shared_health_manager=None,
        model_list=[],
        healthy_endpoints=[],
        unhealthy_endpoints=[],
    )


@pytest.mark.asyncio
async def test_schedule_background_health_check_db_save_invalid_no_event_loop_raises(
    monkeypatch,
):
    async def _fake_save(*_args, **_kwargs):
        return None

    import litellm.proxy.health_endpoints._health_endpoints as he

    monkeypatch.setattr(he, "save_background_health_checks_to_db", _fake_save)

    def _broken_create_task(_coro):
        raise RuntimeError("no running event loop")

    monkeypatch.setattr(asyncio, "create_task", _broken_create_task)

    with pytest.raises(RuntimeError):
        _schedule_background_health_check_db_save(
            prisma_client=MagicMock(),
            shared_health_manager=None,
            model_list=[],
            healthy_endpoints=[],
            unhealthy_endpoints=[],
        )


def _lock_manager(redis_cache, acquired):
    manager = MagicMock()
    manager.redis_cache = redis_cache
    manager.acquire_lock = AsyncMock(return_value=acquired)
    manager.release_lock = AsyncMock()
    return manager


def _capture_saves(monkeypatch, persisted=True):
    saves = []

    async def _fake_save(*_args, **kwargs):
        saves.append(kwargs)
        return persisted

    import litellm.proxy.health_endpoints._health_endpoints as he

    monkeypatch.setattr(he, "save_background_health_checks_to_db", _fake_save)
    return saves


def _cancel_during_save(monkeypatch):
    async def _fake_save(*_args, **_kwargs):
        raise asyncio.CancelledError()

    import litellm.proxy.health_endpoints._health_endpoints as he

    monkeypatch.setattr(he, "save_background_health_checks_to_db", _fake_save)


def _schedule_with(lock_manager):
    _schedule_background_health_check_db_save(
        prisma_client=MagicMock(),
        shared_health_manager=None,
        model_list=[],
        healthy_endpoints=[],
        unhealthy_endpoints=[],
        pod_lock_manager=lock_manager,
        lock_ttl=300,
    )


@pytest.mark.asyncio
async def test_schedule_background_health_check_db_save_skips_a_window_another_pod_persisted(monkeypatch):
    saves = _capture_saves(monkeypatch)
    lock_manager = _lock_manager(redis_cache=MagicMock(), acquired=False)

    _schedule_with(lock_manager)
    await asyncio.sleep(0)

    assert saves == []


@pytest.mark.asyncio
async def test_schedule_background_health_check_db_save_holds_the_window_lock_for_the_whole_interval(monkeypatch):
    """The lock is the "saved this window" marker: never reentrant, TTL = interval, and never released."""
    saves = _capture_saves(monkeypatch)
    lock_manager = _lock_manager(redis_cache=MagicMock(), acquired=True)

    _schedule_with(lock_manager)
    await asyncio.sleep(0)

    assert normalize(
        {
            "saves": len(saves),
            "lock_request": lock_manager.acquire_lock.await_args.kwargs,
            "released": lock_manager.release_lock.await_count,
        }
    ) == {
        "saves": 1,
        "lock_request": {
            "cronjob_id": BACKGROUND_HEALTH_CHECK_DB_SAVE_JOB_NAME,
            "ttl": 300,
            "allow_reentrant": False,
        },
        "released": 0,
    }


@pytest.mark.asyncio
async def test_schedule_background_health_check_db_save_releases_the_window_lock_when_the_save_reports_failure(
    monkeypatch,
):
    """A failed save must not burn the window: release the lock so another pod's cycle can retry."""
    saves = _capture_saves(monkeypatch, persisted=False)
    lock_manager = _lock_manager(redis_cache=MagicMock(), acquired=True)

    _schedule_with(lock_manager)
    await asyncio.sleep(0)

    assert normalize(
        {
            "saves": len(saves),
            "release_request": lock_manager.release_lock.await_args.kwargs,
            "release_count": lock_manager.release_lock.await_count,
        }
    ) == {
        "saves": 1,
        "release_request": {"cronjob_id": BACKGROUND_HEALTH_CHECK_DB_SAVE_JOB_NAME},
        "release_count": 1,
    }


@pytest.mark.asyncio
async def test_schedule_background_health_check_db_save_releases_the_window_lock_when_the_save_is_cancelled(
    monkeypatch,
):
    """A pod shutting down mid-save releases the lock instead of holding it until the TTL."""
    _cancel_during_save(monkeypatch)
    lock_manager = _lock_manager(redis_cache=MagicMock(), acquired=True)

    _schedule_with(lock_manager)
    await asyncio.sleep(0)

    assert (
        lock_manager.release_lock.await_args.kwargs,
        lock_manager.release_lock.await_count,
    ) == ({"cronjob_id": BACKGROUND_HEALTH_CHECK_DB_SAVE_JOB_NAME}, 1)


@pytest.mark.asyncio
async def test_schedule_background_health_check_db_save_runs_ungated_without_redis(monkeypatch):
    saves = _capture_saves(monkeypatch, persisted=False)
    lock_manager = _lock_manager(redis_cache=None, acquired=True)

    _schedule_with(lock_manager)
    await asyncio.sleep(0)

    assert (len(saves), lock_manager.acquire_lock.await_count, lock_manager.release_lock.await_count) == (1, 0, 0)


# ---------------------------------------------------------------------------
# _get_endpoint_exception_status
# ---------------------------------------------------------------------------


def test_get_endpoint_exception_status_prefers_live_exception():
    endpoint = {"model_id": "m1", "exception_status": 999}
    exceptions = {"m1": SimpleNamespace(status_code=429)}
    status = _get_endpoint_exception_status(endpoint, exceptions)
    assert normalize(
        {
            "input_endpoint": endpoint,
            "exceptions_keys": list(exceptions.keys()),
            "status": status,
        }
    ) == {
        "input_endpoint": {"model_id": "m1", "exception_status": 999},
        "exceptions_keys": ["m1"],
        "status": 429,
    }


def test_get_endpoint_exception_status_falls_back_to_stored_int():
    endpoint = {"model_id": "m-missing", "exception_status": 503}
    assert _get_endpoint_exception_status(endpoint, {}) == 503


def test_get_endpoint_exception_status_default_500_when_no_data():
    assert _get_endpoint_exception_status({}, {}) == 500


def test_get_endpoint_exception_status_invalid_endpoint_type_raises():
    with pytest.raises(AttributeError):
        _get_endpoint_exception_status(None, {})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _write_health_state_to_router_cache
# ---------------------------------------------------------------------------


def test_write_health_state_to_router_cache_sets_states(monkeypatch):
    fake_router = MagicMock()
    fake_router.settings.return_value = RouterSettings(
        enable_health_check_routing=True, health_check_ignore_transient_errors=False, cooldown_time=30
    )
    health_checks = fake_router.health.return_value.health_checks

    monkeypatch.setattr(proxy_server, "llm_router", fake_router)

    fake_states = {"m1": {"is_healthy": True}, "m2": {"is_healthy": False}}

    import litellm.proxy.health_check as hc

    monkeypatch.setattr(hc, "build_deployment_health_states", lambda **_kw: fake_states)

    healthy = [{"model_id": "m1"}]
    unhealthy = [{"model_id": "m2"}]
    exceptions = {"m2": SimpleNamespace(status_code=500)}

    _write_health_state_to_router_cache(healthy, unhealthy, exceptions)

    health_checks.set_deployment_health_states.assert_called_once_with(fake_states)
    fake_router.health.return_value.record_failure.assert_called_once_with("m2", exceptions["m2"], 500)

    call_args = health_checks.set_deployment_health_states.call_args[0][0]
    assert normalize(
        {
            "states_keys": sorted(call_args.keys()),
            "m1_healthy": call_args["m1"]["is_healthy"],
            "m2_healthy": call_args["m2"]["is_healthy"],
        }
    ) == {
        "states_keys": ["m1", "m2"],
        "m1_healthy": True,
        "m2_healthy": False,
    }


def test_write_health_state_to_router_cache_noop_when_router_none(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", None)
    _write_health_state_to_router_cache([], [], {})


def test_write_health_state_to_router_cache_noop_when_nothing_opted_in(monkeypatch):
    """Neither health-check routing nor the listing filter: write nothing."""
    fake_router = MagicMock()
    fake_router.settings.return_value = RouterSettings(
        enable_health_check_routing=False, health_check_ignore_transient_errors=False
    )

    monkeypatch.setattr(proxy_server, "llm_router", fake_router)
    monkeypatch.setattr(proxy_server, "general_settings", {})

    _write_health_state_to_router_cache([{"model_id": "m1"}], [{"model_id": "m2"}], {})

    fake_router.health.return_value.health_checks.set_deployment_health_states.assert_not_called()


def test_write_health_state_to_router_cache_populates_for_listing_filter(monkeypatch):
    """`model_list_healthy_only` needs the health cache, but must not start
    cooling deployments down: that stays behind enable_health_check_routing."""
    fake_router = MagicMock()
    fake_router.settings.return_value = RouterSettings(
        enable_health_check_routing=False, health_check_ignore_transient_errors=False, cooldown_time=30
    )

    monkeypatch.setattr(proxy_server, "llm_router", fake_router)
    monkeypatch.setattr(proxy_server, "general_settings", {"model_list_healthy_only": True})

    fake_states = {"m1": {"is_healthy": True}, "m2": {"is_healthy": False}}

    import litellm.proxy.health_check as hc

    monkeypatch.setattr(hc, "build_deployment_health_states", lambda **_kw: fake_states)

    _write_health_state_to_router_cache(
        [{"model_id": "m1"}],
        [{"model_id": "m2"}],
        {"m2": SimpleNamespace(status_code=500)},
    )

    fake_router.health.return_value.health_checks.set_deployment_health_states.assert_called_once_with(fake_states)
    fake_router.health.return_value.record_failure.assert_not_called()


def test_write_health_state_to_router_cache_swallows_internal_failures(monkeypatch):
    """The function logs and swallows exceptions so a bad cache call never crashes the loop."""
    fake_router = MagicMock()
    fake_router.settings.return_value = RouterSettings(
        enable_health_check_routing=True, health_check_ignore_transient_errors=False
    )
    fake_router.health.return_value.health_checks.set_deployment_health_states.side_effect = RuntimeError(
        "cache exploded"
    )

    monkeypatch.setattr(proxy_server, "llm_router", fake_router)

    import litellm.proxy.health_check as hc

    monkeypatch.setattr(
        hc,
        "build_deployment_health_states",
        lambda **_kw: {"m1": {"is_healthy": True}},
    )

    _write_health_state_to_router_cache([{"model_id": "m1"}], [], {})


# ---------------------------------------------------------------------------
# _adaptive_router_flusher_loop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adaptive_router_flusher_loop_flushes_each_router(monkeypatch):
    fake_ar = MagicMock()
    fake_ar.state_loaded = True
    fake_ar.queue.flush_state_to_db = AsyncMock()
    fake_ar.queue.flush_session_to_db = AsyncMock()

    from litellm.types.router import TaggedPreRoutingStrategy

    fake_router = MagicMock()
    fake_router.registry.return_value.plugins.return_value = {
        "alpha": [TaggedPreRoutingStrategy(tags=(), strategy=fake_ar)]
    }

    monkeypatch.setattr(proxy_server, "llm_router", fake_router)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())

    # asyncio.sleep is awaited at the top of every iteration; raise CancelledError
    # on the SECOND call so the first iteration completes its flush work.
    call_count = {"n": 0}
    _real_sleep = asyncio.sleep

    async def _short_sleep(_seconds):
        call_count["n"] += 1
        if call_count["n"] >= 2:
            raise asyncio.CancelledError()
        await _real_sleep(0)

    monkeypatch.setattr(proxy_server.asyncio, "sleep", _short_sleep)

    with pytest.raises(asyncio.CancelledError):
        await _adaptive_router_flusher_loop()

    assert fake_ar.queue.flush_state_to_db.await_count == 1
    assert fake_ar.queue.flush_session_to_db.await_count == 1


@pytest.mark.asyncio
async def test_adaptive_router_flusher_loop_times_out_when_sleep_real(monkeypatch):
    """Confirms the loop is infinite — wait_for must raise TimeoutError."""
    empty_router = MagicMock()
    empty_router.registry.return_value.plugins.return_value = {}
    monkeypatch.setattr(proxy_server, "llm_router", empty_router)
    monkeypatch.setattr(proxy_server, "prisma_client", None)

    # Bind the real asyncio.sleep before the patch so the replacement does not
    # recurse into itself.
    _real_sleep = asyncio.sleep

    async def _instant_sleep(_seconds):
        await _real_sleep(0)

    monkeypatch.setattr(proxy_server.asyncio, "sleep", _instant_sleep)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(_adaptive_router_flusher_loop(), timeout=0.2)


# ---------------------------------------------------------------------------
# _run_background_health_check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_background_health_check_returns_immediately_when_interval_invalid(
    monkeypatch,
):
    monkeypatch.setattr(proxy_server, "health_check_interval", None)

    result = await _run_background_health_check()

    assert normalize(
        {
            "result_is_none": result is None,
            "loop_active": proxy_server.background_health_check_loop_active,
            "interval": proxy_server.health_check_interval,
        }
    ) == {
        "result_is_none": True,
        "loop_active": False,
        "interval": None,
    }


@pytest.mark.asyncio
async def test_run_background_health_check_runs_one_cycle_then_cancels(monkeypatch):
    monkeypatch.setattr(proxy_server, "health_check_interval", 60)
    monkeypatch.setattr(proxy_server, "health_check_concurrency", 1)
    monkeypatch.setattr(proxy_server, "health_check_details", True)
    monkeypatch.setattr(proxy_server, "use_shared_health_check", False)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "background_health_check_loop_active", False)
    monkeypatch.setattr(
        proxy_server,
        "llm_model_list",
        [{"model_name": "gpt-4", "model_info": {}}],
    )
    monkeypatch.setattr(
        proxy_server,
        "health_check_results",
        {"healthy_endpoints": [], "unhealthy_endpoints": []},
    )

    async def _fake_direct(*_a, **_kw):
        return ([{"model_id": "h"}], [{"model_id": "u"}], {})

    monkeypatch.setattr(
        proxy_server,
        "_run_direct_health_check_with_instrumentation",
        _fake_direct,
    )
    monkeypatch.setattr(proxy_server, "_schedule_background_health_check_db_save", lambda *a, **kw: None)
    monkeypatch.setattr(proxy_server, "_write_health_state_to_router_cache", lambda *a, **kw: None)
    monkeypatch.setattr(
        proxy_server,
        "health_check_filter_kwargs_from_general_settings",
        lambda _gs: {},
    )

    sleep_calls = {"n": 0}

    async def _stop_sleep(_seconds):
        sleep_calls["n"] += 1
        raise asyncio.CancelledError()

    monkeypatch.setattr(proxy_server.asyncio, "sleep", _stop_sleep)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert normalize(
        {
            "healthy_count": proxy_server.health_check_results["healthy_count"],
            "unhealthy_count": proxy_server.health_check_results["unhealthy_count"],
            "sleep_invoked": sleep_calls["n"] >= 1,
        }
    ) == {
        "healthy_count": 1,
        "unhealthy_count": 1,
        "sleep_invoked": True,
    }


class _DatabaseWhereAnotherPodHoldsTheHealthCheck:
    """Postgres as a pod sees it when another pod already claimed this interval and saved its verdict."""

    def __init__(self, saved_checks: list[dict[str, object]]) -> None:
        self.saved_checks = saved_checks
        self.db = self

    @asynccontextmanager
    async def tx(self, timeout: timedelta) -> AsyncIterator[_DatabaseWhereAnotherPodHoldsTheHealthCheck]:
        yield self

    async def query_raw(self, sql: str, *args: object) -> list[dict[str, object]]:
        if "pg_try_advisory_xact_lock" in sql:
            return [{"locked": False}]
        return self.saved_checks if "LiteLLM_HealthCheckTable" in sql else []

    async def execute_raw(self, sql: str, *args: object) -> int:
        return 0


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [None, True], ids=["setting-left-out", "setting-on"])
async def test_background_health_check_without_redis_reuses_the_verdict_another_pod_saved_instead_of_probing(
    monkeypatch: pytest.MonkeyPatch, configured: bool | None
) -> None:
    checked_at: Final = datetime.now(timezone.utc) - timedelta(seconds=30)
    database: Final = _DatabaseWhereAnotherPodHoldsTheHealthCheck(
        [
            {
                "health_check_id": "check-1",
                "model_name": "image",
                "model_id": "image-1",
                "status": "healthy",
                "checked_at": checked_at,
                "created_at": checked_at,
                "updated_at": checked_at,
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "health_check_interval", 60)
    monkeypatch.setattr(proxy_server, "health_check_concurrency", 1)
    monkeypatch.setattr(proxy_server, "health_check_details", True)
    monkeypatch.setattr(proxy_server, "use_shared_health_check", configured)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "background_health_check_loop_active", False)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(
        proxy_server,
        "llm_model_list",
        [
            {
                "model_name": "image",
                "litellm_params": {"model": "gemini/image-model"},
                "model_info": {"id": "image-1", "mode": "image_generation"},
            }
        ],
    )
    monkeypatch.setattr(proxy_server, "health_check_results", {"healthy_endpoints": [], "unhealthy_endpoints": []})
    probes: Final[list[object]] = []

    async def _paid_probe(*args: object, **_kwargs: object) -> tuple[list[object], list[object], dict[str, object]]:
        probes.append(args)
        return [], [], {}

    monkeypatch.setattr(proxy_server, "_run_direct_health_check_with_instrumentation", _paid_probe)

    async def _stop_sleep(_seconds: float) -> NoReturn:
        raise asyncio.CancelledError

    monkeypatch.setattr(proxy_server.asyncio, "sleep", _stop_sleep)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert probes == []
    assert proxy_server.health_check_results["healthy_endpoints"] == [
        {"model": "gemini/image-model", "model_id": "image-1"}
    ]
    assert proxy_server.health_check_results["unhealthy_endpoints"] == []


class _RedisHoldingAnotherPodsHealthCheck:
    """Redis as a pod sees it when another pod probed moments ago and cached its results."""

    def __init__(self, healthy_endpoints: list[dict[str, object]]) -> None:
        self.cached: Final = {"healthy_endpoints": healthy_endpoints, "unhealthy_endpoints": [], "timestamp": 2**40}

    async def async_get_cache(self, key: str, **_kwargs: object) -> dict[str, object] | None:
        return self.cached if key == "health_check_results" else None


@pytest.mark.asyncio
async def test_background_health_check_with_redis_probes_the_deployments_the_other_pod_did_not_cover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "health_check_interval", 60)
    monkeypatch.setattr(proxy_server, "health_check_concurrency", 1)
    monkeypatch.setattr(proxy_server, "health_check_details", True)
    monkeypatch.setattr(proxy_server, "use_shared_health_check", None)
    monkeypatch.setattr(
        proxy_server,
        "redis_usage_cache",
        _RedisHoldingAnotherPodsHealthCheck(
            [{"model": "openai/chat", "model_id": "shared-1"}, {"model": "openai/chat", "model_id": "other-pod-1"}]
        ),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "background_health_check_loop_active", False)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(
        proxy_server,
        "llm_model_list",
        [
            {"model_name": "chat", "litellm_params": {"model": "openai/chat"}, "model_info": {"id": "shared-1"}},
            {"model_name": "chat", "litellm_params": {"model": "openai/chat"}, "model_info": {"id": "this-pod-1"}},
        ],
    )
    monkeypatch.setattr(proxy_server, "health_check_results", {"healthy_endpoints": [], "unhealthy_endpoints": []})
    probed: Final[list[object]] = []

    async def _probe(
        model_list: list[dict[str, dict[str, object]]], **_kwargs: object
    ) -> tuple[list[object], list[object], dict[str, object]]:
        probed.extend(deployment["model_info"]["id"] for deployment in model_list)
        return [], [{"model": "openai/chat", "model_id": "this-pod-1", "error": "down"}], {}

    monkeypatch.setattr(proxy_server, "_run_direct_health_check_with_instrumentation", _probe)

    async def _stop_sleep(_seconds: float) -> NoReturn:
        raise asyncio.CancelledError

    monkeypatch.setattr(proxy_server.asyncio, "sleep", _stop_sleep)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert probed == ["this-pod-1"]
    assert proxy_server.health_check_results["healthy_endpoints"] == [{"model": "openai/chat", "model_id": "shared-1"}]
    assert proxy_server.health_check_results["unhealthy_endpoints"] == [
        {"model": "openai/chat", "model_id": "this-pod-1", "error": "down"}
    ]


@pytest.mark.asyncio
async def test_run_background_health_check_probes_only_listed_model_groups(monkeypatch):
    monkeypatch.setattr(proxy_server, "health_check_interval", 60)
    monkeypatch.setattr(proxy_server, "health_check_concurrency", 1)
    monkeypatch.setattr(proxy_server, "health_check_details", True)
    monkeypatch.setattr(proxy_server, "use_shared_health_check", False)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "background_health_check_loop_active", False)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        SimpleNamespace(
            settings=lambda: RouterSettings(background_health_check_model_groups=frozenset({"prod-openai"}))
        ),
    )
    monkeypatch.setattr(
        proxy_server,
        "llm_model_list",
        [
            {"model_name": "prod-openai", "model_info": {"id": "listed-1"}},
            {"model_name": "prod-openai", "model_info": {"id": "listed-2"}},
            {"model_name": "internal-claude", "model_info": {"id": "unlisted-1"}},
            {
                "model_name": "prod-openai",
                "model_info": {
                    "id": "listed-disabled",
                    "disable_background_health_check": True,
                },
            },
        ],
    )
    monkeypatch.setattr(
        proxy_server,
        "health_check_results",
        {"healthy_endpoints": [], "unhealthy_endpoints": []},
    )

    probed = {}

    async def _fake_direct(model_list, *_a, **_kw):
        probed["ids"] = [m["model_info"]["id"] for m in model_list]
        return ([], [], {})

    monkeypatch.setattr(
        proxy_server,
        "_run_direct_health_check_with_instrumentation",
        _fake_direct,
    )
    monkeypatch.setattr(proxy_server, "_schedule_background_health_check_db_save", lambda *a, **kw: None)
    monkeypatch.setattr(proxy_server, "_write_health_state_to_router_cache", lambda *a, **kw: None)
    monkeypatch.setattr(
        proxy_server,
        "health_check_filter_kwargs_from_general_settings",
        lambda _gs: {},
    )

    async def _stop_sleep(_seconds):
        raise asyncio.CancelledError()

    monkeypatch.setattr(proxy_server.asyncio, "sleep", _stop_sleep)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert probed["ids"] == ["listed-1", "listed-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("shared", [False, True], ids=["direct", "shared"])
@pytest.mark.parametrize(
    ("skip_blocked", "blocked", "expected"),
    [
        (None, True, ["active", "paused"]),
        (False, True, ["active", "paused"]),
        (True, True, ["active"]),
        (True, False, ["active", "paused"]),
        ("true", True, ["active"]),
        ("false", True, ["active", "paused"]),
    ],
    ids=["unset", "off", "on", "unblocked", "on_as_string", "off_as_string"],
)
async def test_background_health_check_can_skip_blocked_deployments(
    monkeypatch: pytest.MonkeyPatch,
    router_redis: tuple[RedisCache, object],
    shared: bool,
    skip_blocked: bool | str | None,
    blocked: bool,
    expected: list[str],
) -> None:
    deployments: Final = [
        ("active", {}),
        ("paused", {"blocked": blocked}),
        ("opted-out", {"disable_background_health_check": True}),
    ]
    monkeypatch.setattr(
        proxy_server,
        "llm_model_list",
        [
            {
                "model_name": deployment_id,
                "model_info": {"id": deployment_id, "mode": "chat", **flags},
                "litellm_params": {
                    "model": "openai/health-probe",
                    "api_base": f"https://background-health.example/{deployment_id}/v1",
                    "api_key": "test-key",
                },
            }
            for deployment_id, flags in deployments
        ],
    )
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {} if skip_blocked is None else {"health_check_skip_blocked_background_models": skip_blocked},
    )
    monkeypatch.setattr(proxy_server, "health_check_interval", 60)
    monkeypatch.setattr(proxy_server, "use_shared_health_check", shared)
    monkeypatch.setattr(proxy_server, "use_background_health_checks", True)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", router_redis[0] if shared else None)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "health_check_results", {})
    monkeypatch.setattr(proxy_server, "background_health_check_loop_active", False)
    monkeypatch.setattr(proxy_server, "background_health_check_cycle_seq", 0)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    monkeypatch.setattr(proxy_server, "asyncio", SimpleNamespace(sleep=_stop_after_one_cycle))
    with respx.mock as upstream:
        upstream.post(host="background-health.example").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-probe",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "health-probe",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                    ],
                },
            )
        )
        with pytest.raises(asyncio.CancelledError):
            await _run_background_health_check()
        response: Final = Response(status_code=200)
        result: Final = await health_endpoint(
            response=response,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
            model="paused",
            model_id=None,
        )
        paths: Final = sorted(call.request.url.path for call in upstream.calls)

    paused_checked: Final = "paused" in expected
    assert response.status_code == (200 if paused_checked else 503)
    assert (result["healthy_count"], result["unhealthy_count"]) == (int(paused_checked), 0)
    assert paths == [f"/{deployment_id}/v1/chat/completions" for deployment_id in expected]
    assert proxy_server.health_check_results["healthy_count"] == len(expected)
    assert proxy_server.health_check_results["unhealthy_count"] == 0


_MODEL_INFO: Final = TypeAdapter(dict[str, object])


def _ignore_call(*_a: object, **_kw: object) -> None:
    return None


def _no_filter_kwargs(_general_settings: object) -> dict[str, object]:
    return {}


async def _stop_after_one_cycle(_seconds: float) -> NoReturn:
    raise asyncio.CancelledError()


async def _every_deployment_healthy(
    model_list: list[dict[str, object]], *_a: object, **_kw: object
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    return [{"model": "m", "model_id": _MODEL_INFO.validate_python(m["model_info"])["id"]} for m in model_list], [], {}


def _one_cycle_with(monkeypatch: pytest.MonkeyPatch, router: object, public_model_groups: list[str]) -> None:
    import litellm

    monkeypatch.setattr(proxy_server, "health_check_interval", 60)
    monkeypatch.setattr(proxy_server, "health_check_concurrency", 1)
    monkeypatch.setattr(proxy_server, "health_check_details", True)
    monkeypatch.setattr(proxy_server, "use_shared_health_check", False)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "background_health_check_loop_active", False)
    monkeypatch.setattr(litellm, "public_model_groups", public_model_groups)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        proxy_server,
        "llm_model_list",
        [{"model_name": "explicit", "litellm_params": {"model": "openai/explicit"}, "model_info": {"id": "explicit"}}],
    )
    monkeypatch.setattr(proxy_server, "health_check_results", {"healthy_endpoints": [], "unhealthy_endpoints": []})
    monkeypatch.setattr(proxy_server, "_run_direct_health_check_with_instrumentation", _every_deployment_healthy)
    monkeypatch.setattr(proxy_server, "health_check_filter_kwargs_from_general_settings", _no_filter_kwargs)
    monkeypatch.setattr(proxy_server.asyncio, "sleep", _stop_after_one_cycle)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocked", "skip_blocked", "include_child"),
    [(False, True, True), (True, False, True), (True, True, False)],
    ids=["unblocked", "off", "blocked"],
)
async def test_run_background_health_check_saves_eligible_public_wildcard_children_but_keeps_them_out_of_routing(
    monkeypatch: pytest.MonkeyPatch, blocked: bool, skip_blocked: bool, include_child: bool
) -> None:
    from litellm import Router

    served: Final = "openai/gpt-5.5"
    router: Final = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*"},
                "model_info": {"id": "wildcard", "blocked": blocked},
            },
            {
                "model_name": "explicit",
                "litellm_params": {"model": "openai/explicit"},
                "model_info": {"id": "explicit"},
            },
        ]
    )
    saved: Final[dict[str, object]] = {}
    routed: Final[dict[str, object]] = {}

    def _record_save(
        _prisma: object, _manager: object, model_list: object, healthy: object, *_a: object, **_kw: object
    ) -> None:
        saved.update(model_list=model_list, healthy=healthy)

    def _record_routing(healthy: object, *_a: object, **_kw: object) -> None:
        routed.update(healthy=healthy)

    _one_cycle_with(monkeypatch, router, [served])
    monkeypatch.setattr(proxy_server, "general_settings", {"health_check_skip_blocked_background_models": skip_blocked})
    monkeypatch.setattr(proxy_server, "_schedule_background_health_check_db_save", _record_save)
    monkeypatch.setattr(proxy_server, "_write_health_state_to_router_cache", _record_routing)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    saved_names: Final = TypeAdapter(list[dict[str, object]]).validate_python(saved["model_list"])
    expected_names: Final = ["explicit", served] if include_child else ["explicit"]
    assert sorted(str(m["model_name"]) for m in saved_names) == expected_names
    assert len(TypeAdapter(list[object]).validate_python(saved["healthy"])) == len(expected_names)
    assert routed["healthy"] == [{"model": "m", "model_id": "explicit"}]
    assert proxy_server.health_check_results["healthy_endpoints"] == [{"model": "m", "model_id": "explicit"}]
    assert proxy_server.health_check_results["healthy_count"] == 1


class _RegistryUnavailableRouter:
    def settings(self) -> RouterSettings:
        return RouterSettings()

    def registry(self) -> NoReturn:
        raise RuntimeError("registry unavailable")


@pytest.mark.asyncio
async def test_run_background_health_check_keeps_checking_when_building_wildcard_children_raises(
    monkeypatch: pytest.MonkeyPatch,
):
    _one_cycle_with(monkeypatch, _RegistryUnavailableRouter(), ["openai/gpt-5.5"])
    monkeypatch.setattr(proxy_server, "_schedule_background_health_check_db_save", _ignore_call)
    monkeypatch.setattr(proxy_server, "_write_health_state_to_router_cache", _ignore_call)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert proxy_server.health_check_results["healthy_endpoints"] == [{"model": "m", "model_id": "explicit"}]


@pytest.mark.parametrize(
    ("configured", "interval", "expected_ttl"),
    [
        pytest.param(None, 20, 20, id="shared by default keeps probing once per interval"),
        pytest.param(None, 3600, DEFAULT_SHARED_HEALTH_CHECK_TTL, id="a long interval never caches longer than before"),
        pytest.param(True, 20, DEFAULT_SHARED_HEALTH_CHECK_TTL, id="an explicit opt in keeps its cache lifetime"),
    ],
)
def test_redis_shared_health_checks_reuse_a_result_for_one_interval_unless_the_operator_opted_in(
    monkeypatch: pytest.MonkeyPatch, configured: bool | None, interval: int, expected_ttl: int
) -> None:
    monkeypatch.setattr(proxy_server, "use_shared_health_check", configured)
    monkeypatch.setattr(proxy_server, "health_check_interval", interval)

    assert proxy_server._shared_health_check_ttl_seconds() == expected_ttl


def test_a_pod_reusing_a_saved_unhealthy_verdict_cools_the_deployment_down_under_allowed_fails_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {"model": "openai/good", "api_key": "<API_KEY>"},
                "model_info": {"id": "good"},
            },
            {
                "model_name": "chat",
                "litellm_params": {"model": "openai/bad", "api_key": "<API_KEY>"},
                "model_info": {"id": "bad"},
            },
        ],
        enable_health_check_routing=True,
        allowed_fails_policy=AllowedFailsPolicy(AuthenticationErrorAllowedFails=1),
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    saved_verdict: Final = [{"model": "openai/bad", "model_id": "bad", "error": "invalid key", "exception_status": 401}]

    _write_health_state_to_router_cache([{"model": "openai/good", "model_id": "good"}], saved_verdict, {})
    _write_health_state_to_router_cache([{"model": "openai/good", "model_id": "good"}], saved_verdict, {})

    assert (
        router.health().cooldowns.get_active_cooldowns(model_ids=["good", "bad"], parent_otel_span=None)[0][0] == "bad"
    )


@pytest.mark.asyncio
async def test_background_health_check_with_redis_counts_one_cached_failed_probe_against_a_deployment_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_list: Final = [
        {
            "model_name": "chat",
            "litellm_params": {"model": "openai/bad", "api_key": "<API_KEY>"},
            "model_info": {"id": "bad"},
        }
    ]
    router: Final = litellm.Router(
        model_list=model_list,
        enable_health_check_routing=True,
        allowed_fails_policy=AllowedFailsPolicy(AuthenticationErrorAllowedFails=1),
    )
    redis: Final = _RedisHoldingAnotherPodsHealthCheck([])
    redis.cached["unhealthy_endpoints"] = [
        {"model": "openai/bad", "model_id": "bad", "error": "invalid key", "exception_status": 401}
    ]
    monkeypatch.setattr(proxy_server, "health_check_interval", 60)
    monkeypatch.setattr(proxy_server, "health_check_concurrency", 1)
    monkeypatch.setattr(proxy_server, "health_check_details", True)
    monkeypatch.setattr(proxy_server, "use_shared_health_check", True)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", redis)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "background_health_check_loop_active", False)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "health_check_results", {"healthy_endpoints": [], "unhealthy_endpoints": []})
    intervals_left: Final = iter(range(3))

    async def _sleep_for_three_intervals(_seconds: float) -> None:
        if next(intervals_left, None) is None:
            raise asyncio.CancelledError

    monkeypatch.setattr(proxy_server.asyncio, "sleep", _sleep_for_three_intervals)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert proxy_server.health_check_results["unhealthy_count"] == 1
    assert router.health().cooldowns.get_active_cooldowns(model_ids=["bad"], parent_otel_span=None) == []


class _InMemoryRedis:
    def __init__(self) -> None:
        self.values: Final[dict[str, object]] = {}

    async def async_get_cache(self, key: str, **_kwargs: object) -> object:
        return self.values.get(key)

    async def async_set_cache(self, key: str, value: object, nx: bool = False, **_kwargs: object) -> bool:
        if nx and key in self.values:
            return False
        self.values[key] = value
        return True

    async def async_delete_cache(self, key: str) -> None:
        _ = self.values.pop(key, None)


@pytest.mark.asyncio
async def test_background_health_check_with_redis_counts_the_failed_probe_a_pod_ran_itself_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.health_check_utils import shared_health_check_manager

    model_list: Final = [
        {
            "model_name": "chat",
            "litellm_params": {"model": "openai/bad", "api_key": "<API_KEY>"},
            "model_info": {"id": "bad"},
        }
    ]
    router: Final = litellm.Router(
        model_list=model_list,
        enable_health_check_routing=True,
        allowed_fails_policy=AllowedFailsPolicy(AuthenticationErrorAllowedFails=1),
    )
    probes: Final[list[str]] = []

    async def _provider_rejects_the_key(
        **_kwargs: object,
    ) -> tuple[list[object], list[dict[str, object]], dict[str, Exception]]:
        probes.append("bad")
        rejected: Final = litellm.AuthenticationError(message="invalid key", llm_provider="openai", model="bad")
        return (
            [],
            [{"model": "openai/bad", "model_id": "bad", "error": "invalid key", "exception_status": 401}],
            {"bad": rejected},
        )

    monkeypatch.setattr(shared_health_check_manager, "perform_health_check", _provider_rejects_the_key)
    monkeypatch.setattr(proxy_server, "health_check_interval", 60)
    monkeypatch.setattr(proxy_server, "health_check_concurrency", 1)
    monkeypatch.setattr(proxy_server, "health_check_details", True)
    monkeypatch.setattr(proxy_server, "use_shared_health_check", True)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", _InMemoryRedis())
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "background_health_check_loop_active", False)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "health_check_results", {"healthy_endpoints": [], "unhealthy_endpoints": []})
    intervals_left: Final = iter(range(3))

    async def _sleep_for_three_intervals(_seconds: float) -> None:
        if next(intervals_left, None) is None:
            raise asyncio.CancelledError

    monkeypatch.setattr(proxy_server.asyncio, "sleep", _sleep_for_three_intervals)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert probes == ["bad"]
    assert router.health().cooldowns.get_active_cooldowns(model_ids=["bad"], parent_otel_span=None) == []


_ONE_BAD_DEPLOYMENT: Final = [
    {
        "model_name": "chat",
        "litellm_params": {"model": "openai/bad", "api_key": "<API_KEY>"},
        "model_info": {"id": "bad"},
    }
]


def _pod_reusing_health_checks_for_three_intervals(
    monkeypatch: pytest.MonkeyPatch,
    *,
    redis: object,
    database: object,
    configured: bool | None,
    router_redis: "RedisCache | None" = None,
) -> tuple[litellm.Router, list[object]]:
    router: Final = litellm.Router(
        model_list=_ONE_BAD_DEPLOYMENT,
        enable_health_check_routing=True,
        allowed_fails_policy=AllowedFailsPolicy(AuthenticationErrorAllowedFails=1),
    )
    monkeypatch.setattr(proxy_server, "health_check_interval", 60)
    monkeypatch.setattr(proxy_server, "health_check_concurrency", 1)
    monkeypatch.setattr(proxy_server, "health_check_details", True)
    monkeypatch.setattr(proxy_server, "use_shared_health_check", configured)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", redis)
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "background_health_check_loop_active", False)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    if router_redis is not None:
        router.update_redis_cache(cache=router_redis)
    monkeypatch.setattr(proxy_server, "llm_model_list", _ONE_BAD_DEPLOYMENT)
    monkeypatch.setattr(proxy_server, "health_check_results", {"healthy_endpoints": [], "unhealthy_endpoints": []})
    intervals: Final[list[object]] = []

    async def _sleep_for_three_intervals(_seconds: float) -> None:
        intervals.append(_seconds)
        if len(intervals) == 3:
            raise asyncio.CancelledError

    monkeypatch.setattr(proxy_server.asyncio, "sleep", _sleep_for_three_intervals)
    return router, intervals


def _saved_auth_failure(confirmed_at: datetime) -> dict[str, object]:
    return {
        "health_check_id": "check-1",
        "model_name": "chat",
        "model_id": "bad",
        "status": "unhealthy",
        "error_message": "invalid key",
        "details": {"exception_status": 401},
        "checked_at": confirmed_at,
        "created_at": confirmed_at,
        "updated_at": confirmed_at,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("probes_the_other_pod_ran", "cooled_down"),
    [(1, []), (3, ["bad"])],
    ids=["one-failed-probe-read-three-times", "three-failed-probes"],
)
async def test_background_health_check_without_redis_counts_each_failed_probe_another_pod_saved_once(
    monkeypatch: pytest.MonkeyPatch, probes_the_other_pod_ran: int, cooled_down: list[str]
) -> None:
    first_probe: Final = datetime.now(timezone.utc) - timedelta(seconds=30)
    database: Final = _DatabaseWhereAnotherPodHoldsTheHealthCheck([_saved_auth_failure(first_probe)])
    router, intervals = _pod_reusing_health_checks_for_three_intervals(
        monkeypatch, redis=None, database=database, configured=None
    )
    read_saved_checks: Final = database.query_raw

    async def _the_other_pod_probes_between_reads(sql: str, *args: object) -> list[dict[str, object]]:
        probe: Final = min(len(intervals), probes_the_other_pod_ran - 1)
        database.saved_checks = [_saved_auth_failure(first_probe + timedelta(seconds=probe))]
        return await read_saved_checks(sql, *args)

    monkeypatch.setattr(database, "query_raw", _the_other_pod_probes_between_reads)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert [
        model_id
        for model_id, _ in router.health().cooldowns.get_active_cooldowns(model_ids=["bad"], parent_otel_span=None)
    ] == cooled_down


class _UnreachableDatabase:
    def __init__(self) -> None:
        self.db = self

    @asynccontextmanager
    async def tx(self, timeout: timedelta) -> AsyncIterator[NoReturn]:
        raise ConnectionError("database unreachable")
        yield

    async def query_raw(self, sql: str, *args: object) -> NoReturn:
        raise ConnectionError("database unreachable")


@pytest.mark.asyncio
async def test_background_health_check_without_redis_probes_itself_while_postgres_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = _pod_reusing_health_checks_for_three_intervals(
        monkeypatch, redis=None, database=_UnreachableDatabase(), configured=None
    )
    found_unhealthy: Final = [{"model": "openai/bad", "model_id": "bad", "error": "invalid key"}]

    async def _probe(*_args: object, **_kwargs: object) -> tuple[list[object], list[object], dict[str, object]]:
        return [], list(found_unhealthy), {}

    monkeypatch.setattr(proxy_server, "_run_direct_health_check_with_instrumentation", _probe)

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert proxy_server.health_check_results["unhealthy_endpoints"] == found_unhealthy


class _RedisWhereAnotherPodProbesEveryInterval:
    def __init__(self) -> None:
        self.probes = 0

    async def async_get_cache(self, key: str, **_kwargs: object) -> dict[str, object] | None:
        if key != "health_check_results":
            return None
        self.probes += 1
        return {
            "healthy_endpoints": [],
            "unhealthy_endpoints": [
                {"model": "openai/bad", "model_id": "bad", "error": "invalid key", "exception_status": 401}
            ],
            "timestamp": 2**40 + self.probes,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "cooled_down"), [(None, ["bad"]), (True, [])], ids=["setting-left-out", "setting-on"]
)
async def test_background_health_check_with_redis_counts_another_pods_failed_probes_unless_the_operator_opted_in(
    monkeypatch: pytest.MonkeyPatch, configured: bool | None, cooled_down: list[str]
) -> None:
    router, _ = _pod_reusing_health_checks_for_three_intervals(
        monkeypatch, redis=_RedisWhereAnotherPodProbesEveryInterval(), database=None, configured=configured
    )

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert [
        model_id
        for model_id, _ in router.health().cooldowns.get_active_cooldowns(model_ids=["bad"], parent_otel_span=None)
    ] == cooled_down


@pytest.mark.asyncio
async def test_background_health_check_leaves_another_pods_failed_probe_to_that_pod_when_the_fleet_shares_one_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.conftest import redis_cache_double

    router, _ = _pod_reusing_health_checks_for_three_intervals(
        monkeypatch,
        redis=_RedisWhereAnotherPodProbesEveryInterval(),
        database=None,
        configured=None,
        router_redis=redis_cache_double(),
    )

    with pytest.raises(asyncio.CancelledError):
        await _run_background_health_check()

    assert proxy_server.health_check_results["unhealthy_count"] == 1
    assert router.health().cooldowns.get_active_cooldowns(model_ids=["bad"], parent_otel_span=None) == []


@pytest.mark.parametrize(
    ("saved_status", "limit_for_that_error"),
    [(503, "ServiceUnavailableErrorAllowedFails"), (504, "TimeoutErrorAllowedFails")],
)
def test_a_saved_verdict_counts_against_the_allowed_fails_limit_of_the_error_the_probing_pod_saw(
    monkeypatch: pytest.MonkeyPatch, saved_status: int, limit_for_that_error: str
) -> None:
    router: Final = litellm.Router(
        model_list=_ONE_BAD_DEPLOYMENT,
        enable_health_check_routing=True,
        allowed_fails_policy=AllowedFailsPolicy(**{"InternalServerErrorAllowedFails": 0, limit_for_that_error: 5}),
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)

    _write_health_state_to_router_cache(
        [], [{"model": "openai/bad", "model_id": "bad", "error": "overloaded", "exception_status": saved_status}], {}
    )

    assert router.health().cooldowns.get_active_cooldowns(model_ids=["bad"], parent_otel_span=None) == []
