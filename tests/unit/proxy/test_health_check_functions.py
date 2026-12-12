import asyncio
import time
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from pydantic import TypeAdapter
from starlette.requests import Request

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.chatgpt import authenticator as chatgpt_authenticator
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.db.health_check_latest import LatestHealthCheckRow
from litellm.proxy.health_check import (
    _same_health_check_model,
    perform_health_check,
    public_wildcard_children,
    resolve_health_check_mode,
    update_litellm_params_for_health_check,
)
from litellm.proxy.health_endpoints._health_endpoints import (
    _aggregate_health_check_results,
    _build_model_param_to_info_mapping,
    _perform_health_check_and_save,
    save_background_health_checks_to_db,
    _save_health_check_results_if_changed,
    _save_health_check_to_db,
    latest_health_checks_endpoint,
    test_model_connection as probe_model_connection,
)
from litellm.proxy.utils import PrismaClient
from litellm.types.utils import CredentialItem, StandardLoggingPayload


@pytest.fixture
def mock_prisma():
    """Simplified mock PrismaClient with bound methods"""
    client = MagicMock()
    client.db.litellm_healthchecktable.create = AsyncMock(return_value={"id": "test-id"})
    client.db.litellm_healthchecktable.find_many = AsyncMock(return_value=[{"id": "1", "model_name": "test"}])

    # Bind actual methods
    import types

    for method in [
        "save_health_check_result",
        "_validate_response_time",
        "_clean_details",
        "get_health_check_history",
        "get_all_latest_health_checks",
    ]:
        setattr(client, method, types.MethodType(getattr(PrismaClient, method), client))

    return client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,healthy,unhealthy,should_succeed",
    [
        ("healthy", 1, 0, True),
        ("unhealthy", 0, 1, True),
        ("healthy", 1, 0, False),  # Database error case
    ],
)
async def test_save_health_check_result(mock_prisma, status, healthy, unhealthy, should_succeed):
    """Test health check result saving with various scenarios"""
    if not should_succeed:
        mock_prisma.db.litellm_healthchecktable.create.side_effect = Exception("DB Error")

    result = await mock_prisma.save_health_check_result(
        model_name="test-model",
        status=status,
        healthy_count=healthy,
        unhealthy_count=unhealthy,
    )

    if should_succeed:
        mock_prisma.db.litellm_healthchecktable.create.assert_called_once()
    else:
        assert result is None


@pytest.mark.asyncio
async def test_get_health_check_history(mock_prisma):
    """Test health check history retrieval"""
    result = await mock_prisma.get_health_check_history(model_name="test", limit=50)
    mock_prisma.db.litellm_healthchecktable.find_many.assert_called_once()
    assert len(result) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "healthy_count,unhealthy_count,expected_status",
    [
        (1, 0, "healthy"),
        (0, 1, "unhealthy"),
        (2, 1, "healthy"),
    ],
)
async def test_save_health_check_to_db(healthy_count, unhealthy_count, expected_status):
    """Test _save_health_check_to_db function with different endpoint counts"""
    mock_client = MagicMock()
    mock_client.save_health_check_result = AsyncMock()

    healthy_endpoints = [{"model": "test"}] * healthy_count
    unhealthy_endpoints = [{"error": "test error"}] * unhealthy_count

    await _save_health_check_to_db(
        mock_client,
        "test-model",
        healthy_endpoints,
        unhealthy_endpoints,
        1234567890.0,
        "test-user",
    )

    call_args = mock_client.save_health_check_result.call_args[1]
    assert call_args["status"] == expected_status
    assert call_args["healthy_count"] == healthy_count
    assert call_args["unhealthy_count"] == unhealthy_count


@pytest.mark.asyncio
async def test_save_health_check_to_db_no_client():
    """Test graceful handling when no database client"""
    result = await _save_health_check_to_db(None, "test", [], [], 0.0, "user")
    assert result is None


# Tests for background health check functions


def test_build_model_param_to_info_mapping():
    """Test building model parameter to info mapping"""
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "model_info": {"id": "model-123"},
            "litellm_params": {"model": "gpt-3.5-turbo"},
        },
        {
            "model_name": "gpt-4",
            "model_info": {"id": "model-456"},
            "litellm_params": {"model": "gpt-4"},
        },
        {
            "model_name": "gpt-3.5-turbo-alias",
            "model_info": {"id": "model-789"},
            "litellm_params": {"model": "gpt-3.5-turbo"},  # Same model param
        },
    ]

    result = _build_model_param_to_info_mapping(model_list)

    assert "gpt-3.5-turbo" in result
    assert "gpt-4" in result
    assert len(result["gpt-3.5-turbo"]) == 2  # Two models share same param
    assert len(result["gpt-4"]) == 1
    assert result["gpt-3.5-turbo"][0]["model_name"] == "gpt-3.5-turbo"
    assert result["gpt-3.5-turbo"][0]["model_id"] == "model-123"
    assert result["gpt-3.5-turbo"][1]["model_name"] == "gpt-3.5-turbo-alias"
    assert result["gpt-3.5-turbo"][1]["model_id"] == "model-789"


def test_build_model_param_to_info_mapping_no_model_name():
    """Test mapping skips models without model_name"""
    model_list = [
        {
            "model_info": {"id": "model-123"},
            "litellm_params": {"model": "gpt-3.5-turbo"},
        },
    ]

    result = _build_model_param_to_info_mapping(model_list)
    assert len(result) == 0


def test_aggregate_health_check_results():
    """Test aggregating health check results per model"""
    model_param_to_info = {
        "gpt-3.5-turbo": [
            {"model_name": "gpt-3.5-turbo", "model_id": "model-123"},
        ],
        "gpt-4": [
            {"model_name": "gpt-4", "model_id": "model-456"},
        ],
    }

    healthy_endpoints = [
        {"model": "gpt-3.5-turbo"},
    ]
    unhealthy_endpoints = [
        {"model": "gpt-4", "error": "Rate limit exceeded"},
    ]

    result = _aggregate_health_check_results(model_param_to_info, healthy_endpoints, unhealthy_endpoints)

    # Check gpt-3.5-turbo is healthy
    gpt35_key = ("model-123", "gpt-3.5-turbo")
    assert gpt35_key in result
    assert result[gpt35_key]["healthy_count"] == 1
    assert result[gpt35_key]["unhealthy_count"] == 0
    assert result[gpt35_key]["error_message"] is None

    # Check gpt-4 is unhealthy
    gpt4_key = ("model-456", "gpt-4")
    assert gpt4_key in result
    assert result[gpt4_key]["healthy_count"] == 0
    assert result[gpt4_key]["unhealthy_count"] == 1
    assert "Rate limit" in result[gpt4_key]["error_message"]


def test_aggregate_health_check_results_multiple_endpoints():
    """Test aggregation with multiple endpoints for same model"""
    model_param_to_info = {
        "gpt-3.5-turbo": [
            {"model_name": "gpt-3.5-turbo", "model_id": "model-123"},
        ],
    }

    healthy_endpoints = [
        {"model": "gpt-3.5-turbo"},
        {"model": "gpt-3.5-turbo"},
    ]
    unhealthy_endpoints = []

    result = _aggregate_health_check_results(model_param_to_info, healthy_endpoints, unhealthy_endpoints)

    key = ("model-123", "gpt-3.5-turbo")
    assert result[key]["healthy_count"] == 2
    assert result[key]["unhealthy_count"] == 0


def test_aggregate_health_check_results_attributes_each_result_to_its_own_deployment():
    deployments: Final = (("a", "qwen"), ("a", "qwen-alias"), ("b", "qwen"), ("b", "qwen-alias"))
    model_list: Final = [
        {
            "model_name": name,
            "litellm_params": {"model": "openai/qwen", "api_base": f"http://{host}:11434/v1"},
            "model_info": {"id": f"{host}-{name}"},
        }
        for host, name in deployments
    ]
    healthy_endpoints: Final = [
        {"model": "openai/qwen", "api_base": "http://a:11434/v1", "model_id": "a-qwen"},
        {"model": "openai/qwen", "api_base": "http://a:11434/v1", "model_id": "a-qwen-alias"},
    ]
    unhealthy_endpoints: Final = [
        {"model": "openai/qwen", "api_base": "http://b:11434/v1", "model_id": "b-qwen", "error": "Connection error."},
        {
            "model": "openai/qwen",
            "api_base": "http://b:11434/v1",
            "model_id": "b-qwen-alias",
            "error": "Connection error.",
        },
    ]

    result: Final = _aggregate_health_check_results(
        _build_model_param_to_info_mapping(model_list), healthy_endpoints, unhealthy_endpoints
    )

    assert {
        key: (value["healthy_count"], value["unhealthy_count"], value["error_message"]) for key, value in result.items()
    } == {
        ("a-qwen", "qwen"): (1, 0, None),
        ("a-qwen-alias", "qwen-alias"): (1, 0, None),
        ("b-qwen", "qwen"): (0, 1, "Connection error."),
        ("b-qwen-alias", "qwen-alias"): (0, 1, "Connection error."),
    }


@pytest.mark.asyncio
async def test_save_health_check_results_if_changed_status_changed():
    """Test saving when status changes"""
    mock_prisma = MagicMock()
    mock_prisma.save_health_check_result = AsyncMock()

    model_results = {
        ("model-123", "gpt-3.5-turbo"): {
            "model_name": "gpt-3.5-turbo",
            "model_id": "model-123",
            "healthy_count": 1,
            "unhealthy_count": 0,
            "error_message": None,
        },
    }

    # Latest check shows unhealthy, new result is healthy (status changed)
    latest_checks_map = {
        ("model-123", "gpt-3.5-turbo"): MagicMock(
            status="unhealthy",
            checked_at=datetime.now(timezone.utc) - timedelta(minutes=5),
        ),
    }

    start_time = 1234567890.0
    await _save_health_check_results_if_changed(
        mock_prisma,
        model_results,
        latest_checks_map,
        start_time,
        "background_health_check",
    )

    # Should save because status changed
    mock_prisma.save_health_check_result.assert_called_once()
    call_kwargs = mock_prisma.save_health_check_result.call_args[1]
    assert call_kwargs["status"] == "healthy"
    assert call_kwargs["model_name"] == "gpt-3.5-turbo"
    assert call_kwargs["checked_by"] == "background_health_check"


@pytest.mark.asyncio
async def test_save_health_check_results_if_changed_status_unchanged_recent():
    """Test skipping save when status unchanged and checked recently"""
    mock_prisma = MagicMock()
    mock_prisma.save_health_check_result = AsyncMock()

    model_results = {
        ("model-123", "gpt-3.5-turbo"): {
            "model_name": "gpt-3.5-turbo",
            "model_id": "model-123",
            "healthy_count": 1,
            "unhealthy_count": 0,
            "error_message": None,
        },
    }

    # Latest check shows healthy, new result is healthy (status unchanged)
    # And checked recently (within 1 hour)
    latest_checks_map = {
        ("model-123", "gpt-3.5-turbo"): MagicMock(
            status="healthy",
            checked_at=datetime.now(timezone.utc) - timedelta(minutes=30),
        ),
    }

    start_time = 1234567890.0
    await _save_health_check_results_if_changed(
        mock_prisma,
        model_results,
        latest_checks_map,
        start_time,
        "background_health_check",
    )

    # Should NOT save because status unchanged and checked recently
    mock_prisma.save_health_check_result.assert_not_called()


@pytest.mark.asyncio
async def test_save_health_check_results_if_changed_status_unchanged_old():
    """Test saving when status unchanged but last check is old (>1 hour)"""
    mock_prisma = MagicMock()
    mock_prisma.save_health_check_result = AsyncMock()

    model_results = {
        ("model-123", "gpt-3.5-turbo"): {
            "model_name": "gpt-3.5-turbo",
            "model_id": "model-123",
            "healthy_count": 1,
            "unhealthy_count": 0,
            "error_message": None,
        },
    }

    # Latest check shows healthy, new result is healthy (status unchanged)
    # But checked >1 hour ago
    latest_checks_map = {
        ("model-123", "gpt-3.5-turbo"): MagicMock(
            status="healthy",
            checked_at=datetime.now(timezone.utc) - timedelta(hours=2),
        ),
    }

    start_time = 1234567890.0
    await _save_health_check_results_if_changed(
        mock_prisma,
        model_results,
        latest_checks_map,
        start_time,
        "background_health_check",
    )

    # Should save because last check is old (>1 hour)
    mock_prisma.save_health_check_result.assert_called_once()


@pytest.mark.asyncio
async def test_save_health_check_results_if_changed_no_previous_check():
    """Test saving when there's no previous check"""
    mock_prisma = MagicMock()
    mock_prisma.save_health_check_result = AsyncMock()

    model_results = {
        ("model-123", "gpt-3.5-turbo"): {
            "model_name": "gpt-3.5-turbo",
            "model_id": "model-123",
            "healthy_count": 1,
            "unhealthy_count": 0,
            "error_message": None,
        },
    }

    # No previous check
    latest_checks_map = {}

    start_time = 1234567890.0
    await _save_health_check_results_if_changed(
        mock_prisma,
        model_results,
        latest_checks_map,
        start_time,
        "background_health_check",
    )

    # Should save because no previous check
    mock_prisma.save_health_check_result.assert_called_once()


@pytest.mark.asyncio
async def test_save_background_health_checks_to_db():
    """Test the main background health check save function"""
    mock_prisma = MagicMock()
    mock_prisma.save_health_check_result = AsyncMock()
    mock_prisma.db.query_raw = AsyncMock(return_value=[])

    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "model_info": {"id": "model-123"},
            "litellm_params": {"model": "gpt-3.5-turbo"},
        },
    ]

    healthy_endpoints = [{"model": "gpt-3.5-turbo"}]
    unhealthy_endpoints = []

    start_time = 1234567890.0

    persisted = await save_background_health_checks_to_db(
        mock_prisma,
        model_list,
        healthy_endpoints,
        unhealthy_endpoints,
        start_time,
        "background_health_check",
    )

    # Should read the latest rows and save_health_check_result, and report completion
    assert persisted is True
    mock_prisma.db.query_raw.assert_awaited_once()
    mock_prisma.save_health_check_result.assert_called_once()

    call_kwargs = mock_prisma.save_health_check_result.call_args[1]
    assert call_kwargs["model_name"] == "gpt-3.5-turbo"
    assert call_kwargs["model_id"] == "model-123"
    assert call_kwargs["status"] == "healthy"
    assert call_kwargs["checked_by"] == "background_health_check"


def _two_model_results():
    return {
        ("model-1", "gpt-4"): {
            "model_name": "gpt-4",
            "model_id": "model-1",
            "healthy_count": 1,
            "unhealthy_count": 0,
            "error_message": None,
        },
        ("model-2", "gpt-4o"): {
            "model_name": "gpt-4o",
            "model_id": "model-2",
            "healthy_count": 0,
            "unhealthy_count": 1,
            "error_message": "boom",
        },
    }


@pytest.mark.asyncio
async def test_save_health_check_results_if_changed_awaits_every_write_and_reports_success():
    """Writes are awaited, not detached, so the caller can tell the cycle's persistence completed."""
    mock_prisma = MagicMock()
    mock_prisma.save_health_check_result = AsyncMock(return_value={"id": "row"})

    persisted = await _save_health_check_results_if_changed(
        mock_prisma, _two_model_results(), {}, 1234567890.0, "background_health_check"
    )

    assert (persisted, mock_prisma.save_health_check_result.await_count) == (True, 2)


@pytest.mark.asyncio
async def test_save_health_check_results_if_changed_reports_failure_when_a_write_returns_none():
    """save_health_check_result swallows DB errors and returns None; that must surface as False."""
    mock_prisma = MagicMock()
    mock_prisma.save_health_check_result = AsyncMock(side_effect=[{"id": "row"}, None])

    persisted = await _save_health_check_results_if_changed(
        mock_prisma, _two_model_results(), {}, 1234567890.0, "background_health_check"
    )

    assert (persisted, mock_prisma.save_health_check_result.await_count) == (False, 2)


@pytest.mark.asyncio
async def test_save_health_check_results_if_changed_reports_success_when_nothing_needed_writing():
    mock_prisma = MagicMock()
    mock_prisma.save_health_check_result = AsyncMock()
    model_results = {
        ("model-1", "gpt-4"): {
            "model_name": "gpt-4",
            "model_id": "model-1",
            "healthy_count": 1,
            "unhealthy_count": 0,
            "error_message": None,
        },
    }
    latest_checks_map = {
        ("model-1", "gpt-4"): MagicMock(status="healthy", checked_at=datetime.now(timezone.utc) - timedelta(minutes=5)),
    }

    persisted = await _save_health_check_results_if_changed(
        mock_prisma, model_results, latest_checks_map, 1234567890.0, "background_health_check"
    )

    assert (persisted, mock_prisma.save_health_check_result.await_count) == (True, 0)


def _one_model_setup():
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "model_info": {"id": "model-123"},
            "litellm_params": {"model": "gpt-3.5-turbo"},
        },
    ]
    return model_list, [{"model": "gpt-3.5-turbo"}], []


@pytest.mark.asyncio
async def test_save_background_health_checks_to_db_returns_false_when_a_write_fails():
    mock_prisma = MagicMock()
    mock_prisma.db.query_raw = AsyncMock(return_value=[])
    mock_prisma.save_health_check_result = AsyncMock(return_value=None)
    model_list, healthy_endpoints, unhealthy_endpoints = _one_model_setup()

    persisted = await save_background_health_checks_to_db(
        mock_prisma, model_list, healthy_endpoints, unhealthy_endpoints, 1234567890.0, "background_health_check"
    )

    assert (persisted, mock_prisma.save_health_check_result.await_count) == (False, 1)


@pytest.mark.asyncio
async def test_save_background_health_checks_to_db_writes_nothing_when_the_latest_row_read_fails(mock_prisma):
    """
    A failed dedup read must not read as an empty table. Treated that way, every model was written on every
    cycle by every pod while the read kept failing, which is what filled the table in production.
    """
    mock_prisma.db.query_raw = AsyncMock(side_effect=RuntimeError("db down"))
    mock_prisma.save_health_check_result = AsyncMock(return_value={"id": "row"})
    model_list, healthy_endpoints, unhealthy_endpoints = _one_model_setup()

    persisted = await save_background_health_checks_to_db(
        mock_prisma, model_list, healthy_endpoints, unhealthy_endpoints, 1234567890.0, "background_health_check"
    )

    assert (persisted, mock_prisma.save_health_check_result.await_count) == (False, 0)


@pytest.mark.asyncio
async def test_save_background_health_checks_to_db_no_prisma():
    """Test graceful handling when no prisma client"""
    result = await save_background_health_checks_to_db(None, [], [], [], 0.0, "background_health_check")
    assert result is False


@pytest.mark.asyncio
async def test_save_background_health_checks_to_db_exception_handling():
    """Test exception handling in background health check save"""
    mock_prisma = MagicMock()
    mock_prisma.db.query_raw = AsyncMock(side_effect=Exception("DB Error"))

    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "model_info": {"id": "model-123"},
            "litellm_params": {"model": "gpt-3.5-turbo"},
        },
    ]

    # Must not raise (the health check loop has to survive a DB outage) but must report
    # the failure, so the window lock can be released for another pod to retry
    persisted = await save_background_health_checks_to_db(
        mock_prisma, model_list, [], [], 0.0, "background_health_check"
    )

    assert persisted is False


def _raw_latest_row(model_name: str, model_id, checked_at: datetime) -> dict:
    return {
        "health_check_id": f"hc-{model_id or 'no-id'}-{model_name}",
        "model_name": model_name,
        "model_id": model_id,
        "status": "healthy",
        "healthy_count": 1,
        "unhealthy_count": 0,
        "error_message": None,
        "response_time_ms": 10.0,
        "details": None,
        "checked_by": "pod-1",
        "checked_at": checked_at.isoformat(),
        "created_at": checked_at.isoformat(),
        "updated_at": checked_at.isoformat(),
    }


@pytest.mark.asyncio
async def test_get_all_latest_health_checks_keeps_every_distinct_group_with_its_own_checked_at(mock_prisma):
    """
    Postgres owns the dedup. (id, name), (other id, name) and (NULL, name) are distinct groups and each row
    must arrive typed, with its own checked_at, for the 1h re-save compare and the id-or-name lookup key.
    """
    now = datetime.now(timezone.utc)
    mock_prisma.db.query_raw = AsyncMock(
        return_value=[
            _raw_latest_row("gpt-3.5-turbo", "model-123", now - timedelta(minutes=1)),
            _raw_latest_row("gpt-3.5-turbo", "model-456", now - timedelta(minutes=5)),
            _raw_latest_row("gpt-4", "deployment-abc", now - timedelta(minutes=2)),
            _raw_latest_row("gpt-4", None, now - timedelta(minutes=3)),
        ]
    )

    result = await mock_prisma.get_all_latest_health_checks()

    assert {(check.model_id, check.model_name): check.checked_at for check in result} == {
        ("model-123", "gpt-3.5-turbo"): now - timedelta(minutes=1),
        ("model-456", "gpt-3.5-turbo"): now - timedelta(minutes=5),
        ("deployment-abc", "gpt-4"): now - timedelta(minutes=2),
        (None, "gpt-4"): now - timedelta(minutes=3),
    }


@pytest.mark.asyncio
async def test_save_background_health_checks_compares_raw_checked_at_against_utc_now(mock_prisma):
    """
    Raw rows carry ISO strings and the engine may omit the offset. A naive checked_at would TypeError
    inside the 1h compare, be swallowed, and silently stop every save; a stale row must still re-save.
    """
    stale = (datetime.now(timezone.utc) - timedelta(hours=2)).replace(tzinfo=None)
    fresh = datetime.now(timezone.utc) - timedelta(minutes=5)
    mock_prisma.db.query_raw = AsyncMock(
        return_value=[
            _raw_latest_row("stale-model", "stale-id", stale),
            _raw_latest_row("fresh-model", "fresh-id", fresh),
        ]
    )
    mock_prisma.save_health_check_result = AsyncMock()
    model_list = [
        {"model_name": "stale-model", "model_info": {"id": "stale-id"}, "litellm_params": {"model": "openai/stale"}},
        {"model_name": "fresh-model", "model_info": {"id": "fresh-id"}, "litellm_params": {"model": "openai/fresh"}},
    ]

    await save_background_health_checks_to_db(
        mock_prisma,
        model_list,
        [{"model": "openai/stale"}, {"model": "openai/fresh"}],
        [],
        time.time(),
        "pod-1",
    )
    await asyncio.sleep(0)

    assert [call.kwargs["model_id"] for call in mock_prisma.save_health_check_result.await_args_list] == ["stale-id"]


@pytest.mark.asyncio
async def test_latest_health_checks_endpoint_serialises_raw_rows(monkeypatch):
    row = LatestHealthCheckRow(
        health_check_id="hc-1",
        model_name="gpt-4",
        model_id="deployment-abc",
        status="healthy",
        healthy_count=1,
        unhealthy_count=0,
        error_message=None,
        response_time_ms=12.5,
        details='{"region": "eu"}',
        checked_by="pod-1",
        checked_at=datetime(2026, 8, 25),
        created_at=datetime(2026, 8, 25, tzinfo=timezone.utc),
        updated_at=datetime(2026, 8, 25, tzinfo=timezone.utc),
    )
    prisma = MagicMock()
    prisma.get_all_latest_health_checks = AsyncMock(return_value=(row,))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)

    response = await latest_health_checks_endpoint(user_api_key_dict=UserAPIKeyAuth())

    assert response == {
        "latest_health_checks": {
            "deployment-abc": {
                "health_check_id": "hc-1",
                "model_name": "gpt-4",
                "model_id": "deployment-abc",
                "status": "healthy",
                "healthy_count": 1,
                "unhealthy_count": 0,
                "error_message": None,
                "response_time_ms": 12.5,
                "details": {"region": "eu"},
                "checked_by": "pod-1",
                "checked_at": "2026-08-25T00:00:00+00:00",
                "created_at": "2026-08-25T00:00:00+00:00",
            }
        },
        "total_models": 1,
    }


@pytest.mark.asyncio
async def test_perform_health_check_and_save_passes_model_id_to_perform_health_check():
    """Test that _perform_health_check_and_save passes model_id to perform_health_check so health checks run by model id."""
    model_list = [
        {
            "model_name": "gpt-4",
            "model_info": {"id": "deployment-abc"},
            "litellm_params": {"model": "gpt-4"},
        },
    ]
    healthy = [{"model": "gpt-4"}]
    unhealthy = []

    async def mock_perform_health_check(
        model_list,
        model=None,
        cli_model=None,
        details=True,
        model_id=None,
        max_concurrency=None,
        **kwargs,
    ):
        return healthy, unhealthy, {}

    with patch(
        "litellm.proxy.health_endpoints._health_endpoints.perform_health_check",
        side_effect=mock_perform_health_check,
    ) as mock_perform:
        result = await _perform_health_check_and_save(
            model_list=model_list,
            target_model=None,
            recorded_model_name=None,
            cli_model=None,
            details=True,
            prisma_client=None,
            start_time=0.0,
            user_id="user-1",
            model_id="deployment-abc",
        )

    mock_perform.assert_called_once()
    call_kwargs = mock_perform.call_args[1]
    assert call_kwargs["model_id"] == "deployment-abc"
    assert result["healthy_count"] == 1
    assert result["unhealthy_count"] == 0


@pytest.mark.asyncio
async def test_perform_health_check_and_save_forwards_skip_disabled_background_flag():
    """health_check_skip_disabled_background_models should reach perform_health_check."""
    model_list = [
        {
            "model_name": "gpt-4",
            "model_info": {"id": "deployment-abc"},
            "litellm_params": {"model": "gpt-4"},
        },
    ]

    async def mock_perform_health_check(**kwargs):
        return [], [], {}

    with patch(
        "litellm.proxy.health_endpoints._health_endpoints.perform_health_check",
        side_effect=mock_perform_health_check,
    ) as mock_perform:
        await _perform_health_check_and_save(
            model_list=model_list,
            target_model=None,
            recorded_model_name=None,
            cli_model=None,
            details=True,
            prisma_client=None,
            start_time=0.0,
            user_id="user-1",
            model_id=None,
            health_check_skip_disabled_background_models=True,
        )

    call_kwargs = mock_perform.call_args[1]
    assert call_kwargs["health_check_skip_disabled_background_models"] is True


@pytest.mark.asyncio
async def test_perform_health_check_narrows_to_a_team_deployment_by_its_public_name():
    """``/health?model=<team_public_model_name>`` must probe the team deployment, not an empty list."""
    from litellm.proxy.health_check import perform_health_check

    team_deployment = {
        "model_name": "bedrock-nova_team-b_9f2c",
        "litellm_params": {"model": "bedrock/us.amazon.nova-2-lite-v1:0"},
        "model_info": {"id": "id-team-b", "team_id": "team-b", "team_public_model_name": "bedrock-nova"},
    }
    other_deployment = {
        "model_name": "gpt-5.4-mini",
        "litellm_params": {"model": "openai/gpt-5.4-mini"},
        "model_info": {"id": "id-openai"},
    }
    probe = AsyncMock(return_value=([{"model": "bedrock/us.amazon.nova-2-lite-v1:0", "model_id": "id-team-b"}], [], {}))

    with patch(  # test-quality-ok: the deployments handed to the probe are the assertion; no injection seam
        "litellm.proxy.health_check._perform_health_check", probe
    ):
        healthy, unhealthy, _ = await perform_health_check(
            model_list=[team_deployment, other_deployment], model="bedrock-nova", team_id="team-b"
        )

    assert [m["model_info"]["id"] for m in probe.call_args.args[0]] == ["id-team-b"]
    assert [ep["model_id"] for ep in healthy] == ["id-team-b"]
    assert unhealthy == []


@pytest.mark.asyncio
async def test_perform_health_check_keeps_a_public_name_off_another_team():
    """A team's public model name is not a global alias: a caller from another team must not probe its deployment."""
    from litellm.proxy.health_check import perform_health_check

    team_deployment = {
        "model_name": "bedrock-nova_team-b_9f2c",
        "litellm_params": {"model": "bedrock/us.amazon.nova-2-lite-v1:0"},
        "model_info": {"id": "id-team-b", "team_id": "team-b", "team_public_model_name": "bedrock-nova"},
    }
    probe = AsyncMock(return_value=([{"model": "bedrock/us.amazon.nova-2-lite-v1:0", "model_id": "id-team-b"}], [], {}))

    with patch(  # test-quality-ok: the deployments handed to the probe are the assertion; no injection seam
        "litellm.proxy.health_check._perform_health_check", probe
    ):
        healthy, unhealthy, _ = await perform_health_check(
            model_list=[team_deployment], model="bedrock-nova", team_id="team-a"
        )

    probe.assert_not_awaited()
    assert healthy == []
    assert unhealthy == []


_GLOBAL_DEPLOYMENT = {
    "model_name": "bedrock-nova",
    "litellm_params": {"model": "bedrock/us.amazon.nova-2-lite-v1:0"},
    "model_info": {"id": "id-bedrock"},
}
_TEAM_B_COPY = {
    "model_name": "bedrock-nova_team-b_9f2c",
    "litellm_params": {"model": "bedrock/us.amazon.nova-2-lite-v1:0"},
    "model_info": {"id": "id-team-b", "team_id": "team-b", "team_public_model_name": "bedrock-nova"},
}
_GLOBAL_BARE_NAME = {
    "model_name": "gpt-5.4-nano",
    "litellm_params": {"model": "gpt-5.4-nano"},
    "model_info": {"id": "id-nano"},
}
_TEAM_B_BARE_COPY = {
    "model_name": "gpt-5.4-nano_team-b_7c3d",
    "litellm_params": {"model": "gpt-5.4-nano"},
    "model_info": {"id": "id-nano-team-b", "team_id": "team-b", "team_public_model_name": "gpt-5.4-nano"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "model", "model_list", "expected_ids"),
    [
        (None, "bedrock-nova", [_TEAM_B_COPY], ["id-team-b"]),
        (None, "bedrock-nova", [_GLOBAL_DEPLOYMENT, _TEAM_B_COPY], ["id-bedrock"]),
        ("team-b", "bedrock-nova", [_GLOBAL_DEPLOYMENT, _TEAM_B_COPY], ["id-team-b"]),
        ("team-b", "gpt-5.4-nano", [_GLOBAL_BARE_NAME, _TEAM_B_BARE_COPY], ["id-nano-team-b"]),
        (None, "gpt-5.4-nano", [_GLOBAL_BARE_NAME, _TEAM_B_BARE_COPY], ["id-nano"]),
        (None, "bedrock/us.amazon.nova-2-lite-v1:0", [_GLOBAL_DEPLOYMENT, _TEAM_B_COPY], ["id-bedrock", "id-team-b"]),
    ],
    ids=[
        "a team-less caller reaches a public name nothing else carries",
        "model_name wins over a public name for a team-less caller",
        "a team's own copy wins over the global model_name",
        "a team's own copy wins over a litellm_params.model equal to the public name",
        "model_name wins over a litellm_params.model equal to it for a team-less caller",
        "a provider model string no name carries still matches litellm_params.model",
    ],
)
async def test_perform_health_check_targets_a_name_the_way_a_request_for_it_routes(
    team_id, model, model_list, expected_ids
):
    """``/health?model=<name>`` probes the deployments a request for that name from the same caller would route to."""
    from litellm.proxy.health_check import perform_health_check

    probe = AsyncMock(
        return_value=([{"model": "bedrock/us.amazon.nova-2-lite-v1:0", "model_id": i} for i in expected_ids], [], {})
    )

    with patch(  # test-quality-ok: the deployments handed to the probe are the assertion; no injection seam
        "litellm.proxy.health_check._perform_health_check", probe
    ):
        healthy, unhealthy, _ = await perform_health_check(model_list=model_list, model=model, team_id=team_id)

    assert [m["model_info"]["id"] for m in probe.call_args.args[0]] == expected_ids
    assert [ep["model_id"] for ep in healthy] == expected_ids
    assert unhealthy == []


def test_parse_background_health_check_model_groups_unset_returns_none():
    from litellm.proxy.health_check import parse_background_health_check_model_groups

    assert parse_background_health_check_model_groups(None) is None
    assert parse_background_health_check_model_groups({}) is None
    assert parse_background_health_check_model_groups({"background_health_check_model_groups": None}) is None


def test_parse_background_health_check_model_groups_list_returns_frozenset():
    from litellm.proxy.health_check import parse_background_health_check_model_groups

    parsed = parse_background_health_check_model_groups(
        {"background_health_check_model_groups": ["prod-openai", "prod-claude"]}
    )
    assert parsed == frozenset({"prod-openai", "prod-claude"})


@pytest.mark.parametrize("bad_value", ["prod-openai", 42, {"a": 1}, [1, 2], [None]])
def test_parse_background_health_check_model_groups_malformed_raises(bad_value):
    from litellm.proxy.health_check import parse_background_health_check_model_groups

    with pytest.raises(ValueError, match="must be a list of model group names"):
        parse_background_health_check_model_groups({"background_health_check_model_groups": bad_value})


def test_filter_deployments_to_model_groups():
    from litellm.proxy.health_check import filter_deployments_to_model_groups

    model_list = [
        {"model_name": "prod-openai", "model_info": {"id": "a"}},
        {"model_name": "internal-claude", "model_info": {"id": "b"}},
        {"model_name": "prod-openai", "model_info": {"id": "c"}},
    ]

    assert filter_deployments_to_model_groups(model_list, None) == tuple(model_list)
    assert filter_deployments_to_model_groups(model_list, frozenset({"prod-openai"})) == (model_list[0], model_list[2])
    assert filter_deployments_to_model_groups(model_list, frozenset()) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pricing", [{"base_model": "gpt-5.4"}, {"input_cost_per_token": 0.02, "output_cost_per_token": 0.03}]
)
@pytest.mark.parametrize("deployment_id", [None, "alternate-probe-deployment"])
@pytest.mark.parametrize("override", ["health_check_model", "health_check_params", "same_model"])
async def test_alternate_health_check_model_uses_its_own_price(
    pricing: dict[str, object], deployment_id: str | None, override: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: Final[asyncio.Queue[StandardLoggingPayload]] = asyncio.Queue()

    class SpendCapture(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            events.put_nowait(TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"]))

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "_async_success_callback", [SpendCapture()])
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        PrismaClient(
            database_url="postgresql://test:test@localhost/test", proxy_logging_obj=proxy_server.proxy_logging_obj
        ),
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "health-probe",
        {
            "input_cost_per_token": 0.00001,
            "output_cost_per_token": 0.00002,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "gpt-5.4",
        {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002, "litellm_provider": "openai", "mode": "chat"},
    )
    if deployment_id is not None:
        monkeypatch.setitem(
            litellm.model_cost, deployment_id, {**pricing, "litellm_provider": "openai", "mode": "chat"}
        )
    params: Final = {"api_base": "https://health-test.example/v1", "api_key": "test-key"}
    model_info: Final = {
        **pricing,
        **(
            {"health_check_params": {"model": "openai/health-probe"}}
            if override == "health_check_params"
            else {"health_check_model": "openai/health-probe"}
        ),
        **({"id": deployment_id} if deployment_id is not None else {}),
    }
    payload: Final = {
        "id": "chatcmpl-health-probe",
        "object": "chat.completion",
        "created": 1,
        "model": "health-probe",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    with respx.mock:
        respx.post("https://health-test.example/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=payload)
        )
        await litellm.acompletion(
            model="openai/health-probe",
            messages=[{"role": "user", "content": "test"}],
            litellm_metadata={"model_info": model_info} if override == "same_model" else {},
            **params,
        )
        normal: Final = await asyncio.wait_for(events.get(), timeout=10)
        result: Final = await probe_model_connection(
            request=Request({"type": "http", "headers": []}),
            mode="chat",
            litellm_params={"model": "openai/health-probe" if override == "same_model" else "openai/gpt-5.4", **params},
            model_info=model_info,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
        assert result["status"] == "success", result
        health: Final = await asyncio.wait_for(events.get(), timeout=10)

    assert health["call_type"] == normal["call_type"]
    assert health["model"] == normal["model"]
    assert health["response_cost"] == normal["response_cost"]
    assert health["response_cost"] > 0
    assert health["model_id"] == (deployment_id or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_model", "requested_model"),
    [("openai/health-probe", "health-probe"), ("health-probe", "openai/health-probe")],
)
async def test_equivalent_health_check_model_names_keep_deployment_prices(
    stored_model: str, requested_model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: Final[asyncio.Queue[StandardLoggingPayload]] = asyncio.Queue()

    class SpendCapture(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            events.put_nowait(TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"]))

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "_async_success_callback", [SpendCapture()])
    monkeypatch.setitem(
        litellm.model_cost,
        "health-probe",
        {
            "input_cost_per_token": 0.00001,
            "output_cost_per_token": 0.00002,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    params: Final = {
        "api_base": "https://equivalent-health.example/v1",
        "api_key": "test-key",
        "custom_llm_provider": "openai",
    }
    deployment_id: Final = "priced-health-deployment"
    model_info: Final = {
        "id": deployment_id,
        "mode": "chat",
        "input_cost_per_token": 0.02,
        "output_cost_per_token": 0.03,
    }
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "priced-health",
                "litellm_params": {"model": stored_model, **params},
                "model_info": model_info,
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        PrismaClient(
            database_url="postgresql://test:test@localhost/test", proxy_logging_obj=proxy_server.proxy_logging_obj
        ),
    )
    payload: Final = {
        "id": "chatcmpl-equivalent-health",
        "object": "chat.completion",
        "created": 1,
        "model": "health-probe",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    with respx.mock:
        respx.post("https://equivalent-health.example/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=payload)
        )
        result: Final = await probe_model_connection(
            request=Request({"type": "http", "headers": []}),
            mode="chat",
            litellm_params={"model": requested_model, "custom_llm_provider": "openai"},
            model_info={"id": deployment_id},
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
        assert result["status"] == "success", result
        health: Final = await asyncio.wait_for(events.get(), timeout=10)

    assert health["response_cost"] == 10 * model_info["input_cost_per_token"] + 5 * model_info["output_cost_per_token"]
    assert health["model"] == "health-probe"
    assert health["model_id"] == deployment_id


def test_health_check_without_deployment_model_keeps_probe_but_drops_deployment_prices() -> None:
    deployment_info: Final = {
        "id": "probe-deployment",
        "base_model": "openai/deployment-model",
        "input_cost_per_token": 0.02,
        "output_cost_per_token": 0.03,
    }
    probe_model: Final = "openai/health-probe"

    probe_params: Final = update_litellm_params_for_health_check(
        model_info={"mode": "chat", "health_check_model": probe_model},
        litellm_params={"model_info": deployment_info},
    )

    assert probe_params["model"] == probe_model
    assert probe_params["model_info"] == {"id": deployment_info["id"]}


@pytest.mark.parametrize(("model", "expected"), [("health-probe", True), ("other-health-probe", False)])
def test_chatgpt_health_check_model_comparison_does_not_access_credentials(
    model: str, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_auth_file_access(*args: object, **kwargs: object) -> None:
        pytest.fail("Health-check model comparison accessed the ChatGPT auth file")

    monkeypatch.setattr(chatgpt_authenticator, "open", forbidden_auth_file_access, raising=False)

    assert (
        _same_health_check_model("chatgpt/health-probe", {"model": model, "custom_llm_provider": "chatgpt"}) is expected
    )


_MAPPING_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_CHECK_RESULT_ADAPTER: Final = TypeAdapter(
    tuple[tuple[Mapping[str, object], ...], tuple[Mapping[str, object], ...], object]
)
_AGGREGATE_ADAPTER: Final = TypeAdapter(Mapping[tuple[str | None, str], Mapping[str, object]])
_WILDCARD_SERVED: Final = "bedrock/us.anthropic.claude-opus-4-8"
_EXACT: Final = "bedrock/us.anthropic.claude-sonnet-4-6"
_ALIAS: Final = "bedrock/fast"


def _wildcard_router(wildcard_info: dict[str, object]) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "bedrock/*",
                "litellm_params": {"model": "bedrock/*", "aws_region_name": "us-east-1"},
                "model_info": {"id": "wildcard", **wildcard_info},
            },
            {"model_name": _EXACT, "litellm_params": {"model": _EXACT}, "model_info": {"id": "exact"}},
        ],
        model_group_alias={_ALIAS: _EXACT},
    )


def _field(child: Mapping[str, object], section: str) -> Mapping[str, object]:
    return _MAPPING_ADAPTER.validate_python(child[section])


def _probe_request(child: Mapping[str, object]) -> Mapping[str, object]:
    return _MAPPING_ADAPTER.validate_python(
        update_litellm_params_for_health_check(
            dict(_MAPPING_ADAPTER.validate_python(child["model_info"])),
            dict(_MAPPING_ADAPTER.validate_python(child["litellm_params"])),
        )
    )


def test_public_wildcard_children_checks_only_names_a_wildcard_alone_serves():
    router: Final = _wildcard_router(
        {"health_check_model": "bedrock/us.anthropic.claude-haiku-4-5", "health_check_timeout": 120}
    )

    children: Final = public_wildcard_children(
        [_WILDCARD_SERVED, _WILDCARD_SERVED, _EXACT, _ALIAS, "openai/unserved"], router, None
    )

    assert [(c["model_name"], _field(c, "litellm_params")["model"]) for c in children] == [
        (_WILDCARD_SERVED, _WILDCARD_SERVED)
    ]
    assert _field(children[0], "litellm_params")["aws_region_name"] == "us-east-1"
    assert _field(children[0], "model_info")["health_check_timeout"] == 120
    assert _probe_request(children[0])["model"] == _WILDCARD_SERVED.removeprefix("bedrock/")


def _two_region_bedrock_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "bedrock/*",
                "litellm_params": {"model": "bedrock/*", "aws_region_name": region},
                "model_info": {"id": f"wildcard-{region}"},
            }
            for region in ("us-east-1", "us-west-2")
        ]
    )


def _child_ids(children: tuple[Mapping[str, object], ...]) -> list[object]:
    return [_MAPPING_ADAPTER.validate_python(c["model_info"])["id"] for c in children]


def test_public_wildcard_children_get_an_id_that_is_stable_and_differs_per_wildcard():
    first: Final = _child_ids(public_wildcard_children([_WILDCARD_SERVED], _two_region_bedrock_router(), None))
    again: Final = _child_ids(public_wildcard_children([_WILDCARD_SERVED], _two_region_bedrock_router(), None))

    assert first == again
    assert len(set(first)) == 2
    assert not {"wildcard-us-east-1", "wildcard-us-west-2"} & set(first)


def test_public_wildcard_children_resolve_each_probe_mode_from_its_own_model():
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*"},
                "model_info": {"id": "wildcard", "mode": "chat", "health_check_max_tokens": 5},
            }
        ]
    )

    children: Final = public_wildcard_children(["openai/text-embedding-3-large"], router, None)

    assert [
        resolve_health_check_mode(
            _MAPPING_ADAPTER.validate_python(c["model_info"]), _MAPPING_ADAPTER.validate_python(c["litellm_params"])
        )
        for c in children
    ] == ["embedding"]
    assert "max_tokens" not in _probe_request(children[0])


def test_public_wildcard_children_do_not_carry_the_wildcard_base_model():
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*"},
                "model_info": {"id": "wildcard", "base_model": "gpt-audio-1.5"},
            }
        ]
    )

    children: Final = public_wildcard_children(["openai/gpt-5.5"], router, None)

    assert "modalities" not in _probe_request(children[0])


def test_public_wildcard_children_check_an_alias_target_only_a_wildcard_serves_under_the_alias():
    target: Final = "bedrock/us.anthropic.claude-haiku-4-5"
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "bedrock/*", "litellm_params": {"model": "bedrock/*"}, "model_info": {"id": "wildcard"}},
            {"model_name": _EXACT, "litellm_params": {"model": _EXACT}, "model_info": {"id": "exact"}},
        ],
        model_group_alias={"bedrock/fast": target, "bedrock/steady": _EXACT},
    )

    children: Final = public_wildcard_children(["bedrock/fast", "bedrock/steady"], router, None)

    assert [(c["model_name"], _field(c, "litellm_params")["model"]) for c in children] == [("bedrock/fast", target)]


class _LatestRows:
    def __init__(self, rows: list[object]) -> None:
        self.rows = rows

    async def query_raw(self, *_args: object) -> list[object]:
        return self.rows


class _RecordingPrisma:
    def __init__(self, latest_rows: list[object] | None = None) -> None:
        self.db = _LatestRows(latest_rows or [])
        self.saved: list[Mapping[str, object]] = []

    async def save_health_check_result(self, **row: object) -> Mapping[str, object]:
        self.saved.append(row)
        return row


@pytest.mark.asyncio
async def test_alias_and_target_published_together_are_probed_once_and_saved_under_both_names():
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "mock_response": "ok"},
                "model_info": {"id": "wildcard"},
            }
        ],
        model_group_alias={"openai/fast": "openai/gpt-5.5"},
    )
    children: Final = list(public_wildcard_children(["openai/fast", "openai/gpt-5.5"], router, None))
    prisma_client: Final = _RecordingPrisma()

    healthy, unhealthy, _ = _CHECK_RESULT_ADAPTER.validate_python(await perform_health_check(children))
    await save_background_health_checks_to_db(
        prisma_client, children, list(healthy), list(unhealthy), time.time(), "pod-1"
    )

    assert len(healthy) + len(unhealthy) == 1
    assert sorted((row["model_name"], row["status"]) for row in prisma_client.saved) == [
        ("openai/fast", "healthy"),
        ("openai/gpt-5.5", "healthy"),
    ]


@pytest.mark.asyncio
async def test_a_wildcard_child_probe_sends_the_secret_behind_the_wildcard_api_key_reference(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("WILDCARD_HEALTH_KEY", "resolved-wildcard-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "oidc/env/WILDCARD_HEALTH_KEY",
                    "api_base": "https://wildcard-health.example/v1",
                },
                "model_info": {"id": "wildcard"},
            }
        ]
    )
    children: Final = list(public_wildcard_children(["openai/gpt-5.5"], router, None))
    payload: Final = {
        "id": "chatcmpl-wildcard-health",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-5.5",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }

    with respx.mock:
        route: Final = respx.post("https://wildcard-health.example/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=payload)
        )
        healthy, unhealthy, _ = _CHECK_RESULT_ADAPTER.validate_python(await perform_health_check(children))

    assert (len(healthy), len(unhealthy)) == (1, 0)
    assert [call.request.headers["authorization"] for call in route.calls] == ["Bearer resolved-wildcard-key"]


@pytest.mark.asyncio
async def test_a_newly_published_alias_is_saved_although_its_target_has_a_fresh_row_under_the_same_id():
    router: Final = litellm.Router(
        model_list=[{"model_name": "openai/*", "litellm_params": {"model": "openai/*"}, "model_info": {"id": "wc"}}],
        model_group_alias={"openai/fast": "openai/gpt-5.5"},
    )
    children: Final = list(public_wildcard_children(["openai/gpt-5.5", "openai/fast"], router, None))
    shared_id: Final = str(_field(children[0], "model_info")["id"])
    prisma_client: Final = _RecordingPrisma(
        [_raw_latest_row("openai/gpt-5.5", shared_id, datetime.now(timezone.utc) - timedelta(minutes=1))]
    )

    await save_background_health_checks_to_db(
        prisma_client, children, [{"model": "openai/gpt-5.5", "model_id": shared_id}], [], time.time(), "pod-1"
    )

    assert [row["model_name"] for row in prisma_client.saved] == ["openai/fast"]


def test_aggregate_health_check_results_matches_by_model_id_when_the_check_rewrote_the_model_string():
    model_list: Final = [
        {"model_name": "claude", "litellm_params": {"model": _WILDCARD_SERVED}, "model_info": {"id": "bedrock-claude"}},
        {"model_name": "gpt", "litellm_params": {"model": "openai/gpt-5.5"}, "model_info": {"id": "openai-gpt"}},
    ]

    result: Final = _AGGREGATE_ADAPTER.validate_python(
        _aggregate_health_check_results(
            _build_model_param_to_info_mapping(model_list),
            [{"model": _WILDCARD_SERVED.removeprefix("bedrock/"), "model_id": "bedrock-claude"}],
            [{"model": "openai/gpt-5.5", "model_id": "openai-gpt", "error": "throttled"}],
        )
    )

    assert {key: (value["healthy_count"], value["unhealthy_count"]) for key, value in result.items()} == {
        ("bedrock-claude", "claude"): (1, 0),
        ("openai-gpt", "gpt"): (0, 1),
    }


def test_public_wildcard_children_skip_a_wildcard_with_background_checks_disabled():
    router: Final = _wildcard_router({"disable_background_health_check": True})

    assert public_wildcard_children([_WILDCARD_SERVED], router, None) == ()


@pytest.mark.parametrize(
    "model_groups,checked",
    [({_WILDCARD_SERVED}, True), ({"bedrock/*"}, True), ({_EXACT}, False)],
)
def test_public_wildcard_children_honor_background_model_groups(model_groups: set[str], checked: bool):
    children: Final = public_wildcard_children([_WILDCARD_SERVED], _wildcard_router({}), frozenset(model_groups))

    assert [c["model_name"] for c in children] == ([_WILDCARD_SERVED] if checked else [])


def test_split_by_model_ids_passes_anything_without_a_listed_model_id_to_the_routing_part_untouched():
    from litellm.proxy.health_check import split_by_model_ids

    deployment: Final = {"model": "openai/explicit", "model_id": "explicit"}
    child: Final = {"model": "openai/gpt-5.5", "model_id": "child"}

    routing, children = split_by_model_ids(["healthy", deployment, child], frozenset({"child"}))

    assert routing == ("healthy", deployment)
    assert routing[1] is deployment
    assert children == (child,)


_EU_PROFILE_ARN: Final = "arn:aws:bedrock:eu-central-1:000000000000:application-inference-profile/nova"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,litellm_params,region",
    [
        ("bedrock/us-west-2/us.amazon.nova-pro-v1:0", {}, "us-west-2"),
        ("bedrock/us-west-2/us.amazon.nova-pro-v1:0", {"model_id": "us.amazon.nova-pro-v1:0"}, "us-west-2"),
        (
            "bedrock/us-west-2/us.amazon.nova-pro-v1:0",
            {"model_id": "us.amazon.nova-pro-v1:0", "aws_region_name": "us-east-2"},
            "us-east-2",
        ),
        ("bedrock/us-west-2/us.amazon.nova-pro-v1:0", {"model_id": _EU_PROFILE_ARN}, "eu-central-1"),
        (f"bedrock/converse/us-west-2/{_EU_PROFILE_ARN}", {}, "eu-central-1"),
    ],
)
@pytest.mark.usefixtures("httpx_transport")
async def test_a_region_path_bedrock_deployment_is_health_checked_in_its_arn_region_or_else_its_path_region(
    model: str, litellm_params: Mapping[str, str], region: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    deployment: Final = {
        "model_name": "nova-pro",
        "model_info": {"id": "nova-pro-deployment"},
        "litellm_params": {
            "model": model,
            "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
            "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
            **litellm_params,
        },
    }
    with respx.mock(assert_all_called=True) as router:
        served: Final = router.post(
            url__regex=rf"https://bedrock-runtime\.{region}\.amazonaws\.com/model/[^/]+/converse$"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
                },
            )
        )
        healthy, unhealthy, _ = await perform_health_check(model_list=[deployment])

    assert served.call_count == 1
    assert [endpoint["model_id"] for endpoint in healthy] == ["nova-pro-deployment"]
    assert unhealthy == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "litellm_params",
    [{}, {"model_id": "meta.llama3-1-8b-instruct-v1:0"}],
)
@pytest.mark.usefixtures("httpx_transport")
async def test_a_bedrock_deployment_with_a_region_after_its_handler_is_health_checked_where_chat_calls(
    litellm_params: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    deployment_params: Final = {
        "model": "bedrock/llama/us-west-2/meta.llama3-1-8b-instruct-v1:0",
        "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
        "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
        **litellm_params,
    }
    with respx.mock(assert_all_called=True) as router:
        served: Final = router.post(
            url__regex=r"https://bedrock-runtime\.[a-z0-9-]+\.amazonaws\.com/model/.+/invoke$"
        ).mock(
            return_value=httpx.Response(
                200,
                json={"generation": "ok", "prompt_token_count": 1, "generation_token_count": 1, "stop_reason": "stop"},
            )
        )
        await litellm.acompletion(messages=[{"role": "user", "content": "hi"}], max_tokens=1, **deployment_params)
        healthy, unhealthy, _ = await perform_health_check(
            model_list=[
                {"model_name": "llama", "model_info": {"id": "llama-deployment"}, "litellm_params": deployment_params}
            ]
        )

    chat_host, health_host = (call.request.url.host for call in served.calls)
    assert health_host == chat_host
    assert [endpoint["model_id"] for endpoint in healthy] == ["llama-deployment"]
    assert unhealthy == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "bedrock/async_invoke/us-gov-west-1/amazon.nova-2-multimodal-embeddings-v1:0",
        "bedrock/us-gov-west-1/async_invoke/amazon.nova-2-multimodal-embeddings-v1:0",
    ],
)
@pytest.mark.usefixtures("httpx_transport")
async def test_an_async_invoke_bedrock_embedding_deployment_is_health_checked_where_embeddings_call(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "us-gov-east-1")
    deployment_params: Final = {
        "model": model,
        "api_key": "<AWS_BEARER_TOKEN_BEDROCK>",
        "output_s3_uri": "s3://health-check-bucket/async-invoke-output/",
    }
    with respx.mock(assert_all_called=True) as router:
        started: Final = router.post(
            url__regex=r"https://bedrock-runtime\.[a-z0-9-]+\.amazonaws\.com/async-invoke$"
        ).mock(
            return_value=httpx.Response(
                200, json={"invocationArn": "arn:aws-us-gov:bedrock:us-gov-west-1:000000000000:async-invoke/job"}
            )
        )
        await litellm.aembedding(input=["hi"], **deployment_params)
        await perform_health_check(
            model_list=[
                {
                    "model_name": "nova-embed",
                    "model_info": {"id": "nova-embed-deployment", "mode": "embedding"},
                    "litellm_params": deployment_params,
                }
            ]
        )

    embedding_host, health_host = (call.request.url.host for call in started.calls)
    assert health_host == embedding_host


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_region", [{"aws_region_name": "us-east-1"}, {}])
@pytest.mark.usefixtures("httpx_transport")
async def test_a_region_path_bedrock_deployment_with_a_named_credential_is_health_checked_where_chat_calls(
    credential_region: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-1")
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="bedrock-credential",
                credential_values={
                    "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
                    "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
                    **credential_region,
                },
                credential_info={},
            )
        ],
    )
    deployment_params: Final = {
        "model": "bedrock/eu-central-1/us.amazon.nova-lite-v1:0",
        "model_id": "us.amazon.nova-lite-v1:0",
        "litellm_credential_name": "bedrock-credential",
    }
    with respx.mock(assert_all_called=True) as router:
        served: Final = router.post(
            url__regex=r"https://bedrock-runtime\.[a-z0-9-]+\.amazonaws\.com/model/[^/]+/converse$"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
                },
            )
        )
        await litellm.acompletion(messages=[{"role": "user", "content": "hi"}], max_tokens=1, **deployment_params)
        healthy, unhealthy, _ = await perform_health_check(
            model_list=[
                {
                    "model_name": "nova-lite",
                    "model_info": {"id": "nova-lite-deployment"},
                    "litellm_params": deployment_params,
                }
            ]
        )

    chat_host, health_host = (call.request.url.host for call in served.calls)
    assert health_host == chat_host
    assert [endpoint["model_id"] for endpoint in healthy] == ["nova-lite-deployment"]
    assert unhealthy == []


if __name__ == "__main__":
    pytest.main([__file__])
