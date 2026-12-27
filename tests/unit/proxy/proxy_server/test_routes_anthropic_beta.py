"""Pin tests for proxy_server.py Anthropic-beta-headers reload routes (PR3).

Routes covered:
- POST /reload/anthropic_beta_headers
- POST /schedule/anthropic_beta_headers_reload
- DELETE /schedule/anthropic_beta_headers_reload
- GET /schedule/anthropic_beta_headers_reload/status
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx2 as httpx
import pytest
from prisma.errors import DataError

from .conftest import VOLATILE_KEYS, normalize

# These routes return a "timestamp" ISO string that isn't in the default
# volatile-keys set — extend the set locally so dict-equality assertions
# can ignore it.
_VOLATILE = VOLATILE_KEYS | frozenset({"timestamp"})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_prisma_with_config(
    config_record=None,
):
    """Build a MagicMock prisma_client with a ``db.litellm_config`` namespace.

    The conftest's ``mock_prisma`` fixture stubs ``litellm_configtable`` but
    the anthropic-beta routes use ``prisma_client.db.litellm_config`` —
    a different attribute. Build one here so each test gets isolated state.
    """
    config = MagicMock()
    config.find_unique = AsyncMock(return_value=config_record)
    config.upsert = AsyncMock()
    config.delete = AsyncMock()

    db = MagicMock()
    db.litellm_config = config

    client = MagicMock()
    client.db = db
    return client


def _install_prisma(monkeypatch, prisma):
    from litellm.proxy import proxy_server as ps

    monkeypatch.setattr(ps, "prisma_client", prisma)


def _stub_reload_beta_headers(monkeypatch, return_value=None):
    """Replace ``litellm.anthropic_beta_headers_manager.reload_beta_headers_config``
    with a deterministic stub so the route never hits the network."""
    if return_value is None:
        return_value = {
            "anthropic": {"beta_headers": ["foo"]},
            "openai": {"beta_headers": ["bar"]},
            "provider_aliases": {"a": "b"},
            "description": "test",
        }
    import litellm.anthropic_beta_headers_manager as mgr

    stub = MagicMock(return_value=return_value)
    monkeypatch.setattr(mgr, "reload_beta_headers_config", stub)
    return stub


# ---------------------------------------------------------------------------
# POST /reload/anthropic_beta_headers
# ---------------------------------------------------------------------------


def test_reload_anthropic_beta_headers_admin_success(client, auth_as, monkeypatch):
    """Admin can trigger immediate reload — handler returns providers count and
    a success status. Pins the response dict shape."""
    from litellm.proxy._types import LitellmUserRoles

    _stub_reload_beta_headers(monkeypatch)
    prisma = _make_prisma_with_config(config_record=None)
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/anthropic_beta_headers")

    assert response.status_code == 200
    body = response.json()
    # Two non-alias keys: "anthropic", "openai"
    assert normalize(body, _VOLATILE) == {
        "message": "Anthropic beta headers configuration reloaded successfully! 2 providers updated.",
        "status": "success",
        "providers_count": 2,
        "timestamp": "<VOLATILE>",
    }
    # And the upsert was actually invoked (force_reload write).
    prisma.db.litellm_config.upsert.assert_awaited_once()


def test_reload_anthropic_beta_headers_preserves_existing_interval(
    client, auth_as, monkeypatch
):
    """When an existing reload config has an interval set, the force-reload
    write must preserve that interval (the route reads it back then upserts
    with the same number). This pins the read-then-write behaviour."""
    from litellm.proxy._types import LitellmUserRoles

    _stub_reload_beta_headers(monkeypatch)
    existing = SimpleNamespace(
        param_name="anthropic_beta_headers_reload_config",
        param_value={"interval_hours": 12, "force_reload": False},
    )
    prisma = _make_prisma_with_config(config_record=existing)
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/anthropic_beta_headers")

    assert response.status_code == 200
    # The update branch's interval_hours was sourced from the existing record.
    call_kwargs = prisma.db.litellm_config.upsert.await_args.kwargs
    data = call_kwargs["data"]
    update_payload = data["update"]["param_value"]
    parsed = (
        json.loads(update_payload)
        if isinstance(update_payload, str)
        else update_payload
    )
    assert parsed["interval_hours"] == 12
    assert parsed["force_reload"] is True


def test_reload_anthropic_beta_headers_not_admin_forbidden(client, auth_as):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.post("/reload/anthropic_beta_headers")

    assert response.status_code == 403
    assert "Admin role required" in response.json().get("detail", "")


def test_reload_anthropic_beta_headers_no_db_returns_500(client, auth_as, monkeypatch):
    """When prisma_client is None the handler raises 500 with a clear message."""
    from litellm.proxy._types import LitellmUserRoles

    _install_prisma(monkeypatch, None)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/anthropic_beta_headers")

    assert response.status_code == 500
    assert "Database connection not available" in response.json().get("detail", "")


def test_reload_anthropic_beta_headers_fetch_error_names_its_class(client, auth_as, monkeypatch):
    import litellm.anthropic_beta_headers_manager as mgr
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(mgr, "reload_beta_headers_config", MagicMock(side_effect=RuntimeError()))
    prisma = _make_prisma_with_config(config_record=None)
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/anthropic_beta_headers")

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to reload anthropic beta headers: RuntimeError"
    prisma.db.litellm_config.upsert.assert_not_awaited()


def test_reload_anthropic_beta_headers_db_timeout_names_the_error_without_promising_other_workers(client, auth_as, monkeypatch):
    import httpx2 as httpx

    from litellm.proxy._types import LitellmUserRoles

    _stub_reload_beta_headers(monkeypatch)
    prisma = _make_prisma_with_config(config_record=None)
    prisma.db.litellm_config.upsert = AsyncMock(side_effect=httpx.ReadTimeout(""))
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/anthropic_beta_headers")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Could not confirm that the anthropic beta headers reload was saved to the database (ReadTimeout). "
        "The proxy worker that handled this request reloaded its beta headers configuration, and other workers "
        "and pods may keep their current one."
    )


_BETA_RELOAD_NOT_SAVED = (
    "The anthropic beta headers reload was not saved to the database ({reason}). The proxy worker that handled this "
    "request reloaded its beta headers configuration, and other workers and pods keep their current one. Trying "
    "again is safe."
)


def test_reload_anthropic_beta_headers_failed_read_says_the_reload_was_not_saved(client, auth_as, monkeypatch):
    import httpx2 as httpx

    from litellm.proxy._types import LitellmUserRoles

    _stub_reload_beta_headers(monkeypatch)
    prisma = _make_prisma_with_config()
    prisma.db.litellm_config.find_unique = AsyncMock(side_effect=httpx.ReadTimeout(""))
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/anthropic_beta_headers")

    assert response.status_code == 500
    assert response.json()["detail"] == _BETA_RELOAD_NOT_SAVED.format(reason="ReadTimeout")
    prisma.db.litellm_config.upsert.assert_not_awaited()


_READ_ONLY_REFUSAL: Final = (
    "Error occurred during query execution:\nConnectorError(ConnectorError { user_facing_error: None, kind: "
    'QueryError(PostgresError { code: "25006", message: "cannot execute INSERT in a read-only transaction", '
    'severity: "ERROR" }) })'
)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (httpx.ConnectError(""), "ConnectError"),
        (DataError(data={"user_facing_error": {"message": _READ_ONLY_REFUSAL}}), f"DataError: {_READ_ONLY_REFUSAL}"),
    ],
    ids=["never_received", "refused"],
)
def test_reload_anthropic_beta_headers_write_that_never_applied_says_it_was_not_saved(
    client, auth_as, monkeypatch, error, reason
):
    from litellm.proxy._types import LitellmUserRoles

    _stub_reload_beta_headers(monkeypatch)
    prisma = _make_prisma_with_config()
    prisma.db.litellm_config.upsert = AsyncMock(side_effect=error)
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/anthropic_beta_headers")

    assert response.status_code == 500
    assert response.json()["detail"] == _BETA_RELOAD_NOT_SAVED.format(reason=reason)


@pytest.mark.parametrize(
    ("method", "path", "table_method", "log_prefix"),
    [
        ("post", "/reload/anthropic_beta_headers", "upsert", "Failed to reload anthropic beta headers: "),
        ("post", "/schedule/anthropic_beta_headers_reload?hours=6", "upsert", "Failed to schedule anthropic beta headers reload: "),
        ("delete", "/schedule/anthropic_beta_headers_reload", "delete", "Failed to cancel anthropic beta headers reload: "),
    ],
)
def test_anthropic_beta_headers_db_write_failure_logs_keep_their_failed_to_prefix(
    client, auth_as, monkeypatch, caplog, method, path, table_method, log_prefix
):
    import logging

    import httpx2 as httpx

    from litellm._logging import verbose_proxy_logger
    from litellm.proxy._types import LitellmUserRoles

    _stub_reload_beta_headers(monkeypatch)
    prisma = _make_prisma_with_config()
    setattr(prisma.db.litellm_config, table_method, AsyncMock(side_effect=httpx.ReadTimeout("")))
    _install_prisma(monkeypatch, prisma)
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)

    with auth_as(LitellmUserRoles.PROXY_ADMIN), caplog.at_level(logging.ERROR, logger=verbose_proxy_logger.name):
        response = getattr(client, method)(path)

    assert log_prefix + response.json()["detail"] in [record.getMessage() for record in caplog.records]


@pytest.mark.parametrize(
    ("method", "path", "table_method"),
    [
        ("post", "/reload/anthropic_beta_headers", "find_unique"),
        ("post", "/schedule/anthropic_beta_headers_reload?hours=6", "upsert"),
        ("delete", "/schedule/anthropic_beta_headers_reload", "delete"),
        ("get", "/schedule/anthropic_beta_headers_reload/status", "find_unique"),
    ],
)
def test_anthropic_beta_headers_routes_answer_503_when_the_database_client_is_disconnected(
    client, auth_as, monkeypatch, method, path, table_method
):
    import prisma

    from litellm.proxy._types import LitellmUserRoles

    _stub_reload_beta_headers(monkeypatch)
    db = _make_prisma_with_config()
    setattr(db.db.litellm_config, table_method, AsyncMock(side_effect=prisma.errors.ClientNotConnectedError()))
    _install_prisma(monkeypatch, db)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = getattr(client, method)(path)

    assert response.status_code == 503
    assert "ClientNotConnectedError" in response.json()["detail"]


# ---------------------------------------------------------------------------
# POST /schedule/anthropic_beta_headers_reload
# ---------------------------------------------------------------------------


def test_schedule_anthropic_beta_headers_reload_admin_success(
    client, auth_as, monkeypatch
):
    """Happy path: admin schedules every N hours — response echoes interval."""
    from litellm.proxy._types import LitellmUserRoles

    prisma = _make_prisma_with_config()
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post(
            "/schedule/anthropic_beta_headers_reload", params={"hours": 6}
        )

    assert response.status_code == 200
    assert normalize(response.json(), _VOLATILE) == {
        "message": "Anthropic beta headers reload scheduled for every 6 hours",
        "status": "success",
        "interval_hours": 6,
        "timestamp": "<VOLATILE>",
    }
    prisma.db.litellm_config.upsert.assert_awaited_once()


def test_schedule_anthropic_beta_headers_reload_zero_hours_400(
    client, auth_as, monkeypatch
):
    """``hours <= 0`` is rejected with 400 and a descriptive message."""
    from litellm.proxy._types import LitellmUserRoles

    prisma = _make_prisma_with_config()
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post(
            "/schedule/anthropic_beta_headers_reload", params={"hours": 0}
        )

    assert response.status_code == 400
    assert "Hours must be greater than 0" in response.json().get("detail", "")


def test_schedule_anthropic_beta_headers_reload_not_admin_forbidden(client, auth_as):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.post(
            "/schedule/anthropic_beta_headers_reload", params={"hours": 6}
        )

    assert response.status_code == 403
    assert "Admin role required" in response.json().get("detail", "")


def test_schedule_anthropic_beta_headers_reload_missing_hours_422(client, auth_as):
    """``hours`` is a required query param — omitting it is a FastAPI 422."""
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/schedule/anthropic_beta_headers_reload")

    assert response.status_code == 422
    assert "detail" in response.json()


def test_schedule_anthropic_beta_headers_reload_no_db_returns_500(client, auth_as, monkeypatch):
    from litellm.proxy._types import LitellmUserRoles

    _install_prisma(monkeypatch, None)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/schedule/anthropic_beta_headers_reload", params={"hours": 6})

    assert response.status_code == 500
    assert response.json()["detail"] == "Database connection not available"


def test_schedule_anthropic_beta_headers_reload_db_timeout_names_the_error(client, auth_as, monkeypatch):
    import httpx2 as httpx

    from litellm.proxy._types import LitellmUserRoles

    prisma = _make_prisma_with_config()
    prisma.db.litellm_config.upsert = AsyncMock(side_effect=httpx.ReadTimeout(""))
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/schedule/anthropic_beta_headers_reload", params={"hours": 6})

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Could not confirm that the anthropic beta headers reload schedule was saved (ReadTimeout). The change may "
        "still apply if the database write completes, and trying again is safe."
    )


# ---------------------------------------------------------------------------
# DELETE /schedule/anthropic_beta_headers_reload
# ---------------------------------------------------------------------------


def test_cancel_anthropic_beta_headers_reload_admin_success(
    client, auth_as, monkeypatch
):
    """Admin cancel: deletes the LiteLLM_Config row and returns success dict."""
    from litellm.proxy._types import LitellmUserRoles

    prisma = _make_prisma_with_config()
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.delete("/schedule/anthropic_beta_headers_reload")

    assert response.status_code == 200
    assert normalize(response.json(), _VOLATILE) == {
        "message": "Anthropic beta headers reload schedule cancelled",
        "status": "success",
        "timestamp": "<VOLATILE>",
    }
    prisma.db.litellm_config.delete.assert_awaited_once_with(
        where={"param_name": "anthropic_beta_headers_reload_config"}
    )


def test_cancel_anthropic_beta_headers_reload_not_admin_forbidden(client, auth_as):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.delete("/schedule/anthropic_beta_headers_reload")

    assert response.status_code == 403
    assert "Admin role required" in response.json().get("detail", "")


def test_cancel_anthropic_beta_headers_reload_no_db_returns_500(
    client, auth_as, monkeypatch
):
    from litellm.proxy._types import LitellmUserRoles

    _install_prisma(monkeypatch, None)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.delete("/schedule/anthropic_beta_headers_reload")

    assert response.status_code == 500
    assert response.json()["detail"] == "Database connection not available"


def test_cancel_anthropic_beta_headers_reload_db_timeout_names_the_error(client, auth_as, monkeypatch):
    import httpx2 as httpx

    from litellm.proxy._types import LitellmUserRoles

    prisma = _make_prisma_with_config()
    prisma.db.litellm_config.delete = AsyncMock(side_effect=httpx.ReadTimeout(""))
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.delete("/schedule/anthropic_beta_headers_reload")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Could not confirm that the anthropic beta headers reload schedule was cancelled (ReadTimeout). The change "
        "may still apply if the database write completes, and trying again is safe."
    )


# ---------------------------------------------------------------------------
# GET /schedule/anthropic_beta_headers_reload/status
# ---------------------------------------------------------------------------


def test_get_anthropic_beta_headers_reload_status_scheduled(
    client, auth_as, monkeypatch
):
    """When a config row with ``interval_hours`` is present, ``scheduled`` is True
    and ``interval_hours`` echoes the DB value. Pins the full response shape."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    record = SimpleNamespace(
        param_name="anthropic_beta_headers_reload_config",
        param_value={"interval_hours": 6, "force_reload": False},
    )
    prisma = _make_prisma_with_config(config_record=record)
    _install_prisma(monkeypatch, prisma)
    # No prior reload — next_run stays None.
    monkeypatch.setattr(ps, "last_anthropic_beta_headers_reload", None)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/anthropic_beta_headers_reload/status")

    assert response.status_code == 200
    assert normalize(response.json()) == {
        "scheduled": True,
        "interval_hours": 6,
        "last_run": None,
        "next_run": None,
    }


def test_get_anthropic_beta_headers_reload_status_not_scheduled_no_db(
    client, auth_as, monkeypatch
):
    """No DB connection: handler returns the unscheduled-status dict (not 500)."""
    from litellm.proxy._types import LitellmUserRoles

    _install_prisma(monkeypatch, None)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/anthropic_beta_headers_reload/status")

    assert response.status_code == 200
    assert normalize(response.json()) == {
        "scheduled": False,
        "interval_hours": None,
        "last_run": None,
        "next_run": None,
    }


def test_get_anthropic_beta_headers_reload_status_no_interval_unscheduled(
    client, auth_as, monkeypatch
):
    """Config row present but ``interval_hours`` is None → unscheduled response."""
    from litellm.proxy._types import LitellmUserRoles

    record = SimpleNamespace(
        param_name="anthropic_beta_headers_reload_config",
        param_value={"interval_hours": None, "force_reload": True},
    )
    prisma = _make_prisma_with_config(config_record=record)
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/anthropic_beta_headers_reload/status")

    assert response.status_code == 200
    assert normalize(response.json()) == {
        "scheduled": False,
        "interval_hours": None,
        "last_run": None,
        "next_run": None,
    }


def test_get_anthropic_beta_headers_reload_status_db_timeout_names_the_error(client, auth_as, monkeypatch):
    import httpx2 as httpx

    from litellm.proxy._types import LitellmUserRoles

    prisma = _make_prisma_with_config()
    prisma.db.litellm_config.find_unique = AsyncMock(side_effect=httpx.ReadTimeout(""))
    _install_prisma(monkeypatch, prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/anthropic_beta_headers_reload/status")

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to get anthropic beta headers reload status: ReadTimeout"


def test_get_anthropic_beta_headers_reload_status_not_admin_forbidden(client, auth_as):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.get("/schedule/anthropic_beta_headers_reload/status")

    assert response.status_code == 403
    assert "Admin role required" in response.json().get("detail", "")
