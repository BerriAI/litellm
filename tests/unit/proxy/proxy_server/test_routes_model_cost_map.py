"""Pin tests for proxy_server.py model cost map routes (PR3).

Routes covered:
- POST /reload/model_cost_map
- POST /schedule/model_cost_map_reload
- DELETE /schedule/model_cost_map_reload
- GET /schedule/model_cost_map_reload/status
- GET /model/cost_map/source
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from prisma.errors import DataError

from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map_provenance

from .conftest import VOLATILE_KEYS, normalize

# Some response bodies include a "timestamp" — extend the volatile set so
# dict-equality assertions remain stable.
_VOLATILE = VOLATILE_KEYS | frozenset({"timestamp"})

_SERVED_ETAG = 'W/"cost-map-etag"'
_ROOT_COST_MAP = Path(__file__).resolve().parents[4] / "model_prices_and_context_window.json"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _git_blob_id(body: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(body) + body, usedforsecurity=False).hexdigest()


@contextmanager
def _serving(body: bytes, etag: str) -> Iterator[str]:
    """A local HTTP server that answers every GET with ``body`` and ``etag``, so the native fetch runs for real."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("ETag", etag)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/model_prices_and_context_window.json"
    finally:
        server.shutdown()
        server.server_close()


def _attach_litellm_config(mock_prisma):
    """Attach a litellm_config table mock (not in conftest's _PRISMA_TABLES)."""
    table = MagicMock()
    table.find_unique = AsyncMock(return_value=None)
    table.find_first = AsyncMock(return_value=None)
    table.find_many = AsyncMock(return_value=[])
    table.upsert = AsyncMock()
    table.create = AsyncMock()
    table.update = AsyncMock()
    table.update_many = AsyncMock(return_value=1)
    table.delete = AsyncMock()
    table.delete_many = AsyncMock()
    mock_prisma.db.litellm_config = table
    return table


# ---------------------------------------------------------------------------
# POST /reload/model_cost_map
# ---------------------------------------------------------------------------


def test_reload_model_cost_map_happy(client, auth_as, monkeypatch, mock_prisma):
    """Admin can trigger a manual reload; handler returns model count + status."""
    from litellm.litellm_core_utils.get_model_cost_map import ModelCostMapReloaded
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    monkeypatch.setattr(
        "litellm.litellm_core_utils.get_model_cost_map.refetch_model_cost_map",
        AsyncMock(return_value=ModelCostMapReloaded(model_count=2)),
    )

    async def _fake_invalidate(name):
        return None

    monkeypatch.setattr(ps, "invalidate_config_param", _fake_invalidate)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/model_cost_map")
    assert response.status_code == 200
    body = normalize(response.json(), volatile=_VOLATILE)
    assert body == {
        "message": "Price data reloaded successfully! 2 models updated.",
        "status": "success",
        "models_count": 2,
        "timestamp": "<VOLATILE>",
        "source": "remote",
        "is_env_forced": False,
        **get_model_cost_map_provenance(),
    }
    assert table.upsert.await_count == 1
    update_payload = table.upsert.await_args.kwargs["data"]["update"]
    assert set(update_payload) == {"last_run_at", "reload_revision"}
    assert update_payload["reload_revision"] == {"increment": 1}


@pytest.mark.parametrize(
    "bundled_only_env",
    [{"LITELLM_LOCAL_MODEL_COST_MAP": "True"}, {"LITELLM_OFFLINE_MODE": "true"}],
    ids=["local_model_cost_map", "offline_mode"],
)
def test_reload_model_cost_map_says_nothing_was_fetched_when_the_bundled_map_is_forced(
    client, auth_as, monkeypatch, mock_prisma, bundled_only_env
):
    import litellm
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    monkeypatch.delenv("LITELLM_OFFLINE_MODE", raising=False)
    for name, value in bundled_only_env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("litellm.add_known_models", lambda model_cost_map=None: None)
    monkeypatch.setattr("litellm.model_cost", {}, raising=False)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/model_cost_map")

    assert response.status_code == 200, response.text
    assert normalize(response.json(), volatile=_VOLATILE) == {
        "message": (
            f"Reinstalled the bundled price data ({len(litellm.model_cost)} models). No remote price data was fetched "
            "because this proxy serves the bundled model cost map only "
            "(LITELLM_LOCAL_MODEL_COST_MAP=True or LITELLM_OFFLINE_MODE=true)."
        ),
        "status": "success",
        "models_count": len(litellm.model_cost),
        "timestamp": "<VOLATILE>",
        "source": "local",
        "is_env_forced": True,
        **get_model_cost_map_provenance(),
    }
    assert "gpt-4o" in litellm.model_cost
    assert table.upsert.await_count == 1, "other workers reinstall the bundled map too"


def test_reload_model_cost_map_surfaces_the_blob_id_of_the_bytes_served_on_every_status_surface(
    client, auth_as, monkeypatch, mock_prisma
):
    import litellm
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    body = _ROOT_COST_MAP.read_bytes()
    expected = {"source_revision": _git_blob_id(body), "etag": _SERVED_ETAG}
    monkeypatch.setattr("litellm.add_known_models", lambda model_cost_map=None: None)
    monkeypatch.setattr("litellm.model_cost", {}, raising=False)

    async def _fake_invalidate(name):
        return None

    monkeypatch.setattr(ps, "invalidate_config_param", _fake_invalidate)

    with _serving(body, _SERVED_ETAG) as url, auth_as(LitellmUserRoles.PROXY_ADMIN):
        monkeypatch.setattr(litellm, "model_cost_map_url", url)
        reload_response = client.post("/reload/model_cost_map")
        source_response = client.get("/model/cost_map/source")
        status_response = client.get("/schedule/model_cost_map_reload/status")
    public_response = client.get("/public/litellm_model_cost_map")

    assert reload_response.status_code == 200
    reload_body = reload_response.json()
    assert {key: reload_body[key] for key in expected} == expected
    assert (reload_body["status"], reload_body["source"], reload_body["is_env_forced"]) == ("success", "remote", False)
    assert source_response.status_code == 200
    source_body = source_response.json()
    assert {key: source_body[key] for key in expected} == expected
    assert source_body["source"] == "remote"
    assert status_response.status_code == 200
    assert {key: status_response.json()[key] for key in expected} == expected
    assert public_response.status_code == 200
    assert "gpt-4o" in public_response.json()
    assert reload_body["models_count"] == len(litellm.model_cost)


def test_reload_model_cost_map_fetch_failure_502_keeps_map(
    client, auth_as, monkeypatch, mock_prisma
):
    """Fetch failure returns 502 with the reason; the pod's map and DB flag are untouched.

    Regression: the endpoint used to report success after silently swapping in
    the stale packaged backup.
    """
    from litellm.litellm_core_utils.get_model_cost_map import (
        ModelCostMapReloadUnavailable,
    )
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    sentinel_map = {"existing-model": {"input_cost": 0.01}}
    monkeypatch.setattr("litellm.model_cost", sentinel_map, raising=False)
    monkeypatch.setattr(
        "litellm.litellm_core_utils.get_model_cost_map.refetch_model_cost_map",
        AsyncMock(
            return_value=ModelCostMapReloadUnavailable(
                reason="HTTP 429 from upstream (after 3 attempts)"
            )
        ),
    )

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/model_cost_map")
    assert response.status_code == 502
    detail = response.json().get("detail", "")
    assert "HTTP 429 from upstream" in detail
    assert "Current pricing data was kept" in detail
    import litellm as litellm_module

    assert litellm_module.model_cost is sentinel_map
    assert table.upsert.await_count == 0


def test_reload_model_cost_map_not_admin_forbidden(client, auth_as):
    """Non-admin caller gets 403 with a role-specific detail."""
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.post("/reload/model_cost_map")
    assert response.status_code == 403
    assert "Admin role required" in response.json().get("detail", "")


def test_reload_model_cost_map_no_db_500(client, auth_as, monkeypatch):
    """Admin path but prisma_client is None — handler raises 500."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", None)
    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/model_cost_map")
    assert response.status_code == 500
    assert "Database connection not available" in response.json().get("detail", "")


def test_reload_model_cost_map_db_write_timeout_names_the_error_and_the_pricing_this_worker_serves(
    client, auth_as, monkeypatch, mock_prisma
):
    import httpx

    import litellm
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    table.upsert = AsyncMock(side_effect=httpx.ReadTimeout(""))
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    monkeypatch.setattr("litellm.add_known_models", lambda model_cost_map=None: None)
    monkeypatch.setattr("litellm.model_cost", {}, raising=False)
    revision_before: Final = getattr(ps.proxy_config, "model_cost_map_applied_revision", None)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/model_cost_map")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Could not confirm that the model cost map reload was saved to the database (ReadTimeout). "
        "The proxy worker that handled this request now serves the new pricing data. Other workers and pods "
        "switch to it only if the database write still completes, otherwise they keep their current pricing "
        "data until the next successful reload."
    )
    assert "gpt-4o" in litellm.model_cost
    assert getattr(ps.proxy_config, "model_cost_map_applied_revision", None) == revision_before


@pytest.mark.parametrize(
    ("error", "reason"),
    [(RuntimeError(), "RuntimeError"), (RuntimeError("engine restarting"), "RuntimeError: engine restarting")],
)
def test_reload_model_cost_map_unexpected_error_names_its_class(
    client, auth_as, monkeypatch, mock_prisma, error, reason
):
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)
    monkeypatch.setattr(
        "litellm.litellm_core_utils.get_model_cost_map.refetch_model_cost_map",
        AsyncMock(side_effect=error),
    )

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/reload/model_cost_map")

    assert response.status_code == 500
    assert response.json()["detail"] == f"Failed to reload model cost map: {reason}"


# ---------------------------------------------------------------------------
# POST /schedule/model_cost_map_reload
# ---------------------------------------------------------------------------


def test_schedule_model_cost_map_reload_happy(
    client, auth_as, monkeypatch, mock_prisma
):
    """Admin schedules a reload — handler upserts config and echoes interval."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    async def _fake_invalidate(name):
        return None

    monkeypatch.setattr(ps, "invalidate_config_param", _fake_invalidate)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/schedule/model_cost_map_reload?hours=6")
    assert response.status_code == 200
    body = normalize(response.json(), volatile=_VOLATILE)
    assert body == {
        "message": "Model cost map reload scheduled for every 6 hours",
        "status": "success",
        "interval_hours": 6,
        "timestamp": "<VOLATILE>",
    }
    assert table.upsert.await_count == 1
    upsert_data = table.upsert.await_args.kwargs["data"]
    assert set(upsert_data["update"]) == {"param_value"}
    assert set(upsert_data["create"]) == {"param_name", "param_value"}


@pytest.mark.parametrize(
    "query, message, stored",
    [
        ("minutes=15", "every 15 minutes", {"interval_hours": 1, "interval_minutes": 15}),
        ("minutes=90", "every 90 minutes", {"interval_hours": 2, "interval_minutes": 90}),
        ("hours=1", "every 1 hours", {"interval_hours": 1}),
        (
            "minutes=1439999999999",
            "every 1439999999999 minutes",
            {"interval_hours": 24000000000, "interval_minutes": 1439999999999},
        ),
        ("hours=23999999999", "every 23999999999 hours", {"interval_hours": 23999999999}),
    ],
)
def test_schedule_model_cost_map_reload_stores_minutes_or_hours(
    client, auth_as, monkeypatch, mock_prisma, query, message, stored
):
    """minutes are stored beside the whole hours a pod from before minutes existed reloads by; hours store and
    answer what they did before minutes existed. The answer echoes what was stored."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post(f"/schedule/model_cost_map_reload?{query}")
    assert response.status_code == 200, response.text
    assert normalize(response.json(), volatile=_VOLATILE) == {
        "message": f"Model cost map reload scheduled for {message}",
        "status": "success",
        **stored,
        "timestamp": "<VOLATILE>",
    }
    upsert_data = table.upsert.await_args.kwargs["data"]
    assert json.loads(upsert_data["update"]["param_value"]) == stored
    assert json.loads(upsert_data["create"]["param_value"]) == stored


@pytest.mark.parametrize(
    "query, detail",
    [
        ("minutes=0", "Minutes must be greater than 0"),
        ("minutes=1440000000000", "Minutes must be at most 1439999999999"),
        ("hours=24000000000", "Hours must be at most 23999999999"),
        ("hours=1&minutes=15", "Give exactly one of hours and minutes"),
        ("", "Give exactly one of hours and minutes"),
    ],
)
def test_schedule_model_cost_map_reload_refuses_a_bad_interval(
    client, auth_as, monkeypatch, mock_prisma, query, detail
):
    """Exactly one of hours and minutes, above 0 and no longer than the longest ``timedelta`` a pod polls with; a
    refused interval writes nothing."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post(f"/schedule/model_cost_map_reload?{query}")
    assert response.status_code == 400, response.text
    assert detail in response.json().get("detail", "")
    assert table.upsert.await_count == 0


def test_schedule_model_cost_map_reload_invalid_hours(
    client, auth_as, monkeypatch, mock_prisma
):
    """hours <= 0 is rejected with 400."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/schedule/model_cost_map_reload?hours=0")
    assert response.status_code == 400
    assert "Hours must be greater than 0" in response.json().get("detail", "")


def test_schedule_model_cost_map_reload_not_admin_forbidden(client, auth_as):
    """Non-admin caller blocked with 403."""
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.post("/schedule/model_cost_map_reload?hours=6")
    assert response.status_code == 403
    assert "Admin role required" in response.json().get("detail", "")


def test_schedule_model_cost_map_reload_no_db_500(client, auth_as, monkeypatch):
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", None)
    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/schedule/model_cost_map_reload?hours=6")

    assert response.status_code == 500
    assert response.json()["detail"] == "Database connection not available"


def test_schedule_model_cost_map_reload_db_timeout_names_the_error(client, auth_as, monkeypatch, mock_prisma):
    import httpx

    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    table.upsert = AsyncMock(side_effect=httpx.ReadTimeout(""))
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/schedule/model_cost_map_reload?hours=6")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Could not confirm that the model cost map reload schedule was saved (ReadTimeout). The change may still "
        "apply if the database write completes, and trying again is safe."
    )


# ---------------------------------------------------------------------------
# DELETE /schedule/model_cost_map_reload
# ---------------------------------------------------------------------------


def test_cancel_model_cost_map_reload_happy(client, auth_as, monkeypatch, mock_prisma):
    """Admin cancellation clears the interval and returns success body. The row itself stays:
    it also holds the reload revision, and a counter restarted by a delete reissues a number
    pods already applied, silently skipping their next manual reload."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.delete("/schedule/model_cost_map_reload")
    assert response.status_code == 200
    body = normalize(response.json(), volatile=_VOLATILE)
    assert body == {
        "message": "Model cost map reload schedule cancelled",
        "status": "success",
        "timestamp": "<VOLATILE>",
    }
    assert json.loads(table.update_many.await_args.kwargs["data"]["param_value"]) == {"interval_hours": None}
    assert table.delete.await_count == 0


def test_cancel_model_cost_map_reload_not_admin_forbidden(client, auth_as):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.delete("/schedule/model_cost_map_reload")
    assert response.status_code == 403
    assert "Admin role required" in response.json().get("detail", "")


def test_cancel_model_cost_map_reload_no_db_500(client, auth_as, monkeypatch):
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", None)
    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.delete("/schedule/model_cost_map_reload")
    assert response.status_code == 500
    assert response.json()["detail"] == "Database connection not available"


def test_cancel_model_cost_map_reload_db_timeout_names_the_error(client, auth_as, monkeypatch, mock_prisma):
    import httpx

    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    table.update_many = AsyncMock(side_effect=httpx.ReadTimeout(""))
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.delete("/schedule/model_cost_map_reload")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Could not confirm that the model cost map reload schedule was cancelled (ReadTimeout). The change may still "
        "apply if the database write completes, and trying again is safe."
    )


_COST_MAP_WRITES: Final = (
    ("post", "/reload/model_cost_map", "upsert"),
    ("post", "/schedule/model_cost_map_reload?hours=6", "upsert"),
    ("delete", "/schedule/model_cost_map_reload", "update_many"),
)


def _fail_cost_map_write(monkeypatch, mock_prisma, table_method: str, error: Exception) -> None:
    from litellm.proxy import proxy_server as ps

    table = _attach_litellm_config(mock_prisma)
    setattr(table, table_method, AsyncMock(side_effect=error))
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    monkeypatch.setattr("litellm.add_known_models", lambda model_cost_map=None: None)
    monkeypatch.setattr("litellm.model_cost", {}, raising=False)


@pytest.mark.parametrize(
    ("write", "log_prefix"),
    zip(
        _COST_MAP_WRITES,
        (
            "Failed to reload model cost map: ",
            "Failed to schedule model cost map reload: ",
            "Failed to cancel model cost map reload: ",
        ),
    ),
)
def test_model_cost_map_db_write_failure_logs_keep_their_failed_to_prefix(
    client, auth_as, monkeypatch, mock_prisma, caplog, write, log_prefix
):
    import logging

    import httpx

    from litellm._logging import verbose_proxy_logger
    from litellm.proxy._types import LitellmUserRoles

    method, path, table_method = write
    _fail_cost_map_write(monkeypatch, mock_prisma, table_method, httpx.ReadTimeout(""))
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)

    with auth_as(LitellmUserRoles.PROXY_ADMIN), caplog.at_level(logging.ERROR, logger=verbose_proxy_logger.name):
        response = getattr(client, method)(path)

    assert log_prefix + response.json()["detail"] in [record.getMessage() for record in caplog.records]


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
@pytest.mark.parametrize(
    ("write", "detail"),
    zip(
        _COST_MAP_WRITES,
        (
            "The model cost map reload was not saved to the database ({reason}). The proxy worker that handled "
            "this request now serves the new pricing data, and other workers and pods keep their current pricing data "
            "until a reload is saved. Trying again is safe.",
            "The model cost map reload schedule was not saved ({reason}). Nothing changed, and trying again is safe.",
            "The model cost map reload schedule was not cancelled ({reason}). Nothing changed, and trying again is "
            "safe.",
        ),
    ),
)
def test_model_cost_map_write_that_never_applied_says_it_was_not_saved(
    client, auth_as, monkeypatch, mock_prisma, error, reason, write, detail
):
    from litellm.proxy._types import LitellmUserRoles

    method, path, table_method = write
    _fail_cost_map_write(monkeypatch, mock_prisma, table_method, error)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = getattr(client, method)(path)

    assert response.status_code == 500
    assert response.json()["detail"] == detail.format(reason=reason)


@pytest.mark.parametrize(("method", "path", "table_method"), (*_COST_MAP_WRITES, ("get", "/schedule/model_cost_map_reload/status", "find_unique")))
def test_model_cost_map_routes_answer_503_when_the_database_client_is_disconnected(
    client, auth_as, monkeypatch, mock_prisma, method, path, table_method
):
    import prisma

    from litellm.proxy._types import LitellmUserRoles

    _fail_cost_map_write(monkeypatch, mock_prisma, table_method, prisma.errors.ClientNotConnectedError())

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = getattr(client, method)(path)

    assert response.status_code == 503
    assert "ClientNotConnectedError" in response.json()["detail"]


# ---------------------------------------------------------------------------
# GET /schedule/model_cost_map_reload/status
# ---------------------------------------------------------------------------


def test_get_model_cost_map_reload_status_no_db_not_scheduled(
    client, auth_as, monkeypatch
):
    """No prisma client → returns the not-scheduled shape (all-null) plus the cost map provenance."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", None)
    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/model_cost_map_reload/status")
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "scheduled": False,
        "interval_hours": None,
        "interval_minutes": None,
        "last_run": None,
        "next_run": None,
        **get_model_cost_map_provenance(),
    }


def test_get_model_cost_map_reload_status_scheduled(
    client, auth_as, monkeypatch, mock_prisma
):
    """A valid config row → scheduled=True and the interval is echoed."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    config_row = MagicMock()
    config_row.param_value = {"interval_hours": 12}
    config_row.reload_revision = 0
    config_row.last_run_at = None
    table.find_unique = AsyncMock(return_value=config_row)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/model_cost_map_reload/status")
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "scheduled": True,
        "interval_hours": 12,
        "interval_minutes": None,
        "last_run": None,
        "next_run": None,
        **get_model_cost_map_provenance(),
    }


def test_get_model_cost_map_reload_status_reports_persisted_last_run(
    client, auth_as, monkeypatch, mock_prisma
):
    """last_run/next_run come from the DB row, so status survives pod restarts."""
    from datetime import datetime, timezone

    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    config_row = MagicMock()
    config_row.param_value = {"interval_hours": 6}
    config_row.reload_revision = 0
    config_row.last_run_at = datetime(2024, 1, 1, 6, 0, 0, tzinfo=timezone.utc)
    table.find_unique = AsyncMock(return_value=config_row)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/model_cost_map_reload/status")
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "scheduled": True,
        "interval_hours": 6,
        "interval_minutes": None,
        "last_run": "2024-01-01T06:00:00+00:00",
        "next_run": "2024-01-01T12:00:00+00:00",
        **get_model_cost_map_provenance(),
    }


def test_get_model_cost_map_reload_status_reports_an_interval_in_minutes(
    client, auth_as, monkeypatch, mock_prisma
):
    """A schedule set in minutes reports its minutes, the whole hours stored beside them, and a next run that
    many minutes after the last."""
    from datetime import datetime, timezone

    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)
    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        assert client.post("/schedule/model_cost_map_reload?minutes=15").status_code == 200
    config_row = MagicMock()
    config_row.param_value = table.upsert.await_args.kwargs["data"]["create"]["param_value"]
    config_row.reload_revision = 0
    config_row.last_run_at = datetime(2024, 1, 1, 6, 0, 0, tzinfo=timezone.utc)
    table.find_unique = AsyncMock(return_value=config_row)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/model_cost_map_reload/status")
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "scheduled": True,
        "interval_hours": 1,
        "interval_minutes": 15,
        "last_run": "2024-01-01T06:00:00+00:00",
        "next_run": "2024-01-01T06:15:00+00:00",
        **get_model_cost_map_provenance(),
    }


def test_get_model_cost_map_reload_status_no_config_not_scheduled(
    client, auth_as, monkeypatch, mock_prisma
):
    """A row left behind by a manual reload (interval_hours=None) → not scheduled."""
    from datetime import datetime, timezone

    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    config_row = MagicMock()
    config_row.param_value = {"interval_hours": None}
    config_row.reload_revision = 3
    config_row.last_run_at = None
    table.find_unique = AsyncMock(return_value=config_row)
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/model_cost_map_reload/status")
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "scheduled": False,
        "interval_hours": None,
        "interval_minutes": None,
        "last_run": None,
        "next_run": None,
        **get_model_cost_map_provenance(),
    }


def test_get_model_cost_map_reload_status_db_timeout_names_the_error(client, auth_as, monkeypatch, mock_prisma):
    import httpx

    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    table = _attach_litellm_config(mock_prisma)
    table.find_unique = AsyncMock(side_effect=httpx.ReadTimeout(""))
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/schedule/model_cost_map_reload/status")

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to get model cost map reload status: ReadTimeout"


def test_get_model_cost_map_reload_status_not_admin_forbidden(client, auth_as):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.get("/schedule/model_cost_map_reload/status")
    assert response.status_code == 403
    assert "Admin role required" in response.json().get("detail", "")


# ---------------------------------------------------------------------------
# GET /model/cost_map/source
# ---------------------------------------------------------------------------


def test_get_model_cost_map_source_happy(client, auth_as, monkeypatch):
    """Admin gets the source-info dict, augmented with the current model_count."""
    from litellm.proxy._types import LitellmUserRoles

    fake_info = {
        "source": "remote",
        "url": "https://example.invalid/cost_map.json",
        "is_env_forced": False,
        "fallback_reason": None,
        "loaded_at": "2026-09-07T01:02:03+00:00",
        **get_model_cost_map_provenance(),
    }
    monkeypatch.setattr(
        "litellm.litellm_core_utils.get_model_cost_map.get_model_cost_map_source_info",
        lambda: fake_info,
    )
    monkeypatch.setattr("litellm.model_cost", {"a": 1, "b": 2, "c": 3}, raising=False)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/model/cost_map/source")
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "source": "remote",
        "url": "https://example.invalid/cost_map.json",
        "is_env_forced": False,
        "fallback_reason": None,
        "loaded_at": "2026-09-07T01:02:03+00:00",
        **get_model_cost_map_provenance(),
        "model_count": 3,
    }


def test_get_model_cost_map_source_admin_view_only_allowed(
    client, auth_as, monkeypatch
):
    """PROXY_ADMIN_VIEW_ONLY can read source info — pins the read-only ACL."""
    from litellm.proxy._types import LitellmUserRoles

    fake_info = {
        "source": "local",
        "url": None,
        "is_env_forced": True,
        "fallback_reason": None,
    }
    monkeypatch.setattr(
        "litellm.litellm_core_utils.get_model_cost_map.get_model_cost_map_source_info",
        lambda: fake_info,
    )
    monkeypatch.setattr("litellm.model_cost", {"a": 1}, raising=False)

    with auth_as(LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        response = client.get("/model/cost_map/source")
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "source": "local",
        "url": None,
        "is_env_forced": True,
        "fallback_reason": None,
        "model_count": 1,
    }


def test_get_model_cost_map_source_not_admin_forbidden(client, auth_as):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.get("/model/cost_map/source")
    assert response.status_code == 403
    assert "Admin role required" in response.json().get("detail", "")
