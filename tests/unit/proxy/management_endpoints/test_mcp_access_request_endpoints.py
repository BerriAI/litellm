from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.management_endpoints import mcp_access_request_endpoints as endpoints
from litellm.proxy.mcp_server.access_request_models import (
    CreateMCPAccessRequestBody,
    MCPAccessRequestListResponse,
    MCPAccessRequestRecord,
    MCPCatalogResponse,
    ReviewMCPAccessRequestBody,
)


@pytest.fixture
def api():
    app = FastAPI()
    app.include_router(endpoints.router)
    caller = UserAPIKeyAuth(user_id="member", team_id="team")
    db = object()
    service = SimpleNamespace(
        list_catalog=AsyncMock(return_value=MCPCatalogResponse(servers=(), team_id="team", total=0)),
        create_request=AsyncMock(),
        list_requests=AsyncMock(
            return_value=MCPAccessRequestListResponse(
                requests=(),
                total=0,
                pending_count=0,
                approved_count=0,
                denied_count=0,
            )
        ),
        approve_request=AsyncMock(),
        deny_request=AsyncMock(),
    )
    app.dependency_overrides = {
        endpoints.user_api_key_auth: lambda: caller,
        endpoints._get_service: lambda: service,
        endpoints._get_database: lambda: db,
    }
    return TestClient(app), service, caller, db


def test_catalog_query_parameters_and_response(api):
    client, service, caller, db = api
    response = client.get("/v1/mcp/catalog?team_id=team&search=lookup&only_ungranted=true")
    assert response.status_code == 200
    assert response.json() == {"servers": [], "team_id": "team", "total": 0}
    service.list_catalog.assert_awaited_once_with(caller, db, "team", "lookup", True)


def test_list_query_parameters_and_response(api):
    client, service, caller, db = api
    response = client.get("/v1/mcp/access_requests?status=pending&team_id=team&server_id=search")
    assert response.status_code == 200
    assert response.json() == {"requests": [], "total": 0, "pending_count": 0, "approved_count": 0, "denied_count": 0}
    service.list_requests.assert_awaited_once_with(caller, db, "pending", "team", "search")


def _request_record():
    when = datetime(2026, 1, 1, tzinfo=UTC)
    return MCPAccessRequestRecord(
        request_id="request",
        server_id="search",
        server_name="Search",
        team_id=None,
        team_alias=None,
        target_type="user",
        target_user_id="member",
        requested_by="member",
        requested_by_email=None,
        reason=None,
        status="pending",
        reviewed_by=None,
        reviewed_at=None,
        review_notes=None,
        created_at=when,
        updated_at=when,
        can_review=False,
    )


def test_creation_accepts_omitted_team_and_returns_created_record(api):
    client, service, caller, db = api
    record = _request_record()
    service.create_request.return_value = record
    response = client.post("/v1/mcp/access_requests", json={"server_id": "search"})
    assert response.status_code == 201
    assert response.json() == record.model_dump(mode="json")
    service.create_request.assert_awaited_once_with(caller, db, CreateMCPAccessRequestBody(server_id="search"))


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_review_routes_forward_notes_and_propagate_conflicts(api, decision):
    from litellm.proxy import proxy_server

    client, service, caller, db = api
    review = getattr(service, f"{decision}_request")
    review.side_effect = HTTPException(status_code=409, detail="Already decided")
    response = client.post(f"/v1/mcp/access_requests/request/{decision}", json={"review_notes": "Duplicate"})
    assert response.status_code == 409
    assert response.json() == {"detail": "Already decided"}
    dependencies = (proxy_server.user_api_key_cache, proxy_server.proxy_logging_obj) if decision == "approve" else ()
    review.assert_awaited_once_with(
        caller, db, "request", ReviewMCPAccessRequestBody(review_notes="Duplicate"), *dependencies
    )
