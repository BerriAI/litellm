from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, Literal, NamedTuple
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


@dataclass(frozen=True)
class Service:
    list_catalog: AsyncMock
    create_request: AsyncMock
    list_requests: AsyncMock
    approve_request: AsyncMock
    deny_request: AsyncMock


class API(NamedTuple):
    client: TestClient
    service: Service
    caller: UserAPIKeyAuth
    db: object


@pytest.fixture
def api() -> API:
    app: Final = FastAPI()
    app.include_router(endpoints.router)
    caller: Final = UserAPIKeyAuth(user_id="member", team_id="team")
    db: Final = object()
    service: Final = Service(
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
    return API(TestClient(app), service, caller, db)


def test_catalog_query_parameters_and_response(api: API) -> None:
    response: Final = api.client.get("/v1/mcp/catalog?team_id=team&search=lookup&only_ungranted=true")
    assert response.status_code == 200
    assert response.json() == {"servers": [], "team_id": "team", "total": 0}
    api.service.list_catalog.assert_awaited_once_with(api.caller, api.db, "team", "lookup", True)


def test_list_query_parameters_and_response(api: API) -> None:
    response: Final = api.client.get("/v1/mcp/access_requests?status=pending&team_id=team&server_id=search")
    assert response.status_code == 200
    assert response.json() == {"requests": [], "total": 0, "pending_count": 0, "approved_count": 0, "denied_count": 0}
    api.service.list_requests.assert_awaited_once_with(api.caller, api.db, "pending", "team", "search")


def _request_record() -> MCPAccessRequestRecord:
    when: Final = datetime(2026, 1, 1, tzinfo=UTC)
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


def test_creation_accepts_omitted_team_and_returns_created_record(api: API) -> None:
    record: Final = _request_record()
    api.service.create_request.return_value = record
    response: Final = api.client.post("/v1/mcp/access_requests", json={"server_id": "search"})
    assert response.status_code == 201
    assert response.json() == record.model_dump(mode="json")
    api.service.create_request.assert_awaited_once_with(
        api.caller, api.db, CreateMCPAccessRequestBody(server_id="search")
    )


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_review_routes_forward_notes_and_propagate_conflicts(api: API, decision: Literal["approve", "deny"]) -> None:
    from litellm.proxy import proxy_server

    review: Final = api.service.approve_request if decision == "approve" else api.service.deny_request
    review.side_effect = HTTPException(status_code=409, detail="Already decided")
    response: Final = api.client.post(f"/v1/mcp/access_requests/request/{decision}", json={"review_notes": "Duplicate"})
    assert response.status_code == 409
    assert response.json() == {"detail": "Already decided"}
    dependencies: Final = (
        (proxy_server.user_api_key_cache, proxy_server.proxy_logging_obj) if decision == "approve" else ()
    )
    review.assert_awaited_once_with(
        api.caller, api.db, "request", ReviewMCPAccessRequestBody(review_notes="Duplicate"), *dependencies
    )
