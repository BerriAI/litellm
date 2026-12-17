"""
Every /scim/v2 response carries exactly one Content-Type header: application/scim+json.

A header set through a dependency's injected Response is appended to the response's own
headers instead of replacing them, which used to send `application/json` and
`application/scim+json` together. Strict HTTP intermediaries reject such a response.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints.scim.scim_errors import ScimError, scim_error_response
from litellm.proxy.management_endpoints.scim.scim_v2 import (
    premium_user_check,
    scim_router,
    user_api_key_auth,
)

SCIM_CONTENT_TYPE = "application/scim+json"


@pytest.fixture
def scim_client(mocker):
    """An in-process SCIM application with authorization bypassed and an empty database."""
    table = MagicMock()
    table.find_many = AsyncMock(return_value=[])
    table.count = AsyncMock(return_value=0)
    prisma_client = MagicMock()
    prisma_client.db.litellm_usertable = table
    prisma_client.db.litellm_teamtable = table
    mocker.patch(  # test-quality-ok: HTTP validation requires an in-memory database boundary.
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=prisma_client),
    )

    app = FastAPI()
    app.dependency_overrides[premium_user_check] = lambda: None
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    app.add_exception_handler(ScimError, lambda _request, exc: scim_error_response(exc))
    app.include_router(scim_router)
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "status_code"),
    [
        ("/scim/v2/ServiceProviderConfig", 200),
        ("/scim/v2/ResourceTypes", 200),
        ("/scim/v2/Schemas", 200),
        ("/scim/v2/Users", 200),
        ("/scim/v2/Groups", 200),
        ("/scim/v2/Schemas/urn:unknown:schema", 404),
    ],
)
async def test_scim_responses_have_a_single_scim_content_type(scim_client, path, status_code):
    async with scim_client as client:
        response = await client.get(path)

    assert response.status_code == status_code
    assert response.headers.get_list("content-type") == [SCIM_CONTENT_TYPE]
