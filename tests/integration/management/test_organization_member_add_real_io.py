import asyncio
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import psycopg
import pytest
from fastapi import Request
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, OrganizationMemberAddRequest, UserAPIKeyAuth
from litellm.proxy.management_endpoints.organization_endpoints import organization_member_add
from tests.integration._support.database import scratch_database
from tests.integration._support.prisma_clients import connected_proxy_prisma

_ADMIN: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
_REQUEST: Final = Request({"type": "http", "method": "POST", "path": "/organization/member_add", "headers": []})
_ADDS: Final = 30


@pytest.fixture(scope="module")
def organization_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url) as db:
            db.execute("""INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES ('o', 'a', 'a')""")
            db.execute(
                """INSERT INTO "LiteLLM_OrganizationTable"
                   (organization_id, organization_alias, budget_id, created_by, updated_by) VALUES ('o', 'o', 'o', 'a', 'a')"""
            )
        yield url


@pytest.mark.asyncio
async def test_new_members_with_a_budget_are_all_added_over_one_database_connection(
    organization_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection: Final = (
        f"{organization_database}{'&' if '?' in organization_database else '?'}connection_limit=1&pool_timeout=60"
    )
    monkeypatch.setenv("DATABASE_URL", connection)
    async with connected_proxy_prisma(connection) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        await asyncio.gather(
            *(
                organization_member_add(
                    data=OrganizationMemberAddRequest.model_validate(
                        {
                            "organization_id": "o",
                            "member": {"user_id": f"new-{number}", "role": "internal_user"},
                            "max_budget_in_organization": number + 1,
                        }
                    ),
                    http_request=_REQUEST,
                    user_api_key_dict=_ADMIN,
                )
                for number in range(_ADDS)
            )
        )

    with psycopg.connect(organization_database) as db:
        saved: Final = db.execute(
            """SELECT u.user_id, b.max_budget FROM "LiteLLM_OrganizationMembership" m
               JOIN "LiteLLM_UserTable" u USING (user_id) JOIN "LiteLLM_BudgetTable" b ON b.budget_id = m.budget_id"""
        ).fetchall()
    assert dict(saved) == {f"new-{number}": number + 1 for number in range(_ADDS)}
