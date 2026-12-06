import json
from pathlib import Path
from typing import Final

import pytest

from tests.integration._support.actors import (
    Actor,
    ActorSet,
    GatewayClient,
    ManagementDatabase,
    ScratchResources,
    create_scratch_team,
    owned_settings_client,
)
from tests.integration._support.database import write_rows

pytestmark = pytest.mark.asyncio(loop_scope="session")


# GET /team/available lists teams from
# litellm.default_internal_user_params["available_teams"]. The behavior actors
# configures no available_teams, so the handler returns [] for every actor
# before it even reads the caller — this is the route-coverage + default-path
# pin. /team/available is an info route, so every authenticated actor reaches
# the handler.
@pytest.mark.parametrize("actor", list(Actor), ids=[a.value for a in Actor])
async def test_team_available_default_is_empty(actor: Actor, gateway_client, actors):
    resp = await gateway_client.get(
        "/team/available",
        headers={"Authorization": f"Bearer {actors.keys[actor].cleartext}"},
    )
    assert resp.status_code == 200, f"{actor.value}: {resp.status_code} {resp.text}"
    assert resp.json() == []


async def test_team_available_returns_panel_fields_for_a_configured_team(
    gateway_client: GatewayClient,
    db: ManagementDatabase,
    resources: ScratchResources,
    actors: ActorSet,
    tmp_path: Path,
) -> None:
    await create_scratch_team(
        db,
        resources.prefix,
        models=["all-proxy-models"],
        max_budget=50.0,
        tpm_limit=1000,
        metadata={"note": "CHECKED_VALUE"},
    )
    write_rows(
        'UPDATE "LiteLLM_TeamTable" SET members_with_roles = %s::jsonb WHERE team_id = %s',
        (
            json.dumps(
                [
                    {"user_id": f"{resources.prefix}-admin", "user_email": "admin@example.com", "role": "admin"},
                    {"user_id": f"{resources.prefix}-member", "role": "user"},
                ]
            ),
            resources.prefix,
        ),
    )
    caller: Final = actors.keys[Actor.INTERNAL_USER]

    with owned_settings_client(
        gateway_client, tmp_path, {"default_internal_user_params": {"available_teams": [resources.prefix]}}
    ) as client:
        resp: Final = await client.get("/team/available", headers={"Authorization": f"Bearer {caller.cleartext}"})

    assert resp.status_code == 200, resp.text
    assert resp.json() == [
        {
            "team_id": resources.prefix,
            "team_alias": resources.prefix,
            "models": ["all-proxy-models"],
            "max_budget": 50.0,
            "members_with_roles": [{"role": "admin"}, {"role": "user"}],
        }
    ]
