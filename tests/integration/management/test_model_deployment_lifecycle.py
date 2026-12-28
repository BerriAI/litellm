import json
import uuid
from typing import Final

import httpx
import pytest

from litellm.constants import FLEET_MODEL_OWNERSHIP_FIELD
from litellm.proxy.control_plane.common.fanout import Failure
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient
from litellm.proxy.control_plane.dataplanes.credentials import ServiceTokenImpersonation
from litellm.proxy.control_plane.dataplanes.registry import Dataplane
from litellm.proxy.control_plane.fleet.model_dataplanes import apply_model, compare, delete_model, lookup_model
from litellm.proxy.control_plane.store.fleet_models import ModelTarget
from litellm.types.proxy.control_plane.fleet_models import FleetModelConfig, ModelComparison
from tests.integration._support.client import Gateway, object_value, string_value
from tests.integration._support.database import write_rows
from tests.integration._support.wire import Reply, Request, wire_server


def _delete_model_if_present(gateway: Gateway, identity: str) -> None:
    stored: Final = 'SELECT model_id FROM "LiteLLM_ProxyModelTable" WHERE model_id = %s'
    if gateway.rows(stored, (identity,)):
        gateway.post("/model/delete", {"id": identity})
    assert gateway.rows(stored, (identity,)) == []


def test_duplicate_deployment_id_preserves_the_first_model(gateway: Gateway) -> None:
    identity: Final = str(uuid.uuid4())
    with gateway.scenario() as scenario:
        original: Final = scenario.model(model_info={"id": identity})
        duplicate: Final = gateway.request(
            "POST",
            "/model/new",
            {
                "model_name": f"duplicate-{identity}",
                "litellm_params": {"model": f"openai/{original}", "api_base": f"{gateway.upstream_url}/v1"},
                "model_info": {"id": identity},
            },
        )
        assert gateway.rows('SELECT model_name FROM "LiteLLM_ProxyModelTable" WHERE model_id = %s', (identity,)) == [
            {"model_name": original}
        ]
        assert duplicate.status_code == 500, duplicate.status_code
        assert "Failed to add model to db" in duplicate.text


def test_fleet_compare_matches_a_cleared_model_parameter(gateway: Gateway) -> None:
    model: Final = f"fleet-compare-{uuid.uuid4().hex}"
    provider_model: Final = "openai/gpt-4o-mini"
    with gateway.scenario() as scenario:
        created: Final = gateway.post(
            "/model/new",
            {"model_name": model, "litellm_params": {"model": provider_model, "use_in_pass_through": False}},
        )
        identity: Final = string_value(object_value(created["model_info"])["id"])
        scenario.cleanups.callback(_delete_model_if_present, gateway, identity)
        path: Final = f"/model/{identity}"
        desired: Final = {
            "desired": {
                "model_name": model,
                "litellm_params": {"model": provider_model, "use_in_pass_through": None},
            }
        }
        assert gateway.post(f"{path}/fleet/compare", desired)["differing_params"] == ["use_in_pass_through"]
        cleared: Final = gateway.request(
            "PATCH", f"{path}/update", {"litellm_params_to_remove": ["use_in_pass_through"]}
        )
        assert cleared.status_code == 200, cleared.text
        assert gateway.post(f"{path}/fleet/compare", desired) == {
            "exists": True,
            "name_differs": False,
            "team_id": None,
            "differing_params": [],
            "ownership_matches": False,
        }


@pytest.mark.asyncio
async def test_fleet_team_model_rename_preserves_stored_identity_and_flags(gateway: Gateway) -> None:
    model: Final = f"team-chat-{uuid.uuid4().hex}"
    provider_model: Final = "openai/gpt-4o-mini"
    with gateway.scenario() as scenario:
        team_id: Final = scenario.team()
        created: Final = gateway.post(
            "/model/new",
            {"model_name": model, "litellm_params": {"model": provider_model}, "model_info": {"team_id": team_id}},
        )
        identity: Final = string_value(object_value(created["model_info"])["id"])
        scenario.cleanups.callback(_delete_model_if_present, gateway, identity)
        write_rows(
            'UPDATE "LiteLLM_ProxyModelTable" SET model_info = model_info::jsonb || %s::jsonb WHERE model_id = %s',
            (json.dumps({"db_model": True, "member_auto_router": True}), identity),
            database_url=gateway.database_url,
        )
        query: Final = 'SELECT model_name, model_info FROM "LiteLLM_ProxyModelTable" WHERE model_id = %s'
        before: Final = gateway.rows(query, (identity,))[0]
        dataplane: Final = Dataplane(
            id="local",
            name="Local",
            url=str(gateway.client.base_url).rstrip("/"),
            credential=ServiceTokenImpersonation(gateway.key),
            credential_kinds=("service_token",),
        )
        async with httpx.AsyncClient() as transport:
            client: Final = DataplaneClient(transport=transport, timeout_seconds=10)
            target: Final = await lookup_model(client, dataplane, model)
            assert isinstance(target, ModelTarget), target
            assert target.model_id == identity
            desired: Final = FleetModelConfig(model_name=model, litellm_params={"model": provider_model})
            assert await compare(client, dataplane, identity, desired) == ModelComparison(exists=True, team_id=team_id)
            renamed: Final = desired.model_copy(update={"model_name": f"{model}-renamed"})
            drift: Final = await compare(client, dataplane, identity, renamed)
            assert isinstance(drift, ModelComparison) and drift.name_differs, drift
            assert await apply_model(client, dataplane, target, renamed, drift) is None
        after: Final = gateway.rows(query, (identity,))[0]
        assert after["model_name"] == before["model_name"]
        info: Final = object_value(after["model_info"])
        previous: Final = object_value(before["model_info"])
        assert {field: info[field] for field in ("id", "db_model", "member_auto_router")} == {
            field: previous[field] for field in ("id", "db_model", "member_auto_router")
        }
        assert info["team_public_model_name"] == renamed.model_name


@pytest.mark.asyncio
async def test_fleet_delete_removes_only_the_model_its_marker_owns(gateway: Gateway) -> None:
    identity: Final = f"fleet-owned-{uuid.uuid4().hex}"
    marker: Final = f"marker-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario:
        gateway.post(
            "/model/new",
            {
                "model_name": identity,
                "litellm_params": {"model": "openai/gpt-4o-mini"},
                "model_info": {"id": identity, FLEET_MODEL_OWNERSHIP_FIELD: marker},
            },
        )
        scenario.cleanups.callback(_delete_model_if_present, gateway, identity)
        dataplane: Final = Dataplane(
            id="local",
            name="Local",
            url=str(gateway.client.base_url).rstrip("/"),
            credential=ServiceTokenImpersonation(gateway.key),
            credential_kinds=("service_token",),
        )
        stored: Final = 'SELECT model_id FROM "LiteLLM_ProxyModelTable" WHERE model_id = %s'
        async with httpx.AsyncClient() as transport:
            client: Final = DataplaneClient(transport=transport, timeout_seconds=10)
            refused: Final = await delete_model(client, dataplane, identity, f"other-{marker}")
            assert isinstance(refused, Failure), refused
            assert len(gateway.rows(stored, (identity,))) == 1
            assert await delete_model(client, dataplane, identity, marker) is None
        assert gateway.rows(stored, (identity,)) == []


def test_model_deployment_can_be_used_and_deleted(gateway: Gateway) -> None:
    model: Final = f"lifecycle-model-{uuid.uuid4().hex}"
    identity: Final = f"lifecycle-model-id-{uuid.uuid4().hex}"

    def upstream(request: Request) -> Reply:
        body: Final = json.loads(request.body)
        assert body["messages"] == [{"role": "user", "content": "model lifecycle"}]
        return Reply(
            body=json.dumps(
                {
                    "id": "model-lifecycle-response",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "available"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                }
            ).encode(),
        )

    with gateway.scenario() as scenario:
        with wire_server(upstream) as provider:
            created: Final = gateway.post(
                "/model/new",
                {
                    "model_name": model,
                    "litellm_params": {
                        "model": "openai/gpt-4o-mini",
                        "api_base": f"{provider.url}/v1",
                        "api_key": "synthetic-model-key",
                    },
                    "model_info": {"id": identity},
                },
            )
            assert string_value(object_value(created["model_info"])["id"]) == identity
            scenario.cleanups.callback(_delete_model_if_present, gateway, identity)

            response: Final = gateway.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": "model lifecycle"}]},
            )
            assert response.status_code == 200, response.text
            assert response.json()["choices"][0]["message"]["content"] == "available"

            deleted: Final = gateway.request("POST", "/model/delete", {"id": identity})
            assert deleted.status_code == 200, deleted.text
            remaining: Final = gateway.request("GET", "/model/info", params={"litellm_model_id": identity})
            assert remaining.status_code == 400, remaining.text
            assert f"Model id = {identity} not found" in remaining.text

            unavailable: Final = gateway.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": "model lifecycle"}]},
            )
            assert unavailable.status_code == 400, unavailable.text
            assert f"Invalid model name passed in model={model}" in unavailable.text
