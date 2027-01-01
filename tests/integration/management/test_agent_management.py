import json
import os
import re
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Final, Literal

import pytest
from integration._support.client import (
    JSON_OBJECT,
    Gateway,
    Scenario,
    list_value,
    object_value,
    string_value,
)
from integration._support.database import read_rows
from integration._support.process import MIGRATE_DEPLOY, OwnedState, owned_proxy
from integration._support.wire import Reply, Request, wire_server
from integration._support.workers import gateway_profile
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

_REDACTED: Final = "REDACTED_BY_LITELM"
_COLD_OPENAPI_SECONDS: Final = 120
_CHANGE_REQUEST_ARTIFACT: Final = re.compile(
    r"(?:(?<![A-Za-z0-9])|(?<=[a-z0-9])(?=[A-Z]))(?i:(?:litellm[_-]?)?(?:change[ _-]*request|governed[ _-]*agent))"
)
_OPENAPI_METHODS: Final = frozenset(("get", "put", "post", "delete", "options", "head", "patch", "trace"))


class _AgentRead(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    agent_name: str
    litellm_params: dict[str, JsonValue] | None
    static_headers: dict[str, str] | None


_AGENT_READS: Final = TypeAdapter(list[_AgentRead])


def _peer_card(url: str, name: str) -> dict[str, JsonValue]:
    return {
        "protocolVersion": "0.3",
        "name": name,
        "description": "Synthetic peer",
        "version": "1.0.0",
        "url": url + "/",
        "capabilities": {"streaming": False},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [],
    }


def _register_agent(gateway: Gateway, scenario: Scenario, name: str, url: str, secret: str) -> str:
    created: Final = gateway.request(
        "POST",
        "/v1/agents",
        {
            "agent_name": name,
            "agent_card_params": _peer_card(url, name),
            "litellm_params": {"api_key": secret, "cost_per_query": 0.1},
            "static_headers": {"Authorization": f"Bearer {secret}"},
        },
    )
    assert created.status_code == 200, created.text
    body: Final = JSON_OBJECT.validate_json(created.content)
    assert secret not in json.dumps(body["litellm_params"]), created.text
    identity: Final = string_value(body["agent_id"])

    def cleanup() -> None:
        deleted: Final = gateway.request("DELETE", f"/v1/agents/{identity}")
        assert deleted.status_code == 200, deleted.text
        assert read_rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id=%s', (identity,)) == []

    scenario.cleanups.callback(cleanup)
    return identity


def test_agent_reads_redact_credentials_filter_by_key_permission_and_keep_the_stored_credential_for_calls(
    gateway: Gateway,
) -> None:
    marker: Final = "agentread" + uuid.uuid4().hex[:12]
    secret: Final = "sk-agent-" + uuid.uuid4().hex

    def upstream(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(body=json.dumps(_peer_card(wire.url, marker)).encode())
        body: Final = JSON_OBJECT.validate_json(request.body)
        return Reply(
            body=json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "kind": "message",
                        "role": "agent",
                        "messageId": "peer-message",
                        "parts": [{"kind": "text", "text": "authorized"}],
                    },
                }
            ).encode()
        )

    with wire_server(upstream) as wire, gateway.scenario() as scenario:
        visible: Final = _register_agent(gateway, scenario, marker + "-visible", wire.url, secret)
        hidden: Final = _register_agent(gateway, scenario, marker + "-hidden", wire.url, secret)
        restricted: Final = scenario.key(object_permission={"agents": [visible]})
        stored_params: Final = {"api_key": _REDACTED, "cost_per_query": 0.1}
        redacted_params: Final = {**stored_params, "is_public": False}

        listed: Final = gateway.client.get("/v1/agents", headers={"Authorization": f"Bearer {restricted}"})
        assert listed.status_code == 200, listed.text
        assert secret not in listed.text, listed.text
        assert [
            (agent.agent_id, agent.litellm_params, agent.static_headers)
            for agent in _AGENT_READS.validate_json(listed.content)
        ] == [(visible, redacted_params, None)], listed.text

        fetched: Final = gateway.client.get(f"/v1/agents/{visible}", headers={"Authorization": f"Bearer {restricted}"})
        assert fetched.status_code == 200, fetched.text
        assert secret not in fetched.text, fetched.text
        read: Final = _AgentRead.model_validate_json(fetched.content)
        assert (read.agent_id, read.static_headers) == (visible, None), fetched.text
        assert read.litellm_params in (stored_params, redacted_params), fetched.text

        refused: Final = gateway.client.get(f"/v1/agents/{hidden}", headers={"Authorization": f"Bearer {restricted}"})
        assert (refused.status_code, refused.json()) == (
            403,
            {"detail": f"Agent '{hidden}' is not allowed for your key/team. Contact proxy admin for access."},
        ), refused.text

        admin_list: Final = gateway.request("GET", "/v1/agents")
        assert admin_list.status_code == 200, admin_list.text
        admin_rows: Final = {
            agent.agent_id: agent.litellm_params
            for agent in _AGENT_READS.validate_json(admin_list.content)
            if agent.agent_id in (visible, hidden)
        }
        assert admin_rows == {visible: redacted_params, hidden: redacted_params}, admin_list.text

        stored: Final = read_rows(
            "SELECT litellm_params->>'api_key' AS api_key FROM \"LiteLLM_AgentsTable\" WHERE agent_id=%s", (visible,)
        )
        assert stored == [{"api_key": secret}], stored

        invoked: Final = gateway.client.post(
            f"/a2a/{visible}",
            headers={"Authorization": f"Bearer {restricted}"},
            json={
                "jsonrpc": "2.0",
                "id": marker,
                "method": "message/send",
                "params": {
                    "message": {
                        "kind": "message",
                        "role": "user",
                        "messageId": marker + "-in",
                        "parts": [{"kind": "text", "text": "ping"}],
                    }
                },
            },
        )
        assert invoked.status_code == 200, invoked.text
        assert invoked.json()["result"]["parts"] == [{"kind": "text", "text": "authorized"}], invoked.text
        posts: Final = tuple(item for item in wire.drain() if item.method == "POST")
        assert [post.headers["authorization"] for post in posts] == [f"Bearer {secret}"], posts


@pytest.fixture(scope="module")
def single_worker_gateway(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with owned_proxy(
        session_gateway,
        tmp_path_factory.mktemp("agent-lifecycle"),
        {},
        workers=1,
        state=OwnedState.PRIVATE,
        coverage_file=gateway_profile(os.environ).coverage_file,
    ) as gateway:
        yield gateway


def test_admin_agent_lifecycle_keeps_identity_across_put_and_patch(single_worker_gateway: Gateway) -> None:
    name: Final = "agent-contract-" + uuid.uuid4().hex
    card: Final = _peer_card("https://example.invalid", name)
    with single_worker_gateway.scenario() as scenario:
        team_id: Final = scenario.team()
        team_key: Final = scenario.key(team_id=team_id)
        create: Final = {"agent_name": name, "agent_card_params": card, "rpm_limit": 10}
        denied: Final = single_worker_gateway.request("POST", "/v1/agents", create, key=team_key)
        assert denied.status_code == 403, denied.text

        created: Final = single_worker_gateway.post("/v1/agents", create)
        agent_id: Final = string_value(created["agent_id"])
        path: Final = f"/v1/agents/{agent_id}"

        def cleanup() -> None:
            response: Final = single_worker_gateway.request("DELETE", path)
            assert response.status_code in (200, 404), response.text

        def assert_agent_matches_row(
            body: dict[str, JsonValue], *, rpm_limit: int, tpm_limit: int | None
        ) -> dict[str, JsonValue]:
            rows: Final = single_worker_gateway.rows(
                'SELECT agent_id, agent_name, rpm_limit, tpm_limit, agent_card_params FROM "LiteLLM_AgentsTable"'
                " WHERE agent_id = %s",
                (agent_id,),
            )
            assert len(rows) == 1, rows
            stored: Final = rows[0]
            assert (stored["agent_id"], stored["agent_name"], stored["rpm_limit"], stored["tpm_limit"]) == (
                agent_id,
                name,
                rpm_limit,
                tpm_limit,
            ), stored
            assert {field: body[field] for field in stored} == stored, body
            return object_value(stored["agent_card_params"])

        def update_agent(
            method: Literal["PUT", "PATCH"],
            payload: dict[str, JsonValue],
            *,
            rpm_limit: int,
            tpm_limit: int | None,
        ) -> dict[str, JsonValue]:
            response: Final = single_worker_gateway.request(method, path, payload)
            assert response.status_code == 200, response.text
            return assert_agent_matches_row(
                JSON_OBJECT.validate_json(response.content), rpm_limit=rpm_limit, tpm_limit=tpm_limit
            )

        scenario.cleanups.callback(cleanup)
        created_card: Final = assert_agent_matches_row(created, rpm_limit=10, tpm_limit=None)
        supplied_fields: Final = ("name", "description", "version", "url")
        assert {field: created_card[field] for field in supplied_fields} == {
            field: card[field] for field in supplied_fields
        }, created_card

        duplicate: Final = single_worker_gateway.request("POST", "/v1/agents", create)
        assert duplicate.status_code in (400, 409), duplicate.text
        assert single_worker_gateway.rows(
            'SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', (name,)
        ) == [{"agent_id": agent_id}]

        put_changes: Final = {"description": "Replaced by PUT", "version": "1.0.1"}
        after_replace: Final = update_agent(
            "PUT", {"agent_name": name, "agent_card_params": {**card, **put_changes}}, rpm_limit=10, tpm_limit=None
        )
        assert after_replace == {**created_card, **put_changes}, after_replace

        unnamed_put: Final = single_worker_gateway.request("PUT", path, {"tpm_limit": 500})
        assert unnamed_put.status_code == 422, unnamed_put.text
        assert single_worker_gateway.rows(
            'SELECT tpm_limit FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,)
        ) == [{"tpm_limit": None}]
        after_put: Final = update_agent("PUT", {"agent_name": name, "tpm_limit": 500}, rpm_limit=10, tpm_limit=500)
        assert after_put == after_replace, after_put

        patch_changes: Final = {"description": "Updated by Terraform", "version": "1.0.2"}
        after_card_patch: Final = update_agent(
            "PATCH", {"agent_name": name, "agent_card_params": {**card, **patch_changes}}, rpm_limit=10, tpm_limit=500
        )
        assert after_card_patch == {**created_card, **patch_changes}, after_card_patch
        fetched_after_card_patch: Final = single_worker_gateway.get(path)
        assert assert_agent_matches_row(fetched_after_card_patch, rpm_limit=10, tpm_limit=500) == after_card_patch, (
            fetched_after_card_patch
        )

        after_rate_patch: Final = update_agent("PATCH", {"rpm_limit": 20}, rpm_limit=20, tpm_limit=500)
        assert after_rate_patch == after_card_patch, after_rate_patch

        fetched: Final = single_worker_gateway.get(path)
        assert assert_agent_matches_row(fetched, rpm_limit=20, tpm_limit=500) == after_rate_patch, fetched

        deleted: Final = single_worker_gateway.request("DELETE", path)
        assert (deleted.status_code, deleted.json()) == (200, {"message": f"Agent {agent_id} deleted successfully"})
        assert (
            single_worker_gateway.rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,))
            == []
        )
        missing: Final = single_worker_gateway.request("GET", path)
        assert missing.status_code == 404, missing.text


def _change_request_artifacts(names: Iterable[str]) -> list[str]:
    return sorted({name for name in names if _CHANGE_REQUEST_ARTIFACT.search(name)})


def _operation_metadata(paths: dict[str, JsonValue]) -> Iterator[str]:
    for path in paths.values():
        for method, operation in object_value(path).items():
            if method in _OPENAPI_METHODS:
                fields = object_value(operation)
                for field in ("operationId", "summary"):
                    if field in fields:
                        yield string_value(fields[field])
                for tag in list_value(fields.get("tags", [])):
                    yield string_value(tag)


def test_shipping_proxy_does_not_expose_change_requests(gateway: Gateway) -> None:
    openapi: Final = gateway.client.get(
        "/openapi.json", headers={"Authorization": f"Bearer {gateway.key}"}, timeout=_COLD_OPENAPI_SECONDS
    )
    assert openapi.status_code == 200, openapi.text
    document: Final = JSON_OBJECT.validate_json(openapi.content)
    paths: Final = object_value(document["paths"])
    assert "/v1/agents" in paths
    components: Final = object_value(document["components"])
    schemas: Final = object_value(components["schemas"])
    assert "AgentCard" in schemas
    assert _change_request_artifacts(paths) == []
    for group, entries in components.items():
        if not group.startswith("x-"):
            assert _change_request_artifacts(object_value(entries)) == []
    for name, schema in schemas.items():
        properties = object_value(object_value(schema).get("properties", {}))
        assert _change_request_artifacts(properties) == [], name
    tags: Final = list_value(document.get("tags", []))
    assert _change_request_artifacts(string_value(object_value(tag)["name"]) for tag in tags) == []
    assert _change_request_artifacts(_operation_metadata(paths)) == []

    routes: Final = [object_value(route) for route in list_value(gateway.get("/routes")["routes"])]
    assert any(route["path"] == "/routes" for route in routes)
    for field in ("path", "name", "endpoint"):
        assert (
            _change_request_artifacts(string_value(route[field]) for route in routes if route[field] is not None) == []
        )

    for method, response in (
        ("GET", gateway.request("GET", "/v1/change_requests")),
        ("POST", gateway.request("POST", "/v1/change_requests")),
    ):
        assert response.status_code == 404, (method, response.text)
        assert JSON_OBJECT.validate_json(response.content) == {"detail": "Not Found"}, method


def test_shipping_proxy_does_not_install_change_request_storage(gateway: Gateway, tmp_path: Path) -> None:
    with owned_proxy(
        gateway,
        tmp_path,
        {},
        database_setup=MIGRATE_DEPLOY,
        state=OwnedState.PRIVATE,
        coverage_file=gateway_profile(os.environ).coverage_file,
    ) as shipping:
        tables: Final = {
            string_value(row["tablename"])
            for row in shipping.rows(
                "SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname = current_schema()", ()
            )
        }
        assert "LiteLLM_AgentsTable" in tables, tables
        assert _change_request_artifacts(tables) == []

        columns: Final = shipping.rows(
            "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = current_schema()", ()
        )
        assert {"table_name": "LiteLLM_AgentsTable", "column_name": "agent_id"} in columns
        assert _change_request_artifacts(string_value(row["column_name"]) for row in columns) == []

        migrations: Final = shipping.rows(
            'SELECT migration_name FROM "_prisma_migrations" WHERE rolled_back_at IS NULL', ()
        )
        assert migrations
        assert _change_request_artifacts(string_value(row["migration_name"]) for row in migrations) == []
