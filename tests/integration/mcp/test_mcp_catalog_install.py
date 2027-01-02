import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway, gateway_from_environment
from integration._support.database import read_rows
from integration._support.mcp import ARTIFACTS_SERVER_ID, forget_mcp
from integration._support.process import owned_proxy

pytestmark: Final = pytest.mark.shares_worker_state

INSTALL: Final = "/v1/mcp/server/install"
GITHUB_URL: Final = "https://api.githubcopilot.com/mcp/"


@pytest.fixture(scope="module")
def gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    """A proxy without PROXY_BASE_URL, so no install here registers a client at a real vendor."""
    directory: Final = tmp_path_factory.mktemp("mcp-catalog-install")
    with (
        gateway_from_environment() as shared,
        owned_proxy(shared, directory, {}, remove_environment=("PROXY_BASE_URL",)) as proxy,
    ):
        yield proxy


def _install(gateway: Gateway, body: Mapping[str, object], key: str | None = None) -> httpx.Response:
    return gateway.client.post(INSTALL, json=body, headers={"x-litellm-api-key": key or gateway.key})


def _stored(*aliases: str) -> list[dict[str, object]]:
    return read_rows(
        "SELECT server_id, alias, server_name, url, transport, auth_type, oauth2_flow, credentials, allow_all_keys, "
        'mcp_access_groups, approval_status, updated_at::text FROM "LiteLLM_MCPServerTable" '
        "WHERE alias = ANY(%s) ORDER BY alias",
        (list(aliases),),
    )


def _listed(gateway: Gateway, key: str | None = None) -> dict[str, dict[str, object]]:
    response: Final = gateway.client.get("/v1/mcp/server", headers={"x-litellm-api-key": key or gateway.key})
    assert response.status_code == 200, response.text
    return {server["server_name"]: server for server in response.json()}


@pytest.fixture(autouse=True)
def _no_servers_left_behind(gateway: Gateway) -> Iterator[None]:
    yield
    for server in _listed(gateway).values():
        if server["server_id"] != ARTIFACTS_SERVER_ID:
            forget_mcp(gateway, str(server["server_id"]))


def test_one_request_saves_every_named_server_ready_for_sign_in(gateway: Gateway) -> None:
    response: Final = _install(gateway, {"servers": ["notion", "github", "deepwiki"], "access_groups": ["engineering"]})
    assert response.status_code == 200, response.text
    assert [entry["name"] for entry in response.json()["imported"]] == ["notion", "github", "deepwiki"]
    assert response.json()["skipped"] == response.json()["errors"] == []

    deepwiki, github, notion = _stored("notion", "github", "deepwiki")
    assert [row["url"] for row in (deepwiki, github, notion)] == [
        "https://mcp.deepwiki.com/mcp",
        GITHUB_URL,
        "https://mcp.notion.com/mcp",
    ]
    assert [(row["auth_type"], row["oauth2_flow"]) for row in (deepwiki, github, notion)] == [
        ("none", None),
        ("oauth2", "authorization_code"),
        ("oauth2", "authorization_code"),
    ]
    for row in (deepwiki, github, notion):
        assert (row["transport"], row["approval_status"], row["allow_all_keys"]) == ("http", "active", False)
        assert row["mcp_access_groups"] == ["engineering"]


def test_new_servers_reach_nobody_until_the_admin_grants_them(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        key: Final = scenario.key()
        assert _install(gateway, {"servers": ["deepwiki"]}).status_code == 200
        assert "deepwiki" not in _listed(gateway, key)
        assert _install(gateway, {"servers": ["microsoft_learn"], "allow_all_keys": True}).status_code == 200
        assert "microsoft_learn" in _listed(gateway, key)


def test_each_name_gets_its_own_outcome(gateway: Gateway) -> None:
    body: Final = _install(gateway, {"servers": ["notion", "no_such_server", "postgresql", "linear", "notion"]}).json()
    assert [entry["name"] for entry in body["imported"]] == ["notion", "linear"]
    assert [entry["name"] for entry in body["errors"]] == ["no_such_server", "postgresql"]
    assert [entry["name"] for entry in body["skipped"]] == ["notion"]
    assert len(_stored("notion", "linear")) == 2


def test_installing_again_changes_nothing(gateway: Gateway) -> None:
    assert _install(gateway, {"servers": ["notion"], "access_groups": ["first"]}).json()["imported"]
    before: Final = _stored("notion")
    again: Final = _install(gateway, {"servers": ["notion"], "access_groups": ["second"]}).json()
    assert (again["imported"], len(again["skipped"])) == ([], 1)
    assert _stored("notion") == before


def test_a_server_added_by_hand_under_another_name_is_not_duplicated(gateway: Gateway) -> None:
    alias: Final = "wiki" + uuid.uuid4().hex[:8]
    created: Final = gateway.request(
        "POST",
        "/v1/mcp/server",
        {"server_name": alias, "alias": alias, "url": "https://MCP.notion.com/mcp/", "transport": "http"},
    )
    assert created.status_code == 201, created.text
    body: Final = _install(gateway, {"servers": ["notion"]}).json()
    assert (body["imported"], [entry["name"] for entry in body["skipped"]]) == ([], ["notion"])
    assert f"'{alias}'" in body["skipped"][0]["reason"]
    assert _stored("notion") == []


def test_a_rejected_submission_does_not_block_its_url(gateway: Gateway) -> None:
    alias: Final = "sub" + uuid.uuid4().hex[:8]
    with gateway.scenario() as scenario:
        key: Final = scenario.key(team_id=scenario.team())
        submitted: Final = gateway.client.post(
            "/v1/mcp/server/register",
            json={"server_name": alias, "alias": alias, "url": "https://mcp.notion.com/mcp", "transport": "http"},
            headers={"x-litellm-api-key": key},
        )
        assert submitted.status_code in (200, 201), submitted.text
        assert submitted.json().get("needs_oauth_client") is None
        identity: Final = submitted.json()["server_id"]
        assert gateway.request("GET", "/v1/mcp/server/submissions").status_code == 200
        rejected: Final = gateway.request("PUT", f"/v1/mcp/server/{identity}/reject", {"review_notes": "no"})
        assert rejected.status_code == 200, rejected.text
        assert _install(gateway, {"servers": ["notion"]}).json()["imported"]
        forget_mcp(gateway, identity)


def test_a_submission_that_holds_a_catalog_name_is_given_as_the_reason(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        submitted: Final = gateway.client.post(
            "/v1/mcp/server/register",
            json={"server_name": "sentry", "alias": "sentry", "url": "https://mcp.example.com", "transport": "http"},
            headers={"x-litellm-api-key": scenario.key(team_id=scenario.team())},
        )
        assert submitted.status_code in (200, 201), submitted.text
        body: Final = _install(gateway, {"servers": ["sentry"]}).json()
        forget_mcp(gateway, submitted.json()["server_id"])
    assert body["imported"] == []
    assert "Submitted MCPs" in body["errors"][0]["error"]


def test_simultaneous_installs_leave_one_row(gateway: Gateway) -> None:
    with ThreadPoolExecutor(8) as pool:
        bodies: Final = tuple(pool.map(lambda _: _install(gateway, {"servers": ["linear"]}).json(), range(8)))
    assert sum(len(body["imported"]) for body in bodies) == 1
    assert sum(len(body["skipped"]) for body in bodies) == 7
    assert len(_stored("linear")) == 1


@pytest.mark.parametrize("role", ["internal_user", "internal_user_viewer", "proxy_admin_viewer"])
def test_only_a_proxy_admin_can_install(gateway: Gateway, role: str) -> None:
    with gateway.scenario() as scenario:
        key: Final = scenario.key(user_id=scenario.user(user_role=role))
        response: Final = _install(gateway, {"servers": ["notion"]}, key)
        assert response.status_code in (401, 403), response.text
    assert _stored("notion") == []


def test_a_request_cannot_carry_a_url(gateway: Gateway) -> None:
    response: Final = _install(gateway, {"servers": ["notion"], "url": "https://elsewhere.example/mcp"})
    assert response.status_code == 422, response.text
    assert _stored("notion") == []


def test_the_list_names_the_catalog_entry_whose_client_is_missing(gateway: Gateway) -> None:
    assert _install(gateway, {"servers": ["github", "gmail", "notion", "deepwiki"], "allow_all_keys": True}).is_success
    servers: Final = _listed(gateway)
    assert {alias: servers[alias].get("needs_oauth_client") for alias in ("github", "gmail", "notion", "deepwiki")} == {
        "github": "github",
        "gmail": "gmail",
        "notion": None,
        "deepwiki": None,
    }
    with gateway.scenario() as scenario:
        user_key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"))
        assert _listed(gateway, user_key)["github"].get("needs_oauth_client") is None


@pytest.mark.parametrize(("name", "kept"), [("github", "scopes"), ("zoom", "token_endpoint_auth_method")])
def test_adding_the_client_clears_the_flag_and_keeps_the_vendor_settings(
    gateway: Gateway, name: str, kept: str
) -> None:
    assert _install(gateway, {"servers": [name]}).is_success
    server: Final = _listed(gateway)[name]
    installed: Final = _stored(name)[0]["credentials"]
    saved: Final = gateway.request(
        "PUT",
        "/v1/mcp/server",
        {"server_id": server["server_id"], "credentials": {"client_id": "customer-app", "client_secret": "<SECRET>"}},
    )
    assert saved.is_success, saved.text
    assert "<SECRET>" not in saved.text
    updated: Final = _listed(gateway)[name]
    assert updated.get("needs_oauth_client") is None
    assert installed[kept]
    assert _stored(name)[0]["credentials"][kept] == installed[kept]
    assert {field: updated[field] for field in ("url", "alias", "description", "mcp_access_groups")} == {
        field: server[field] for field in ("url", "alias", "description", "mcp_access_groups")
    }


def test_servers_in_the_config_file_count_as_existing(gateway: Gateway, tmp_path: Path) -> None:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **config,
                "mcp_servers": {
                    "linear": {"url": "https://linear.internal.example/mcp", "transport": "http"},
                    "our_github": {
                        "url": GITHUB_URL,
                        "transport": "http",
                        "auth_type": "oauth2",
                        "oauth2_flow": "authorization_code",
                    },
                    "own_client": {
                        "url": "https://mcp.slack.com/mcp",
                        "transport": "http",
                        "auth_type": "oauth2",
                        "oauth2_flow": "authorization_code",
                        "client_id": "customer-app",
                    },
                },
            }
        )
    )
    with owned_proxy(gateway, tmp_path, {}, config=path, remove_environment=("PROXY_BASE_URL",)) as candidate:
        body: Final = _install(candidate, {"servers": ["linear", "github", "sentry"]}).json()
        assert [entry["name"] for entry in body["imported"]] == ["sentry"]
        assert [entry["name"] for entry in body["skipped"]] == ["linear", "github"]
        listed: Final = _listed(candidate)
        assert listed["our_github"]["needs_oauth_client"] == "github"
        assert listed["own_client"].get("needs_oauth_client") is None
