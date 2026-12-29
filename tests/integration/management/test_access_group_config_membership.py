import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from pydantic import JsonValue

from tests.integration._support.client import Gateway, Scenario, list_value, object_value, string_value
from tests.integration._support.process import owned_proxy

CONFIG_GROUP: Final = "config-group"
MIXED_GROUP: Final = "mixed-group"
FIRST_MODEL: Final = "config-model-a"
SECOND_MODEL: Final = "config-model-b"
TWIN_MODEL: Final = "config-twin"
TWIN_GROUPS: Final = ("twin-group-a", "twin-group-b")
EXPAND: Final = {"scope": "expand"}
CONFIG_GROUP_ENTRY: Final = {
    "access_group": CONFIG_GROUP,
    "model_names": [FIRST_MODEL, SECOND_MODEL],
    "deployment_count": 2,
    "budget_writable": False,
    "spend": 0.0,
    "budget": None,
}


def _config_deployment(name: str, groups: tuple[str, ...], upstream_url: str) -> dict[str, JsonValue]:
    return {
        "model_name": name,
        "litellm_params": {
            "model": "openai/gpt-4o-mini",
            "api_key": "integration-provider-key",
            "api_base": f"{upstream_url}/v1",
        },
        "model_info": {"access_groups": list(groups)},
    }


@pytest.fixture(scope="module")
def config_groups(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("config_access_groups")
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "config_access_groups.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **config,
                "model_list": [
                    _config_deployment(FIRST_MODEL, (CONFIG_GROUP, MIXED_GROUP), session_gateway.upstream_url),
                    _config_deployment(SECOND_MODEL, (CONFIG_GROUP,), session_gateway.upstream_url),
                    *(_config_deployment(TWIN_MODEL, (group,), session_gateway.upstream_url) for group in TWIN_GROUPS),
                ],
            }
        )
    )
    with owned_proxy(session_gateway, directory, {}, config=path) as proxy:
        yield proxy


def _assert_proxy_serves_every_config_group(proxy: Gateway) -> None:
    served: Final = proxy.get("/models", {"include_model_access_groups": "true", "only_model_access_groups": "true"})
    names: Final = {string_value(object_value(entry)["id"]) for entry in list_value(served["data"])}
    assert names == {CONFIG_GROUP, MIXED_GROUP, *TWIN_GROUPS}, served


def _listed(
    proxy: Gateway, key: str | None = None, *, scope: Mapping[str, str] | None = EXPAND
) -> dict[str, dict[str, JsonValue]]:
    response: Final = proxy.request("GET", "/access_group/list", key=key, params=scope)
    assert response.status_code == 200, response.text
    groups: Final = tuple(object_value(entry) for entry in list_value(object_value(response.json())["access_groups"]))
    return {string_value(group["access_group"]): group for group in groups}


def _info(
    proxy: Gateway, group: str, key: str | None = None, *, scope: Mapping[str, str] | None = EXPAND
) -> httpx.Response:
    return proxy.request("GET", f"/access_group/{group}/info", key=key, params=scope)


def _stored_member_of_mixed_group(scenario: Scenario) -> str:
    return scenario.model(name=f"stored-{uuid.uuid4().hex}", model_info={"access_groups": [MIXED_GROUP]})


def _assert_reads_only_stored_membership(
    proxy: Gateway, stored: str, key: str | None, scope: Mapping[str, str] | None
) -> None:
    listed: Final = _listed(proxy, key, scope=scope)
    assert {name: (group["model_names"], group["deployment_count"]) for name, group in listed.items()} == {
        MIXED_GROUP: ([stored], 1)
    }, listed
    mixed: Final = _info(proxy, MIXED_GROUP, key, scope=scope)
    assert mixed.status_code == 200, mixed.text
    assert mixed.json() == listed[MIXED_GROUP]
    config_only: Final = _info(proxy, CONFIG_GROUP, key, scope=scope)
    assert config_only.status_code == 404, config_only.text


def test_default_reads_leave_config_membership_out(config_groups: Gateway) -> None:
    _assert_proxy_serves_every_config_group(config_groups)
    with config_groups.scenario() as scenario:
        _assert_reads_only_stored_membership(config_groups, _stored_member_of_mixed_group(scenario), None, None)


def test_expanded_list_shows_a_group_that_only_the_config_file_defines(config_groups: Gateway) -> None:
    _assert_proxy_serves_every_config_group(config_groups)
    listed: Final = _listed(config_groups)
    assert listed.get(CONFIG_GROUP) == CONFIG_GROUP_ENTRY, listed


def test_expanded_lookup_of_a_config_only_group_matches_its_list_entry(config_groups: Gateway) -> None:
    _assert_proxy_serves_every_config_group(config_groups)
    info: Final = _info(config_groups, CONFIG_GROUP)
    assert info.status_code == 200, info.text
    assert info.json() == CONFIG_GROUP_ENTRY
    assert info.json() == _listed(config_groups)[CONFIG_GROUP]


def test_expanded_reads_show_every_group_of_config_deployments_that_differ_only_in_their_groups(
    config_groups: Gateway,
) -> None:
    _assert_proxy_serves_every_config_group(config_groups)
    listed: Final = _listed(config_groups)
    twins: Final = {name: listed.get(name) for name in TWIN_GROUPS}
    assert twins == {
        name: {**CONFIG_GROUP_ENTRY, "access_group": name, "model_names": [TWIN_MODEL], "deployment_count": 1}
        for name in TWIN_GROUPS
    }, listed
    for name, entry in twins.items():
        info: Final = _info(config_groups, name)
        assert info.status_code == 200, info.text
        assert info.json() == entry


def test_expanded_reads_count_each_deployment_of_a_mixed_group_once(config_groups: Gateway) -> None:
    _assert_proxy_serves_every_config_group(config_groups)
    with config_groups.scenario() as scenario:
        stored: Final = _stored_member_of_mixed_group(scenario)
        listed: Final = _listed(config_groups)
        assert listed[MIXED_GROUP]["model_names"] == [FIRST_MODEL, stored], listed
        assert listed[MIXED_GROUP]["deployment_count"] == 2, listed
        info: Final = _info(config_groups, MIXED_GROUP)
        assert info.status_code == 200, info.text
        assert info.json() == listed[MIXED_GROUP]


def test_budget_writable_says_which_groups_accept_a_budget(config_groups: Gateway) -> None:
    _assert_proxy_serves_every_config_group(config_groups)
    with config_groups.scenario() as scenario:
        _stored_member_of_mixed_group(scenario)
        listed: Final = _listed(config_groups)
        assert {name: group.get("budget_writable") for name, group in listed.items()} == {
            CONFIG_GROUP: False,
            MIXED_GROUP: True,
            **dict.fromkeys(TWIN_GROUPS, False),
        }, listed
        scenario.cleanups.callback(config_groups.request, "DELETE", f"/access_group/{MIXED_GROUP}/budget")
        statuses: Final = {
            group: config_groups.request("PUT", f"/access_group/{group}/budget", {"max_budget": 10.0}).status_code
            for group in (CONFIG_GROUP, MIXED_GROUP)
        }
        assert statuses == {CONFIG_GROUP: 404, MIXED_GROUP: 200}


def _clear_budget(proxy: Gateway, group: str) -> None:
    with proxy.scenario() as scenario:
        scenario.model(model_info={"access_groups": [group]})
        cleared: Final = proxy.request("DELETE", f"/access_group/{group}/budget")
        assert cleared.status_code == 200, cleared.text


def test_expanded_reads_still_show_a_budget_after_the_last_stored_model_leaves_the_group(
    config_groups: Gateway,
) -> None:
    _assert_proxy_serves_every_config_group(config_groups)
    budget_path: Final = f"/access_group/{MIXED_GROUP}/budget"
    with config_groups.scenario() as scenario:
        with config_groups.scenario() as membership:
            _stored_member_of_mixed_group(membership)
            saved: Final = config_groups.request("PUT", budget_path, {"max_budget": 12.5})
            assert saved.status_code == 200, saved.text
            scenario.cleanups.callback(_clear_budget, config_groups, MIXED_GROUP)
        listed: Final = _listed(config_groups)
        assert MIXED_GROUP in listed, listed
        entry: Final = listed[MIXED_GROUP]
        assert (entry["model_names"], entry["deployment_count"], entry["budget_writable"]) == (
            [FIRST_MODEL],
            1,
            False,
        ), entry
        assert object_value(entry["budget"])["max_budget"] == 12.5, entry
        info: Final = _info(config_groups, MIXED_GROUP)
        assert info.status_code == 200, info.text
        assert info.json() == entry
        assert config_groups.request("PUT", budget_path, {"max_budget": 1.0}).status_code == 404


def test_view_only_admin_reads_the_same_expanded_membership_as_the_admin(config_groups: Gateway) -> None:
    _assert_proxy_serves_every_config_group(config_groups)
    with config_groups.scenario() as scenario:
        _stored_member_of_mixed_group(scenario)
        viewer: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin_viewer"))
        listed: Final = _listed(config_groups, viewer)
        assert listed.get(CONFIG_GROUP) == CONFIG_GROUP_ENTRY, listed
        assert listed == _listed(config_groups)
        for name, group in listed.items():
            info: Final = _info(config_groups, name, viewer)
            assert info.status_code == 200, info.text
            assert info.json() == group


def test_key_without_an_admin_role_reads_only_stored_membership_in_expanded_scope(config_groups: Gateway) -> None:
    _assert_proxy_serves_every_config_group(config_groups)
    with config_groups.scenario() as scenario:
        stored: Final = _stored_member_of_mixed_group(scenario)
        key: Final = scenario.key(allowed_routes=["/access_group/*"])
        _assert_reads_only_stored_membership(config_groups, stored, key, EXPAND)


@pytest.mark.parametrize("path", ["/access_group/list", f"/access_group/{CONFIG_GROUP}/info"])
def test_unknown_scope_is_rejected(config_groups: Gateway, path: str) -> None:
    response: Final = config_groups.request("GET", path, params={"scope": "everything"})
    assert response.status_code == 400, response.text
    assert "Only 'expand' is currently supported. Received: everything" in response.text
