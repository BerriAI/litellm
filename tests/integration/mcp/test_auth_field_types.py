"""Only keys take an account map, and a refusal never repeats what was sent."""

from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from integration._support.auth_accounts import LICENSE, Cluster, account_cluster, use_cluster_database
from integration._support.client import Gateway, Scenario
from pydantic import JsonValue

_WHO: Final = "mcp_auth_profiles can only be set on keys"
_SHAPE: Final = "mcp_auth_profiles must map MCP server ids to account ids"


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    with account_cluster(tmp_path_factory.mktemp("field-types")) as value:
        yield value


@pytest.fixture
def pod(cluster: Cluster, monkeypatch: pytest.MonkeyPatch) -> Gateway:
    use_cluster_database(cluster, monkeypatch)
    return cluster.pod


@pytest.fixture
def scenario(pod: Gateway) -> Iterator[Scenario]:
    with pod.scenario() as value:
        yield value


def _refused(pod: Gateway, method: str, path: str, body: Mapping[str, JsonValue], reason: str) -> str:
    response: Final = pod.request(method, path, body)
    assert response.status_code == 422 and reason in response.text, f"{method} {path}: {response.text}"
    return response.text


def test_who_accepts_the_field(pod: Gateway, scenario: Scenario) -> None:
    permission: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": {"some-server": "build"}}
    team: Final = scenario.team()
    user: Final = scenario.user()
    organizations: Final[tuple[tuple[str, str, Mapping[str, JsonValue]], ...]] = (
        (
            ("POST", "/organization/new", {"organization_alias": "refused", "object_permission": permission}),
            (
                "PATCH",
                "/organization/update",
                {"organization_id": scenario.organization(), "object_permission": permission},
            ),
        )
        if LICENSE
        else ()
    )
    for method, path, body in (
        ("POST", "/team/new", {"object_permission": permission}),
        ("POST", "/team/update", {"team_id": team, "object_permission": permission}),
        ("PATCH", f"/team/{team}", {"object_permission": permission}),
        ("POST", "/user/new", {"object_permission": permission}),
        ("POST", "/user/update", {"user_id": user, "object_permission": permission}),
        *organizations,
        ("POST", "/customer/new", {"user_id": "refused-customer", "object_permission": permission}),
        ("POST", "/customer/update", {"user_id": "refused-customer", "object_permission": permission}),
        ("POST", "/project/new", {"team_id": team, "object_permission": permission}),
    ):
        _refused(pod, method, path, body, _WHO)
    fields: Final[dict[str, JsonValue]] = {"object_permission": permission}
    team_keys: Final[dict[str, JsonValue]] = {"team_id": team, "all_keys_in_team": True, "update_fields": fields}
    _refused(pod, "POST", "/team/key/bulk_update", team_keys, "Extra inputs are not permitted")

    key: Final = scenario.key()
    repeated: Final = "canary-value" * 8
    for value in (repeated, {"some-server": repeated}, {"some-server": {"nested": repeated}}, [repeated]):
        sent: Final[dict[str, JsonValue]] = {"object_permission": {"mcp_auth_profiles": value}}
        for method, path, body in (
            ("POST", "/key/generate", sent),
            ("POST", "/key/update", {"key": key, **sent}),
            ("POST", "/key/bulk_update", {"keys": [{"key": key, **sent}]}),
        ):
            assert "canary-value" not in _refused(pod, method, path, body, _SHAPE)
