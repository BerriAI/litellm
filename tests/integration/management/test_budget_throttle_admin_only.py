from collections.abc import Mapping
from typing import Final

import httpx2 as httpx
import pytest
from integration._support.client import Gateway, Scenario, delete_key_if_present, object_value, string_value
from integration._support.database import read_rows
from integration.management._batch_file_caps import hashed
from pydantic import JsonValue

FLAG: Final = "throttle_on_budget_exceeded"
REFUSAL: Final = "Only proxy admins can enable throttle_on_budget_exceeded on a key."
AS_REQUEST_FIELD: Final[Mapping[str, JsonValue]] = {FLAG: True}
INSIDE_METADATA: Final[Mapping[str, JsonValue]] = {"metadata": {FLAG: True}}
FORMS: Final = pytest.mark.parametrize(
    "flag", (AS_REQUEST_FIELD, INSIDE_METADATA), ids=("request_field", "inside_metadata")
)


def _assert_refused(response: httpx.Response) -> None:
    assert response.status_code == 403, response.text
    error: Final = object_value(response.json()["error"])
    assert error["message"] == str({"error": REFUSAL}), response.text


def _key_metadata(token: str) -> JsonValue:
    rows: Final = read_rows('SELECT metadata FROM "LiteLLM_VerificationToken" WHERE token = %s', (hashed(token),))
    assert len(rows) == 1, rows
    return rows[0]["metadata"]


def _internal_user_key(scenario: Scenario) -> tuple[str, str]:
    user: Final = scenario.user(user_role="internal_user")
    return user, scenario.key(user_id=user)


def _own_replaceable_key(gateway: Gateway, scenario: Scenario, caller: str) -> str:
    created: Final = gateway.request("POST", "/key/generate", {}, key=caller)
    assert created.status_code == 200, created.text
    key: Final = string_value(created.json()["key"])
    scenario.cleanups.callback(delete_key_if_present, gateway, key)
    return key


def _drop_created_key(gateway: Gateway, scenario: Scenario, response: httpx.Response) -> None:
    if response.status_code == 200 and response.json().get("key"):
        scenario.cleanups.callback(delete_key_if_present, gateway, string_value(response.json()["key"]))


@FORMS
def test_internal_user_cannot_enable_budget_throttle_on_a_new_key(
    gateway: Gateway, flag: Mapping[str, JsonValue]
) -> None:
    with gateway.scenario() as scenario:
        user, caller = _internal_user_key(scenario)
        refused: Final = gateway.request("POST", "/key/generate", dict(flag), key=caller)
        _drop_created_key(gateway, scenario, refused)
        _assert_refused(refused)
        owned: Final = read_rows('SELECT token FROM "LiteLLM_VerificationToken" WHERE user_id = %s', (user,))
        assert owned == [{"token": hashed(caller)}]


@FORMS
def test_internal_user_cannot_enable_budget_throttle_on_their_existing_key(
    gateway: Gateway, flag: Mapping[str, JsonValue]
) -> None:
    with gateway.scenario() as scenario:
        _, caller = _internal_user_key(scenario)
        key: Final = _own_replaceable_key(gateway, scenario, caller)
        refused: Final = gateway.request("POST", "/key/update", {"key": key, **flag}, key=caller)
        _assert_refused(refused)
        assert _key_metadata(key) == {}


@FORMS
def test_internal_user_cannot_enable_budget_throttle_on_a_regenerated_key(
    gateway: Gateway, flag: Mapping[str, JsonValue]
) -> None:
    with gateway.scenario() as scenario:
        _, caller = _internal_user_key(scenario)
        key: Final = _own_replaceable_key(gateway, scenario, caller)
        refused: Final = gateway.request("POST", "/key/regenerate", {"key": key, **flag}, key=caller)
        _drop_created_key(gateway, scenario, refused)
        _assert_refused(refused)
        assert _key_metadata(key) == {}


def test_internal_user_can_resend_metadata_of_a_key_an_admin_set_to_throttle(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        _, caller = _internal_user_key(scenario)
        key: Final = _own_replaceable_key(gateway, scenario, caller)
        gateway.post("/key/update", {"key": key, "metadata": {FLAG: True}})
        resent: Final = gateway.request(
            "POST", "/key/update", {"key": key, "metadata": {FLAG: True, "owner": "throttle-audit"}}, key=caller
        )
        assert resent.status_code == 200, resent.text
        assert _key_metadata(key) == {FLAG: True, "owner": "throttle-audit"}


@FORMS
def test_proxy_admin_can_enable_budget_throttle_on_a_new_key(gateway: Gateway, flag: Mapping[str, JsonValue]) -> None:
    with gateway.scenario() as scenario:
        key: Final = scenario.key(**flag)
        assert _key_metadata(key) == {FLAG: True}
