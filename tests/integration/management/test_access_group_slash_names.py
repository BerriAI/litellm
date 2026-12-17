import uuid
from typing import Final
from urllib.parse import quote

import pytest

from tests.integration._support.client import Gateway, object_value


def test_slash_access_group_management_and_budget_routes_accept_raw_and_encoded_paths(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model_a: Final = scenario.model()
        model_b: Final = scenario.model()
        group: Final = f"team/prod-{uuid.uuid4().hex[:8]}"
        encoded: Final = quote(group, safe="")

        created: Final = gateway.request(
            "POST",
            "/access_group/new",
            {"access_group": group, "model_names": [model_a]},
        )
        assert created.status_code == 200, created.text
        assert object_value(created.json())["access_group"] == group, created.text

        info_raw: Final = gateway.request("GET", f"/access_group/{group}/info")
        assert info_raw.status_code == 200, info_raw.text
        info_raw_body: Final = object_value(info_raw.json())
        assert info_raw_body["access_group"] == group, info_raw_body
        assert info_raw_body["model_names"] == [model_a], info_raw_body

        info_encoded: Final = gateway.request("GET", f"/access_group/{encoded}/info")
        assert info_encoded.status_code == 200, info_encoded.text
        assert object_value(info_encoded.json())["access_group"] == group, info_encoded.text

        updated_raw: Final = gateway.request(
            "PUT",
            f"/access_group/{group}/update",
            {"model_names": [model_b]},
        )
        assert updated_raw.status_code == 200, updated_raw.text
        assert object_value(updated_raw.json())["access_group"] == group, updated_raw.text

        updated_encoded: Final = gateway.request(
            "PUT",
            f"/access_group/{encoded}/update",
            {"model_names": [model_a, model_b]},
        )
        assert updated_encoded.status_code == 200, updated_encoded.text
        assert object_value(updated_encoded.json())["access_group"] == group, updated_encoded.text

        set_budget: Final = gateway.request(
            "PUT",
            f"/access_group/{encoded}/budget",
            {"max_budget": 10.0, "budget_duration": "30d"},
        )
        assert set_budget.status_code == 200, set_budget.text
        set_budget_body: Final = object_value(set_budget.json())
        assert set_budget_body["access_group"] == group, set_budget_body
        assert object_value(set_budget_body["budget"])["max_budget"] == 10.0, set_budget_body

        get_budget_raw: Final = gateway.request("GET", f"/access_group/{group}/budget")
        assert get_budget_raw.status_code == 200, get_budget_raw.text
        assert object_value(object_value(get_budget_raw.json())["budget"])["max_budget"] == 10.0, get_budget_raw.text

        get_budget_encoded: Final = gateway.request("GET", f"/access_group/{encoded}/budget")
        assert get_budget_encoded.status_code == 200, get_budget_encoded.text
        assert object_value(object_value(get_budget_encoded.json())["budget"])["max_budget"] == 10.0, (
            get_budget_encoded.text
        )

        del_budget: Final = gateway.request("DELETE", f"/access_group/{group}/budget")
        assert del_budget.status_code == 200, del_budget.text
        assert object_value(del_budget.json())["budget_deleted"] is True, del_budget.text

        listed: Final = gateway.request("GET", "/access_group/list")
        assert listed.status_code == 200, listed.text
        listed_groups: Final = object_value(listed.json())["access_groups"]
        assert isinstance(listed_groups, list), listed.text
        listed_names: Final = {object_value(entry)["access_group"] for entry in listed_groups}
        assert group in listed_names, listed.text

        deleted: Final = gateway.request("DELETE", f"/access_group/{encoded}/delete")
        assert deleted.status_code == 200, deleted.text
        assert object_value(deleted.json())["access_group"] == group, deleted.text

        after_delete: Final = gateway.request("GET", f"/access_group/{group}/info")
        assert after_delete.status_code == 404, after_delete.text


def test_nested_slash_access_group_round_trips_over_raw_path(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        group: Final = f"org/team/prod-{uuid.uuid4().hex[:8]}"

        created: Final = gateway.request("POST", "/access_group/new", {"access_group": group, "model_names": [model]})
        assert created.status_code == 200, created.text

        info: Final = gateway.request("GET", f"/access_group/{group}/info")
        assert info.status_code == 200, info.text
        assert object_value(info.json())["access_group"] == group, info.text

        deleted: Final = gateway.request("DELETE", f"/access_group/{group}/delete")
        assert deleted.status_code == 200, deleted.text
        assert object_value(deleted.json())["access_group"] == group, deleted.text


@pytest.mark.parametrize(
    "unsafe_name",
    [
        "/",
        "/team/prod",
        "team/prod/",
        "team//prod",
        ".",
        "..",
        "team/./prod",
        "team/../prod",
    ],
)
def test_create_access_group_rejects_unsafe_path_segments(gateway: Gateway, unsafe_name: str) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model()
        response: Final = gateway.request(
            "POST",
            "/access_group/new",
            {"access_group": unsafe_name, "model_names": [model]},
        )
        assert response.status_code == 400, (
            f"expected 400 for {unsafe_name!r}, got {response.status_code}: {response.text}"
        )
