import uuid
from typing import Final

from tests.integration._support.client import Gateway, string_value


def _model_id(gateway: Gateway, model_name: str) -> str:
    rows: Final = gateway.rows('SELECT model_id FROM "LiteLLM_ProxyModelTable" WHERE model_name = %s', (model_name,))
    assert len(rows) == 1, rows
    return string_value(rows[0]["model_id"])


def _access_groups_of(gateway: Gateway, model_id: str) -> object:
    rows: Final = gateway.rows(
        """SELECT model_info::jsonb -> 'access_groups' AS access_groups FROM "LiteLLM_ProxyModelTable" WHERE model_id = %s""",
        (model_id,),
    )
    assert len(rows) == 1, rows
    return rows[0]["access_groups"]


def test_access_group_new_with_a_later_unknown_model_id_writes_nothing_and_can_be_retried(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        first: Final = _model_id(gateway, scenario.model())
        second: Final = _model_id(gateway, scenario.model())
        group: Final = f"partial-grp-{uuid.uuid4().hex}"
        unknown: Final = f"invalid-id-{uuid.uuid4().hex}"

        refused: Final = gateway.request(
            "POST", "/access_group/new", {"access_group": group, "model_ids": [first, second, unknown]}
        )
        assert refused.status_code == 400, refused.text
        assert unknown in refused.text, refused.text
        assert group not in str(_access_groups_of(gateway, first)), "a refused create left the group on a deployment"
        assert group not in str(_access_groups_of(gateway, second)), "a refused create left the group on a deployment"
        assert gateway.request("GET", f"/access_group/{group}/info").status_code == 404

        retried: Final = gateway.request("POST", "/access_group/new", {"access_group": group, "model_ids": [first]})
        assert retried.status_code == 200, retried.text
        scenario.cleanups.callback(gateway.request, "DELETE", f"/access_group/{group}/delete")
        assert retried.json()["models_updated"] == 1, retried.text
        assert _access_groups_of(gateway, first) == [group]
        assert group not in str(_access_groups_of(gateway, second)), "the retry tagged a deployment it was not given"
