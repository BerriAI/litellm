import uuid
from typing import Final

from tests.integration._support.client import Gateway, object_value, string_value


def test_team_new_accepts_concrete_model_from_org_access_group_and_rejects_outside_models(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        group: Final = f"group-{uuid.uuid4().hex[:8]}"
        other_group: Final = f"other-group-{uuid.uuid4().hex[:8]}"
        allowed_model: Final = scenario.model(model_info={"access_groups": [group]})
        outside_model: Final = scenario.model(model_info={"access_groups": [other_group]})
        org_id: Final = scenario.organization(models=[group])

        created: Final = gateway.request(
            "POST",
            "/team/new",
            {"team_alias": f"team-{uuid.uuid4().hex[:8]}", "organization_id": org_id, "models": [allowed_model]},
        )
        assert created.status_code == 200, created.text
        created_body: Final = object_value(created.json())
        team_id: Final = string_value(created_body["team_id"])
        scenario.cleanups.callback(scenario.delete_team, team_id)
        assert created_body["models"] == [allowed_model], created_body

        key: Final = scenario.key(team_id=team_id)
        chat: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": allowed_model, "messages": [{"role": "user", "content": "hello"}]},
            key=key,
        )
        assert chat.status_code == 200, chat.text

        rejected_outside: Final = gateway.request(
            "POST",
            "/team/new",
            {"team_alias": f"team-out-{uuid.uuid4().hex[:8]}", "organization_id": org_id, "models": [outside_model]},
        )
        assert rejected_outside.status_code == 400, rejected_outside.text
        assert outside_model in rejected_outside.text, rejected_outside.text

        rejected_other_group: Final = gateway.request(
            "POST",
            "/team/new",
            {"team_alias": f"team-grp-{uuid.uuid4().hex[:8]}", "organization_id": org_id, "models": [other_group]},
        )
        assert rejected_other_group.status_code == 400, rejected_other_group.text

        rejected_all_proxy: Final = gateway.request(
            "POST",
            "/team/new",
            {
                "team_alias": f"team-all-{uuid.uuid4().hex[:8]}",
                "organization_id": org_id,
                "models": ["all-proxy-models"],
            },
        )
        assert rejected_all_proxy.status_code == 400, rejected_all_proxy.text


def test_team_update_and_patch_accept_concrete_model_from_org_access_group(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        group: Final = f"group-{uuid.uuid4().hex[:8]}"
        other_group: Final = f"other-group-{uuid.uuid4().hex[:8]}"
        allowed_model: Final = scenario.model(model_info={"access_groups": [group]})
        outside_model: Final = scenario.model(model_info={"access_groups": [other_group]})
        org_id: Final = scenario.organization(models=[group])
        team_id: Final = scenario.team(organization_id=org_id, models=[group])

        updated: Final = gateway.request("POST", "/team/update", {"team_id": team_id, "models": [allowed_model]})
        assert updated.status_code == 200, updated.text
        updated_data: Final = object_value(object_value(updated.json())["data"])
        assert updated_data["models"] == [allowed_model], updated_data

        rejected_update: Final = gateway.request(
            "POST", "/team/update", {"team_id": team_id, "models": [outside_model]}
        )
        assert rejected_update.status_code == 400, rejected_update.text
        assert outside_model in rejected_update.text, rejected_update.text

        patched_to_group: Final = gateway.request("PATCH", f"/team/{team_id}", {"models": [group]})
        assert patched_to_group.status_code == 200, patched_to_group.text
        assert object_value(patched_to_group.json())["models"] == [group], patched_to_group.text

        patched_to_model: Final = gateway.request("PATCH", f"/team/{team_id}", {"models": [allowed_model]})
        assert patched_to_model.status_code == 200, patched_to_model.text
        assert object_value(patched_to_model.json())["models"] == [allowed_model], patched_to_model.text

        rejected_patch: Final = gateway.request("PATCH", f"/team/{team_id}", {"models": [outside_model]})
        assert rejected_patch.status_code == 400, rejected_patch.text
