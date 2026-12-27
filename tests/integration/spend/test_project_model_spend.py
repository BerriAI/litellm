import uuid
from typing import Final

import pytest
from integration._support.client import Gateway, eventually, object_value
from pydantic import JsonValue


def _billed_chat(gateway: Gateway, model: str, key: str, text: str) -> float:
    response: Final = gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": text}]},
        key=key,
    )
    assert response.status_code == 200, response.text
    return float(response.headers["x-litellm-response-cost"])


def test_project_info_reports_spend_per_model_for_the_projects_keys(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        cheap: Final = f"openai/cheap-{uuid.uuid4().hex}"
        costly: Final = f"openai/costly-{uuid.uuid4().hex}"
        cheap_route: Final = scenario.model(model=cheap, input_cost_per_token=0.001, output_cost_per_token=0.002)
        costly_route: Final = scenario.model(model=costly, input_cost_per_token=0.01, output_cost_per_token=0.02)
        team: Final = scenario.team()
        project: Final = scenario.project(team)
        project_key: Final = scenario.key(team_id=team, project_id=project)
        key_outside_project: Final = scenario.key(team_id=team)

        cheap_spend: Final = _billed_chat(gateway, cheap_route, project_key, "first") + _billed_chat(
            gateway, cheap_route, project_key, "second"
        )
        costly_spend: Final = _billed_chat(gateway, costly_route, project_key, "third")
        assert _billed_chat(gateway, cheap_route, key_outside_project, "outside the project") > 0

        def model_spend() -> dict[str, JsonValue]:
            return object_value(gateway.get("/project/info", {"project_id": project})["model_spend"])

        expected: Final = {cheap: cheap_spend, costly: costly_spend}
        reported: Final = eventually(
            model_spend, lambda spend: spend == pytest.approx(expected), seconds=70, return_last_on_timeout=True
        )
        assert reported == pytest.approx(expected)
