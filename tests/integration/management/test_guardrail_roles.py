import uuid
from typing import Final

import pytest
from integration._support.client import Scenario
from integration._support.database import write_rows
from integration._support.roles import Person, holder, person, unique

OUTSIDE: Final = "https://1.1.1.1/check"


def _local(**params: object) -> dict[str, object]:
    blocked: Final = [{"keyword": "forbidden", "action": "BLOCK"}]
    return {"guardrail": "litellm_content_filter", "mode": "pre_call", "blocked_words": blocked, **params}


def _create(scenario: Scenario, params: dict[str, object], key: str | None = None) -> tuple[int, dict[str, object]]:
    response: Final = scenario.gateway.request(
        "POST", "/guardrails", {"guardrail": {"guardrail_name": unique("guard"), "litellm_params": params}}, key=key
    )
    if response.status_code == 200:
        scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/guardrails/{response.json()['guardrail_id']}")
    return response.status_code, response.json()


def _existing(scenario: Scenario, **params: object) -> str:
    status, body = _create(scenario, _local(**params))
    assert status == 200, body
    return body["guardrail_id"]


def test_a_reader_sees_every_guardrail_without_its_settings(scenario: Scenario) -> None:
    secret: Final = uuid.uuid4().hex
    guardrail_id: Final = _existing(scenario, violation_message_template=secret)
    reader: Final = holder(scenario, "guardrail.read")
    path: Final = f"/guardrails/{guardrail_id}/info"
    assert scenario.gateway.request("GET", path, key=person(scenario).key).status_code in (401, 403)
    shown: Final = scenario.gateway.request("GET", path, key=reader.key)
    assert (shown.status_code, shown.json()["litellm_params"]["guardrail"]) == (200, "litellm_content_filter")
    assert secret not in shown.text and "forbidden" not in shown.text
    assert scenario.gateway.request("DELETE", f"/guardrails/{guardrail_id}", key=reader.key).status_code in (401, 403)


def test_another_teams_malformed_guardrail_never_breaks_the_list(scenario: Scenario) -> None:
    team_id: Final = scenario.team()
    member_id: Final = scenario.member(team_id)
    member: Final = Person(member_id, scenario.key(user_id=member_id, team_id=team_id))
    malformed: Final = _submit(scenario, team_id, member, default_on="maybe")
    approved: Final = scenario.gateway.request("POST", f"/guardrails/submissions/{malformed}/approve")
    assert approved.status_code == 200, approved.text
    reader: Final = holder(scenario, "guardrail.read")
    plain, full = (
        scenario.gateway.request("GET", "/v2/guardrails/list", key=key) for key in (person(scenario).key, reader.key)
    )
    assert (plain.status_code, malformed in plain.text) == (200, False), plain.text
    assert (full.status_code, malformed in full.text) == (200, True), full.text
    assert scenario.gateway.request("GET", f"/guardrails/{malformed}/info", key=reader.key).status_code == 200


def test_a_reader_sees_who_submitted_a_guardrail_but_not_their_email(scenario: Scenario) -> None:
    team_id: Final = scenario.team()
    member_id: Final = scenario.member(team_id)
    submitted: Final = _submit(scenario, team_id, Person(member_id, scenario.key(user_id=member_id, team_id=team_id)))
    email: Final = f"{unique()}@example.com"
    write_rows(
        """UPDATE "LiteLLM_GuardrailsTable"
        SET guardrail_info = jsonb_set(guardrail_info, '{submitted_by_email}', to_jsonb(%s::text))
        WHERE guardrail_id = %s""",
        (email, submitted),
    )
    path: Final = f"/guardrails/submissions/{submitted}"
    reader: Final = holder(scenario, "guardrail.read")
    assert email in scenario.gateway.request("GET", path).text
    shown: Final = scenario.gateway.request("GET", path, key=reader.key)
    assert (shown.status_code, shown.json()["submitted_by_user_id"]) == (200, member_id), shown.text
    assert email not in shown.text

    def found(search: str) -> list[str]:
        page: Final = scenario.gateway.request(
            "GET", "/guardrails/submissions", params={"search": search}, key=reader.key
        )
        return [item["guardrail_id"] for item in page.json()["submissions"]]

    assert (found(shown.json()["guardrail_name"]), found(email)) == ([submitted], [])


@pytest.mark.parametrize("path", ["/guardrails/apply_guardrail", "/apply_guardrail"])
def test_a_tester_runs_a_guardrail(scenario: Scenario, path: str) -> None:
    status, created = _create(scenario, _local())
    assert status == 200, created
    body: Final = {"guardrail_name": created["guardrail_name"], "text": "hello"}
    tester: Final = holder(scenario, "guardrail.test")
    assert scenario.gateway.request("POST", path, body, key=holder(scenario, "guardrail.read").key).status_code in (
        401,
        403,
    )
    ran: Final = scenario.gateway.request("POST", path, body, key=tester.key)
    assert (ran.status_code, ran.json().get("response_text")) == (200, "hello"), ran.text


def _submit(scenario: Scenario, team_id: str, who: Person, **params: object) -> str:
    response: Final = scenario.gateway.request(
        "POST",
        "/guardrails/register",
        {
            "guardrail_name": unique("guard"),
            "litellm_params": {"guardrail": "generic_guardrail_api", "mode": "pre_call", "api_base": OUTSIDE, **params},
        },
        key=who.key,
    )
    assert response.status_code == 200, response.text
    guardrail_id: Final = response.json()["guardrail_id"]
    scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"/guardrails/{guardrail_id}")
    return guardrail_id
