import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import psycopg
import pytest
from integration._support.client import Scenario, eventually
from integration._support.database import read_rows, write_rows
from integration._support.roles import Person, assign, holder, person, unique, waiting_on

STORED: Final = 'SELECT litellm_params, status FROM "LiteLLM_GuardrailsTable" WHERE guardrail_id = %s'
CODE: Final = "def apply_guardrail(inputs, request_data, input_type):\n    return allow()"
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


def test_creating_inside_the_gateway_is_allowed_and_the_answer_hides_settings(scenario: Scenario) -> None:
    creator: Final = holder(scenario, "guardrail.create")
    status, body = _create(scenario, _local(), creator.key)
    assert status == 200, body
    assert body["litellm_params"]["blocked_words"] == "[hidden]"
    assert read_rows(STORED, (body["guardrail_id"],))[0]["litellm_params"]["blocked_words"][0]["keyword"] == "forbidden"


@pytest.mark.parametrize(
    "params",
    [
        {"guardrail": "bedrock", "mode": "pre_call", "guardrailIdentifier": "x", "guardrailVersion": "1"},
        {"guardrail": "custom_code", "mode": "pre_call", "custom_code": CODE},
        {"guardrail": "my_module.MyGuardrail", "mode": "pre_call"},
        _local(api_base=OUTSIDE),
        _local(blocked_words_file="/etc/passwd"),
        _local(categories=[{"category": "bias_gender", "action": "BLOCK", "category_file": "/etc/passwd"}]),
        _local(violation_message_template="os.environ/DATABASE_URL"),
    ],
    ids=["cloud", "code", "module", "address", "file", "category_file", "environment"],
)
def test_creating_anything_that_leaves_the_gateway_needs_a_proxy_admin(
    scenario: Scenario, params: dict[str, object]
) -> None:
    creator: Final = holder(scenario, "guardrail.create")
    status, body = _create(scenario, params, creator.key)
    assert status == 403, body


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


def test_deleting_and_testing_each_need_their_permission(scenario: Scenario) -> None:
    guardrail_id: Final = _existing(scenario)
    remover: Final = holder(scenario, "guardrail.delete")
    tester: Final = holder(scenario, "guardrail.test")
    code: Final = {"custom_code": CODE, "test_input": {"texts": ["hello"]}, "input_type": "request"}
    attempts: Final = tuple(
        scenario.gateway.request("POST", "/guardrails/test_custom_code", code, key=who.key) for who in (remover, tester)
    )
    assert attempts[0].status_code in (401, 403)
    assert attempts[1].status_code == 200, attempts[1].text
    assert attempts[1].json()["result"] == {"action": "allow"}
    deleted: Final = scenario.gateway.request("DELETE", f"/guardrails/{guardrail_id}", key=remover.key)
    assert (deleted.status_code, deleted.json()) == (200, {"message": f"Guardrail {guardrail_id} deleted successfully"})
    assert read_rows(STORED, (guardrail_id,)) == []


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


def test_a_reviewer_sees_the_address_and_decides_only_others_submissions(scenario: Scenario) -> None:
    team_id: Final = scenario.team()

    def member(*role_ids: str) -> Person:
        user_id: Final = scenario.member(team_id)
        for role_id in role_ids:
            assign(scenario.gateway, user_id, role_id)
        return Person(user_id, scenario.key(user_id=user_id, team_id=team_id))

    def in_person(who: Person) -> str:
        return scenario.key(user_id=who.user_id)

    secret: Final = uuid.uuid4().hex
    submitted: Final = _submit(scenario, team_id, member(), api_key=secret)
    reviewer: Final = holder(scenario, "guardrail.approve", "guardrail.read")
    path: Final = f"/guardrails/submissions/{submitted}"

    shown: Final = scenario.gateway.request("GET", path, key=reviewer.key)
    assert (shown.status_code, shown.json()["litellm_params"]["api_base"]) == (200, OUTSIDE), shown.text
    assert secret[:4] not in shown.text.replace(submitted, "")

    roles: Final = scenario.gateway.request("GET", f"/management/v1/users/{reviewer.user_id}/roles").json()["roles"]
    insider: Final = member(roles[0]["role_id"])
    own: Final = _submit(scenario, team_id, insider)
    assert (
        scenario.gateway.request("POST", f"/guardrails/submissions/{own}/approve", key=in_person(insider)).status_code
        == 403
    )

    assert scenario.gateway.request("POST", f"{path}/reject", key=reviewer.key).status_code == 200
    assert read_rows(STORED, (submitted,))[0]["status"] == "rejected"
    assert read_rows(STORED, (own,))[0]["status"] == "pending_review"


def test_one_reviewer_puts_a_submission_in_use_and_the_other_is_told(scenario: Scenario) -> None:
    team_id: Final = scenario.team()
    member_id: Final = scenario.member(team_id)
    submitted: Final = _submit(scenario, team_id, Person(member_id, scenario.key(user_id=member_id, team_id=team_id)))
    path: Final = f"/guardrails/submissions/{submitted}"
    reviewers: Final = tuple(holder(scenario, "guardrail.approve", "guardrail.read") for _ in range(2))

    def approve(reviewer: Person) -> int:
        return scenario.gateway.request("POST", f"{path}/approve", key=reviewer.key).status_code

    with ThreadPoolExecutor(2) as together, psycopg.connect(os.environ["DATABASE_URL"]) as holds_the_row:
        holds_the_row.execute(
            'SELECT 1 FROM "LiteLLM_GuardrailsTable" WHERE guardrail_id = %s FOR UPDATE', (submitted,)
        )
        answers: Final = tuple(together.submit(approve, reviewer) for reviewer in reviewers)
        eventually(lambda: waiting_on("LiteLLM_GuardrailsTable"), lambda count: count == 2)
        holds_the_row.rollback()
        assert sorted(answer.result() for answer in answers) == [200, 409]
    assert read_rows(STORED, (submitted,))[0]["status"] == "active"
    decided: Final = scenario.gateway.request("GET", path, key=reviewers[0].key)
    assert decided.json()["litellm_params"]["api_base"] == "[hidden]", decided.text
