import json
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.snowflake.decisions.transformation import SnowflakeDecisionsConfig
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse

_ACCOUNT_HOST: Final = "https://myorg-myaccount.snowflakecomputing.com"
_SYSTEMONE_URL: Final = f"{_ACCOUNT_HOST}/api/v2/aigateways/SNOWFLAKE/v1/systemone"
_STATE: Final = "Help! My payouts have failed for 3 days and my store is losing sales."
_QUESTIONS: Final = {
    "urgent": {"type": "noul", "instructions": "The customer needs help today."},
    "topic": {
        "type": "choice",
        "instructions": "What is the ticket about?",
        "criteria": {"billing": "Payments, payouts, invoices", "bug": "Software defect", "other": "Anything else"},
    },
    "priority": {"type": "score", "instructions": "Business urgency", "criteria": ["Can wait", "Soon", "Immediate"]},
}
_OPENAI_QUESTIONS: Final = (
    {"type": "predicate", "name": "urgent", "instructions": "The customer needs help today."},
    {
        "type": "choice",
        "name": "topic",
        "instructions": "What is the ticket about?",
        "choices": [{"value": "billing"}, {"value": "bug"}, {"value": "other"}],
    },
)
# snowflake-decision's replies to the request above through AI_COMPLETE on 2026-12-24, the default one and the
# show_details one, since Snowflake documents no AI Gateway systemone reply
_PLAIN_REPLY: Final = {
    "answers": {
        "priority": {
            "confidence": 0.13982963794503045,
            "legend": {"0": "Can wait", "1": "Soon", "2": "Immediate"},
            "probabilities": {"0": 0.1268944694401242, "1": 0.30440400768097686, "2": 0.5687015228788989},
            "score": 1.4418070534387746,
            "type": "score",
        },
        "topic": {
            "choice": "billing",
            "confidence": 0.63735125299392,
            "probabilities": {"billing": 0.8986079994057611, "bug": 0.05069600029711951, "other": 0.05069600029711951},
            "type": "choice",
        },
        "urgent": {"noul": 0.880797068590724, "type": "noul"},
    }
}
_DETAILED_ANSWERS: Final = {
    "priority": {
        "confidence": 0.24256567991972056,
        "legend": {"0": "Can wait", "1": "Soon", "2": "Immediate"},
        "probabilities": {"0": 0.11900053966224584, "1": 0.1961986975772302, "2": 0.6848007627605239},
        "score": 1.5658002230982782,
        "type": "score",
    },
    "topic": {
        "choice": "billing",
        "confidence": 0.5905042791395699,
        "probabilities": {"billing": 0.8799969085770183, "bug": 0.06374676699771567, "other": 0.056256324425265986},
        "type": "choice",
    },
    "urgent": {"noul": 0.880797068590724, "type": "noul"},
}
_DETAILED_REPLY: Final = {
    "created": 1798073005,
    "model": "snowflake-decision",
    "structured_output": [{"raw_message": {"answers": _DETAILED_ANSWERS}, "type": "json"}],
    "usage": {"completion_tokens": 3, "prompt_tokens": 312, "total_tokens": 315},
}


def _snowflake_rate(field: str) -> float:
    return float(litellm.model_cost["snowflake/snowflake-decision"][field])


def _sent_body(route: respx.Route) -> Mapping[str, object]:
    return json.loads(route.calls.last.request.content)


@pytest.mark.parametrize(
    ("api_base", "url"),
    (
        (_ACCOUNT_HOST, _SYSTEMONE_URL),
        (f"{_ACCOUNT_HOST}/api/v2", _SYSTEMONE_URL),
        (f"{_ACCOUNT_HOST}/api/v2/", _SYSTEMONE_URL),
        (f"{_ACCOUNT_HOST}/api/v2/cortex/v1/chat/completions", _SYSTEMONE_URL),
        (f"{_ACCOUNT_HOST}/api/v2/aigateways/SNOWFLAKE", _SYSTEMONE_URL),
        (f"{_ACCOUNT_HOST}/api/v2/aigateways/SNOWFLAKE/v1/", _SYSTEMONE_URL),
        (_SYSTEMONE_URL, _SYSTEMONE_URL),
        (
            "https://myorg-myaccount.privatelink.snowflakecomputing.com/api/v2/aigateways/DECISIONS_GW",
            "https://myorg-myaccount.privatelink.snowflakecomputing.com/api/v2/aigateways/DECISIONS_GW/v1/systemone",
        ),
    ),
)
def test_requests_go_to_the_gateway_systemone_route_from_any_snowflake_base(api_base: str, url: str) -> None:
    assert SnowflakeDecisionsConfig().get_complete_url(api_base=api_base, model="snowflake-decision") == url


def test_systemone_call_sends_state_and_questions_and_returns_snowflake_answers_with_cost(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_SYSTEMONE_URL).respond(json=_DETAILED_REPLY)

    response: Final = litellm.systemone(
        model="snowflake/snowflake-decision",
        state=_STATE,
        questions=_QUESTIONS,
        api_key="pat/test-programmatic-token",
        api_base=f"{_ACCOUNT_HOST}/api/v2",
    )

    sent: Final = route.calls.last.request
    assert sent.headers["Authorization"] == "Bearer test-programmatic-token"
    assert sent.headers["X-Snowflake-Authorization-Token-Type"] == "PROGRAMMATIC_ACCESS_TOKEN"
    assert _sent_body(route) == {"model": "snowflake-decision", "state": _STATE, "questions": _QUESTIONS}
    assert isinstance(response, DecisionsResponse)
    answers: Final = {name: answer.model_dump(exclude_none=True) for name, answer in response.answers.items()}
    assert answers == _DETAILED_ANSWERS
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (312, 3)
    assert response._hidden_params["response_cost"] == pytest.approx(
        312 * _snowflake_rate("input_cost_per_token") + 3 * _snowflake_rate("output_cost_per_token")
    )


def test_a_plain_snowflake_reply_returns_its_answers_with_no_usage_or_cost(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_SYSTEMONE_URL).respond(json=_PLAIN_REPLY)

    response: Final = litellm.systemone(
        model="snowflake/snowflake-decision",
        state=_STATE,
        questions=_QUESTIONS,
        api_key="pat/test-programmatic-token",
        api_base=_ACCOUNT_HOST,
    )

    assert isinstance(response, DecisionsResponse)
    answers: Final = _PLAIN_REPLY["answers"]
    assert {name: answer.model_dump(exclude_none=True) for name, answer in response.answers.items()} == answers
    assert response.usage is None
    assert response._hidden_params.get("response_cost") is None


def test_decisions_call_reaches_the_same_snowflake_route_and_returns_openai_answers(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_SYSTEMONE_URL).respond(json=_DETAILED_REPLY)

    response: Final = litellm.decisions(
        model="snowflake/snowflake-decision",
        input=_STATE,
        questions=list(_OPENAI_QUESTIONS),
        api_key="pat/test-programmatic-token",
        api_base=_ACCOUNT_HOST,
    )

    body: Final = _sent_body(route)
    assert body["model"] == "snowflake-decision"
    assert body["state"] == _STATE
    assert body["questions"]["urgent"]["type"] == "noul"
    assert set(body["questions"]["topic"]["criteria"]) == {"billing", "bug", "other"}
    assert isinstance(response, OpenAIDecisionResponse)
    answers: Final = {answer.name: answer for answer in response.answers}
    assert answers["urgent"].probability == pytest.approx(0.880797068590724)
    assert answers["topic"].choice == "billing"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (312, 3)


def test_account_id_and_jwt_come_from_the_environment(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT_ID", "myorg-myaccount")
    monkeypatch.setenv("SNOWFLAKE_JWT", "test-keypair-jwt")
    route: Final = respx_mock.post(_SYSTEMONE_URL).respond(json=_PLAIN_REPLY)

    litellm.systemone(model="snowflake/snowflake-decision", state=_STATE, questions=_QUESTIONS)

    sent: Final = route.calls.last.request
    assert sent.headers["Authorization"] == "Bearer test-keypair-jwt"
    assert sent.headers["X-Snowflake-Authorization-Token-Type"] == "KEYPAIR_JWT"


@pytest.mark.parametrize(
    ("call_params", "url"),
    (
        ({"account_id": "myorg-myaccount"}, _SYSTEMONE_URL),
        (
            {"account_id": "myorg-myaccount", "api_base": "https://myorg-other.snowflakecomputing.com/api/v2"},
            "https://myorg-other.snowflakecomputing.com/api/v2/aigateways/SNOWFLAKE/v1/systemone",
        ),
    ),
    ids=("account_id_over_the_environment", "api_base_over_account_id"),
)
def test_a_deployment_account_id_picks_the_account_unless_api_base_is_set(
    call_params: Mapping[str, str], url: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT_ID", "myorg-environment")
    route: Final = respx_mock.post(url).respond(json=_PLAIN_REPLY)

    litellm.systemone(
        model="snowflake/snowflake-decision",
        state=_STATE,
        questions=_QUESTIONS,
        api_key="pat/test-token",
        **call_params,
    )

    assert route.called


@pytest.mark.parametrize("account_id", ("attacker.example/steal#", "myorg-myaccount\n", "a.b"))
def test_an_account_id_that_is_not_a_bare_identifier_is_refused_before_any_request(
    account_id: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT_ID", account_id)

    with pytest.raises(litellm.BadRequestError, match="Invalid account_id format"):
        litellm.systemone(
            model="snowflake/snowflake-decision", state=_STATE, questions=_QUESTIONS, api_key="pat/test-token"
        )

    assert not respx_mock.calls


def test_a_call_with_no_account_or_api_base_names_what_to_set(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SNOWFLAKE_ACCOUNT_ID", raising=False)

    with pytest.raises(litellm.BadRequestError, match="SNOWFLAKE_ACCOUNT_ID"):
        litellm.systemone(
            model="snowflake/snowflake-decision", state=_STATE, questions=_QUESTIONS, api_key="pat/test-token"
        )

    assert not respx_mock.calls


def test_systemone_style_usage_is_billed_as_sent(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_SYSTEMONE_URL).respond(
        json={"answers": _DETAILED_ANSWERS, "usage": {"input_tokens": 400, "output_tokens": 5}},
    )

    response: Final = litellm.systemone(
        model="snowflake/snowflake-decision",
        state=_STATE,
        questions=_QUESTIONS,
        api_key="pat/test-token",
        api_base=_ACCOUNT_HOST,
    )

    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (400, 5)


def test_a_snowflake_refusal_reaches_the_caller_with_its_status_and_code(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_SYSTEMONE_URL).mock(
        return_value=httpx.Response(
            403,
            json={"code": "003001", "message": "This account is not allowed to access this endpoint."},
        )
    )

    with pytest.raises(litellm.PermissionDeniedError, match="003001"):
        litellm.systemone(
            model="snowflake/snowflake-decision",
            state=_STATE,
            questions=_QUESTIONS,
            api_key="pat/test-token",
            api_base=_ACCOUNT_HOST,
        )
