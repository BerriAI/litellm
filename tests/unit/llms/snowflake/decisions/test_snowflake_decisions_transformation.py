import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest
import respx

import litellm
from litellm.llms.snowflake.decisions.transformation import SnowflakeDecisionsConfig
from litellm.types.decisions import DecisionsResponse

_ACCOUNT_BASE: Final = "https://myorg-myaccount.snowflakecomputing.com/api/v2"
_SYSTEMONE_URL: Final = f"{_ACCOUNT_BASE}/aigateways/SNOWFLAKE/v1/systemone"
_CUSTOM_GATEWAY_URL: Final = f"{_ACCOUNT_BASE}/aigateways/MY_GATEWAY/v1/systemone"
_STATE: Final = "I was charged twice for one order and I need the duplicate back today."
_QUESTIONS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "topic": {
            "type": "choice",
            "instructions": "Primary topic",
            "criteria": {"billing": "Charges, invoices", "shipping": "Delivery, tracking"},
        },
        "priority": {
            "type": "score",
            "instructions": "Business urgency",
            "criteria": ["Can wait", "Soon", "Immediate"],
        },
        "actionable": {"type": "noul", "instructions": "The customer asks for a specific action"},
    }
)
_RESPONSE: Final[Mapping[str, object]] = MappingProxyType(
    {
        "model": "snowflake-decision",
        "answers": {
            "topic": {
                "type": "choice",
                "choice": "billing",
                "confidence": 0.81,
                "probabilities": {"billing": 0.96, "shipping": 0.04},
            },
            "priority": {
                "type": "score",
                "score": 1.72,
                "confidence": 0.41,
                "legend": {"0": "Can wait", "1": "Soon", "2": "Immediate"},
                "probabilities": {"0": 0.05, "1": 0.18, "2": 0.77},
            },
            "actionable": {"type": "noul", "noul": 0.93},
        },
        "usage": {"prompt_tokens": 189, "completion_tokens": 2, "total_tokens": 191},
    }
)


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    for name in ("SNOWFLAKE_JWT", "SNOWFLAKE_API_KEY", "SNOWFLAKE_API_BASE", "SNOWFLAKE_ACCOUNT_ID"):
        monkeypatch.delenv(name, raising=False)
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.parametrize(
    ("api_base", "url"),
    (
        (_ACCOUNT_BASE, _SYSTEMONE_URL),
        (f"{_ACCOUNT_BASE}/", _SYSTEMONE_URL),
        ("https://myorg-myaccount.snowflakecomputing.com", _SYSTEMONE_URL),
        (f"{_ACCOUNT_BASE}/aigateways/MY_GATEWAY", _CUSTOM_GATEWAY_URL),
        (f"{_ACCOUNT_BASE}/aigateways/MY_GATEWAY/v1", _CUSTOM_GATEWAY_URL),
        (_CUSTOM_GATEWAY_URL, _CUSTOM_GATEWAY_URL),
    ),
    ids=("account", "trailing_slash", "host_only", "named_gateway", "named_gateway_v1", "full_url"),
)
def test_requests_go_to_the_systemone_route_of_the_default_or_named_ai_gateway(api_base: str, url: str) -> None:
    assert SnowflakeDecisionsConfig().get_complete_url(api_base=api_base, model="snowflake-decision") == url


@pytest.mark.parametrize(
    ("environment", "api_base"),
    (
        ({"SNOWFLAKE_ACCOUNT_ID": "myorg-myaccount"}, _ACCOUNT_BASE),
        (
            {"SNOWFLAKE_ACCOUNT_ID": "myorg-myaccount", "SNOWFLAKE_API_BASE": "https://other.example/api/v2"},
            "https://other.example/api/v2",
        ),
        ({"SNOWFLAKE_ACCOUNT_ID": "evil.example/path"}, None),
        ({}, None),
    ),
    ids=("account_id", "api_base_wins", "malformed_account_id", "unset"),
)
def test_api_base_comes_from_snowflake_api_base_then_a_well_formed_account_id(
    environment: Mapping[str, str], api_base: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert SnowflakeDecisionsConfig().resolve_api_base(None) == api_base


@pytest.mark.parametrize(
    ("api_key", "token_type"),
    (("keypair-token", "KEYPAIR_JWT"), ("pat/programmatic-token", "PROGRAMMATIC_ACCESS_TOKEN")),
    ids=("jwt", "pat"),
)
def test_a_pat_prefixed_key_is_sent_bare_with_the_programmatic_access_token_type(api_key: str, token_type: str) -> None:
    headers: Final = SnowflakeDecisionsConfig().validate_environment(
        headers={"x-trace": "abc", "authorization": "caller"},
        model="snowflake-decision",
        api_key=api_key,
        litellm_params={},
    )

    assert headers == {
        "x-trace": "abc",
        "Authorization": f"Bearer {api_key.removeprefix('pat/')}",
        "X-Snowflake-Authorization-Token-Type": token_type,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", (True, False), ids=("asystemone", "systemone"))
async def test_systemone_sends_snowflake_the_request_unchanged_and_parses_its_answers(
    use_async: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT_ID", "myorg-myaccount")
    monkeypatch.setenv("SNOWFLAKE_JWT", "pat/environment-token")
    route: Final = respx_mock.post(_SYSTEMONE_URL).respond(json=dict(_RESPONSE))
    kwargs: Final[Mapping[str, object]] = MappingProxyType(
        {"model": "snowflake/snowflake-decision", "state": {"ticket": _STATE}, "questions": _QUESTIONS}
    )

    response: Final = await litellm.asystemone(**kwargs) if use_async else litellm.systemone(**kwargs)

    request: Final = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer environment-token"
    assert request.headers["X-Snowflake-Authorization-Token-Type"] == "PROGRAMMATIC_ACCESS_TOKEN"
    assert json.loads(request.content) == {
        "model": "snowflake-decision",
        "state": {"ticket": _STATE},
        "questions": _QUESTIONS,
    }
    assert isinstance(response, DecisionsResponse)
    answers: Final = {name: answer.model_dump(mode="json") for name, answer in response.answers.items()}
    assert answers == _RESPONSE["answers"]


@pytest.mark.asyncio
async def test_systemone_books_snowflake_spend_from_prompt_tokens_at_the_mapped_price(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_SYSTEMONE_URL).respond(json=dict(_RESPONSE))

    response: Final = await litellm.asystemone(
        model="snowflake/snowflake-decision",
        state=_STATE,
        questions=_QUESTIONS,
        api_base=_ACCOUNT_BASE,
        api_key="caller-key",
    )

    assert response._hidden_params["response_cost"] == pytest.approx(189 * 4.2e-08)
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (189, 2)


@pytest.mark.asyncio
async def test_decisions_answers_openai_style_questions_through_the_snowflake_gateway(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_CUSTOM_GATEWAY_URL).respond(
        json={
            "model": "snowflake-decision",
            "answers": {"refund": {"type": "noul", "noul": 0.93}},
            "usage": {"prompt_tokens": 40, "completion_tokens": 1, "total_tokens": 41},
        }
    )

    response: Final = await litellm.adecisions(
        model="snowflake/snowflake-decision",
        input=_STATE,
        questions=[{"type": "predicate", "name": "refund", "instructions": "The customer wants a refund"}],
        api_base=f"{_ACCOUNT_BASE}/aigateways/MY_GATEWAY",
        api_key="caller-key",
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "snowflake-decision",
        "state": _STATE,
        "questions": {"refund": {"type": "noul", "instructions": "The customer wants a refund"}},
    }
    assert [answer.model_dump(mode="json", exclude_none=True) for answer in response.answers] == [
        {"type": "predicate", "name": "refund", "probability": 0.93}
    ]
