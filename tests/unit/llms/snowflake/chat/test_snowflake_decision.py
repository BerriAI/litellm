import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

import litellm
from litellm import acompletion, completion
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.snowflake.chat.transformation import SnowflakeConfig

ACCOUNT_BASE = "https://fake-account.snowflakecomputing.com"
SYSTEMONE_URL = f"{ACCOUNT_BASE}/api/v2/aigateways/SNOWFLAKE/v1/systemone"
MODEL = "snowflake/snowflake-decision"
TICKET = "Help! My payouts have failed for 3 days."
QUESTIONS = {
    "is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
    "department": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {"billing": "Payments, invoicing, refunds", "technical": "Bugs, outages, integrations"},
    },
}
ANSWERS = {
    "is_urgent": {"type": "noul", "noul": 0.95},
    "department": {
        "type": "choice",
        "choice": "billing",
        "probabilities": {"billing": 0.88, "technical": 0.12},
        "confidence": 0.76,
    },
}


def _decision_response(body: dict | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        json=body
        if body is not None
        else {
            "model": "snowflake-decision",
            "answers": ANSWERS,
            "usage": {"prompt_tokens": 189, "completion_tokens": 2, "total_tokens": 191},
        },
        request=httpx.Request("POST", SYSTEMONE_URL),
    )


def _complete(**kwargs):
    with patch.object(HTTPHandler, "post", return_value=_decision_response()) as mock_post:
        response = completion(model=MODEL, api_key="pat/fake", api_base=ACCOUNT_BASE, **kwargs)
    return response, mock_post.call_args.kwargs


def _sent_body(call_kwargs: dict) -> dict:
    return call_kwargs["json"] if call_kwargs.get("json") is not None else json.loads(call_kwargs["data"])


@pytest.mark.parametrize("sync_mode", [True, False])
def test_decision_completion_posts_state_and_questions_to_systemone_and_returns_answers(sync_mode):
    messages = [{"role": "user", "content": TICKET}]
    if sync_mode:
        response, call_kwargs = _complete(messages=messages, questions=QUESTIONS)
    else:
        with patch.object(
            AsyncHTTPHandler, "post", new_callable=AsyncMock, return_value=_decision_response()
        ) as mock_post:
            response = asyncio.run(
                acompletion(
                    model=MODEL, messages=messages, questions=QUESTIONS, api_key="pat/fake", api_base=ACCOUNT_BASE
                )
            )
        call_kwargs = mock_post.call_args.kwargs

    assert call_kwargs["url"] == SYSTEMONE_URL
    assert _sent_body(call_kwargs) == {"model": "snowflake-decision", "state": TICKET, "questions": QUESTIONS}
    assert json.loads(response.choices[0].message.content) == ANSWERS
    assert response.choices[0].finish_reason == "stop"
    assert response.model == MODEL
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (
        189,
        2,
        191,
    )


def test_decision_state_param_wins_over_message_content_and_may_be_structured():
    state = {"ticket": TICKET, "plan": "enterprise"}
    _, call_kwargs = _complete(messages=[{"role": "user", "content": "ignored"}], state=state, questions=QUESTIONS)

    assert _sent_body(call_kwargs)["state"] == state


def test_decision_state_defaults_to_the_last_user_message_text():
    _, call_kwargs = _complete(
        messages=[
            {"role": "user", "content": "an earlier ticket"},
            {"role": "assistant", "content": "noted"},
            {"role": "user", "content": [{"type": "text", "text": TICKET}]},
        ],
        questions=QUESTIONS,
    )

    assert _sent_body(call_kwargs)["state"] == TICKET


@pytest.mark.parametrize("questions", [None, {}, "is it urgent?"])
def test_decision_without_a_questions_object_is_rejected_before_any_request(questions):
    kwargs = {} if questions is None else {"questions": questions}
    with patch.object(HTTPHandler, "post", return_value=_decision_response()) as mock_post:
        with pytest.raises(litellm.BadRequestError, match="questions"):
            completion(
                model=MODEL,
                messages=[{"role": "user", "content": TICKET}],
                api_key="pat/fake",
                api_base=ACCOUNT_BASE,
                **kwargs,
            )
    mock_post.assert_not_called()


def test_decision_without_any_state_is_rejected_before_any_request():
    with patch.object(HTTPHandler, "post", return_value=_decision_response()) as mock_post:
        with pytest.raises(litellm.BadRequestError, match="state"):
            completion(
                model=MODEL,
                messages=[{"role": "system", "content": "route tickets"}],
                questions=QUESTIONS,
                api_key="pat/fake",
                api_base=ACCOUNT_BASE,
            )
    mock_post.assert_not_called()


def test_decision_response_without_answers_raises_instead_of_returning_empty_content():
    with patch.object(HTTPHandler, "post", return_value=_decision_response({"model": "snowflake-decision"})):
        with pytest.raises(litellm.BadGatewayError, match="answers"):
            completion(
                model=MODEL,
                messages=[{"role": "user", "content": TICKET}],
                questions=QUESTIONS,
                api_key="pat/fake",
                api_base=ACCOUNT_BASE,
            )


def test_decision_response_without_model_or_usage_still_returns_answers_under_the_requested_model():
    with patch.object(HTTPHandler, "post", return_value=_decision_response({"answers": ANSWERS})):
        response = completion(
            model=MODEL,
            messages=[{"role": "user", "content": TICKET}],
            questions=QUESTIONS,
            api_key="pat/fake",
            api_base=ACCOUNT_BASE,
        )

    assert json.loads(response.choices[0].message.content) == ANSWERS
    assert response.model == MODEL


def test_decision_stream_request_is_sent_unstreamed_and_replayed_as_chunks():
    with patch.object(HTTPHandler, "post", return_value=_decision_response()) as mock_post:
        chunks = list(
            completion(
                model=MODEL,
                messages=[{"role": "user", "content": TICKET}],
                questions=QUESTIONS,
                stream=True,
                api_key="pat/fake",
                api_base=ACCOUNT_BASE,
            )
        )

    assert "stream" not in _sent_body(mock_post.call_args.kwargs)
    assert mock_post.call_args.kwargs.get("stream") in (None, False)
    streamed_content = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
    assert json.loads(streamed_content) == ANSWERS


@pytest.mark.parametrize(
    "api_base, expected_url",
    [
        (None, SYSTEMONE_URL),
        (ACCOUNT_BASE, SYSTEMONE_URL),
        (f"{ACCOUNT_BASE}/api/v2", SYSTEMONE_URL),
        (f"{ACCOUNT_BASE}/api/v2/cortex/v1/chat/completions", SYSTEMONE_URL),
        (f"{ACCOUNT_BASE}/api/v2/aigateways/MY_GATEWAY", f"{ACCOUNT_BASE}/api/v2/aigateways/MY_GATEWAY/v1/systemone"),
        (
            f"{ACCOUNT_BASE}/api/v2/aigateways/MY_GATEWAY/v1/",
            f"{ACCOUNT_BASE}/api/v2/aigateways/MY_GATEWAY/v1/systemone",
        ),
        (
            f"{ACCOUNT_BASE}/api/v2/aigateways/MY_GATEWAY/v1/systemone",
            f"{ACCOUNT_BASE}/api/v2/aigateways/MY_GATEWAY/v1/systemone",
        ),
    ],
)
def test_decision_url_targets_the_systemone_route_of_the_configured_gateway(api_base, expected_url):
    url = SnowflakeConfig().get_complete_url(
        api_base=api_base,
        api_key="pat/fake",
        model=MODEL,
        optional_params={"account_id": "fake-account"},
        litellm_params={},
    )

    assert url == expected_url


def test_gateway_api_base_keeps_cortex_routing_for_non_decision_models():
    url = SnowflakeConfig().get_complete_url(
        api_base=f"{ACCOUNT_BASE}/api/v2",
        api_key="pat/fake",
        model="snowflake/llama3.1-8b",
        optional_params={},
        litellm_params={},
    )

    assert url == f"{ACCOUNT_BASE}/api/v2/cortex/v1/chat/completions"


def test_decision_fast_variant_uses_the_same_route_and_keeps_its_model_name():
    with patch.object(HTTPHandler, "post", return_value=_decision_response()) as mock_post:
        response = completion(
            model="snowflake/snowflake-decision-fast",
            messages=[{"role": "user", "content": TICKET}],
            questions=QUESTIONS,
            api_key="pat/fake",
            api_base=ACCOUNT_BASE,
        )

    assert mock_post.call_args.kwargs["url"] == SYSTEMONE_URL
    assert _sent_body(mock_post.call_args.kwargs)["model"] == "snowflake-decision-fast"
    assert json.loads(response.choices[0].message.content) == ANSWERS


def test_decision_cost_is_computed_from_the_registered_per_token_price():
    response, _ = _complete(messages=[{"role": "user", "content": TICKET}], questions=QUESTIONS)
    model_info = litellm.get_model_info(MODEL)

    expected = 189 * model_info["input_cost_per_token"] + 2 * model_info["output_cost_per_token"]
    assert expected > 0
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)
