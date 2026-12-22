import base64
import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final, Literal

import httpx
import pytest
import respx

import litellm
from litellm.decisions.call import DecisionsCall
from litellm.decisions.main import _prepare_decisions_call
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.bivia.decisions.transformation import BiviaDecisionsConfig
from litellm.systemone.main import _prepare_systemone_call
from litellm.types.decisions import (
    DecisionsBase64Image,
    DecisionsIRChoiceOption,
    DecisionsIRChoiceQuestion,
    DecisionsIRPredicateAnswer,
    DecisionsIRPredicateQuestion,
    DecisionsIRRefusal,
    DecisionsIRRequest,
    DecisionsIRScoreAnswer,
    DecisionsIRScoreLevel,
    DecisionsIRScoreQuestion,
    DecisionsIRState,
    DecisionsJSON,
    DecisionsResponse,
    OpenAIDecisionResponse,
)

pytestmark = pytest.mark.usefixtures("python_decisions")


@pytest.mark.parametrize(
    ("environment", "connection"),
    (
        ({}, ("https://api.articul8.ai/bivia", None)),
        (
            {"BIVIA_API_BASE": "https://bivia.internal.example", "A8_API_KEY": "a8-secret"},
            ("https://bivia.internal.example", "a8-secret"),
        ),
        (
            {"BIVIA_API_KEY": "bivia-fallback-secret"},
            ("https://api.articul8.ai/bivia", "bivia-fallback-secret"),
        ),
    ),
    ids=("public_api_without_a_key", "a8_api_key_primary", "bivia_api_key_fallback"),
)
def test_connection_comes_from_the_environment_before_the_public_api(
    environment: Mapping[str, str],
    connection: tuple[str, str | None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BIVIA_API_BASE", raising=False)
    monkeypatch.delenv("A8_API_KEY", raising=False)
    monkeypatch.delenv("BIVIA_API_KEY", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert BiviaDecisionsConfig().resolve_connection(None, None) == connection


@pytest.mark.parametrize(
    "api_base",
    (
        "https://api.articul8.ai/bivia",
        "https://api.articul8.ai/bivia/",
        "https://api.articul8.ai/bivia/v1",
        "https://api.articul8.ai/bivia/v1/",
    ),
)
def test_requests_go_to_v1_systemone_whether_or_not_the_base_ends_in_v1(api_base: str) -> None:
    assert (
        BiviaDecisionsConfig().get_complete_url(api_base=api_base, model="dec-1")
        == "https://api.articul8.ai/bivia/v1/systemone"
    )


def test_transform_request_maps_score_levels_and_media_refs() -> None:
    request: Final = DecisionsIRRequest(
        input=DecisionsIRState(
            state="I was double-charged and support never replied.",
            images=(
                "https://example.com/receipt.png",
                "data:image/jpeg;base64,abc123",
                DecisionsBase64Image(content_type="image/png", base64="xyz789"),
            ),
        ),
        audio=("https://example.com/call.wav",),
        questions=(
            DecisionsIRPredicateQuestion(name="urgent", instructions="Is this urgent?"),
            DecisionsIRChoiceQuestion(
                name="team",
                instructions="Which team?",
                choices=(
                    DecisionsIRChoiceOption(value="billing", description="Billing disputes"),
                    DecisionsIRChoiceOption(value="tech", description="Product defects"),
                ),
            ),
            DecisionsIRScoreQuestion(
                name="risk",
                instructions="Churn risk",
                levels=(
                    DecisionsIRScoreLevel(label="low", description=None),
                    DecisionsIRScoreLevel(label="high", description=None),
                ),
            ),
        ),
    )

    body: Final = BiviaDecisionsConfig().transform_decisions_request(
        model="dec-1",
        request=request,
        custom_llm_provider="bivia",
    )
    assert isinstance(body, Mapping)
    assert body["model"] == "dec-1"
    assert body["images"] == [
        {"url": "https://example.com/receipt.png"},
        {"b64": "abc123", "mime": "image/jpeg"},
        {"b64": "xyz789", "mime": "image/png"},
    ]
    assert body["audio"] == [{"url": "https://example.com/call.wav"}]

    questions: Final = body["questions"]
    assert isinstance(questions, Mapping)
    score_q: Final = questions["risk"]
    assert isinstance(score_q, Mapping)
    assert score_q["levels"] == ["low", "high"]
    assert "criteria" not in score_q


def test_transform_response_parses_bivia_answers_and_abstention() -> None:
    request: Final = DecisionsIRRequest(
        input=DecisionsIRState(state="Double charged."),
        questions=(
            DecisionsIRPredicateQuestion(name="urgent", instructions="Is this urgent?"),
            DecisionsIRChoiceQuestion(
                name="team",
                instructions="Which team?",
                choices=(
                    DecisionsIRChoiceOption(value="billing", description="Billing"),
                    DecisionsIRChoiceOption(value="tech", description="Tech"),
                ),
            ),
            DecisionsIRScoreQuestion(
                name="risk",
                instructions="Churn risk",
                levels=(
                    DecisionsIRScoreLevel(label="low", description=None),
                    DecisionsIRScoreLevel(label="high", description=None),
                ),
            ),
        ),
    )

    payload: Final = {
        "model": "dec-1",
        "model_version": "0.2.0",
        "answers": {
            "urgent": {
                "type": "noul",
                "noul": 0.91,
                "probability": 0.91,
                "confidence": 0.91,
                "abstain": False,
                "abstain_reason": None,
                "abstained": False,
            },
            "team": {
                "type": "choice",
                "choice": None,
                "confidence": None,
                "probabilities": {"billing": 0.51, "tech": 0.49},
                "abstain": True,
                "abstain_reason": "low_confidence",
                "abstained": True,
            },
            "risk": {
                "type": "score",
                "score": 0.85,
                "confidence": 0.85,
                "legend": {"0": "low", "1": "high"},
                "probabilities": {"0": 0.15, "1": 0.85},
                "abstain": False,
                "abstain_reason": None,
                "abstained": False,
            },
        },
        "usage": {
            "questions": 3,
            "context_tokens": 12,
            "input_tokens": 48,
            "output_tokens": 0,
            "billable_tokens": 1000,
        },
    }

    raw_response: Final = httpx.Response(
        status_code=200,
        content=json.dumps(payload).encode(),
        request=httpx.Request("POST", "https://api.articul8.ai/bivia/v1/systemone"),
    )

    parsed: Final = BiviaDecisionsConfig().transform_decisions_response(
        model="dec-1",
        custom_llm_provider="bivia",
        raw_response=raw_response,
        request=request,
    )

    assert parsed.model == "dec-1"
    assert isinstance(parsed.answers[0], DecisionsIRPredicateAnswer)
    assert parsed.answers[0].probability == pytest.approx(0.91)
    assert isinstance(parsed.answers[1], DecisionsIRRefusal)
    assert isinstance(parsed.answers[2], DecisionsIRScoreAnswer)
    assert parsed.answers[2].score == pytest.approx(0.85)
    assert parsed.usage is not None
    assert parsed.usage.input_tokens == 1000
    assert parsed.usage.output_tokens == 0


def test_bivia_noul_abstention_criteria_folding_urlsafe_b64_and_max_images() -> None:
    cfg: Final = BiviaDecisionsConfig()
    assert cfg.max_images == 16

    request: Final = DecisionsIRRequest(
        input=DecisionsIRState(
            state="Check this image.",
            images=(DecisionsBase64Image(content_type="image/png", base64="abc-123_xyz=="),),
        ),
        questions=(
            DecisionsIRPredicateQuestion(
                name="has_pii",
                instructions=None,
                criteria={"true": "Contains SSN or email", "false": "No PII"},
            ),
        ),
    )

    body: Final = cfg.transform_decisions_request(model="dec-1", request=request, custom_llm_provider="bivia")
    assert isinstance(body, Mapping)
    assert body["images"] == [{"b64": "abc+123/xyz==", "mime": "image/png"}]
    questions: Final = body["questions"]
    assert isinstance(questions, Mapping)
    assert questions["has_pii"]["type"] == "noul"
    assert questions["has_pii"]["instructions"] == "true: Contains SSN or email; false: No PII"

    raw_response: Final = httpx.Response(
        status_code=200,
        content=json.dumps(
            {
                "model": "dec-1",
                "answers": {
                    "has_pii": {
                        "type": "noul",
                        "noul": 0.52,
                        "confidence": None,
                        "abstain": True,
                        "abstain_reason": "low_confidence",
                        "abstained": True,
                    }
                },
                "usage": {"input_tokens": 20, "output_tokens": 0, "billable_tokens": 1000},
            }
        ).encode(),
        request=httpx.Request("POST", "https://api.articul8.ai/bivia/v1/systemone"),
    )
    parsed: Final = cfg.transform_decisions_response(
        model="dec-1", custom_llm_provider="bivia", raw_response=raw_response, request=request
    )
    assert isinstance(parsed.answers[0], DecisionsIRRefusal)


_REFUND_CRITERIA: Final = {"true": "Asks for money back", "false": "No refund ask"}


@pytest.mark.parametrize(
    ("instructions", "sent"),
    (
        (
            "Does the customer ask for a refund?",
            "Does the customer ask for a refund?\ntrue: Asks for money back; false: No refund ask",
        ),
        (
            {"ask": "Does the customer ask for a refund?"},
            '{"ask":"Does the customer ask for a refund?"}\ntrue: Asks for money back; false: No refund ask',
        ),
        (
            {"ask": "お客様は返金を求めていますか?"},
            '{"ask":"お客様は返金を求めていますか?"}\ntrue: Asks for money back; false: No refund ask',
        ),
    ),
    ids=("text_instructions", "json_instructions", "non_ascii_json_instructions"),
)
def test_bivia_noul_sends_the_callers_instructions_with_its_criteria(
    instructions: str | dict[str, str], sent: str
) -> None:
    request: Final = DecisionsIRRequest(
        input=DecisionsIRState(state="Please refund my order."),
        questions=(
            DecisionsIRPredicateQuestion(
                name="refund",
                instructions=instructions,
                criteria=_REFUND_CRITERIA,
            ),
        ),
    )

    body: Final = BiviaDecisionsConfig().transform_decisions_request(
        model="dec-1", request=request, custom_llm_provider="bivia"
    )

    assert isinstance(body, Mapping)
    assert body["questions"]["refund"]["instructions"] == sent


@pytest.mark.parametrize(
    ("criteria", "sent"),
    (
        (
            {"true": {"asks": "返金"}, "false": ["No refund ask", "Asks for an exchange"]},
            'Refund?\ntrue: {"asks":"返金"}; false: ["No refund ask","Asks for an exchange"]',
        ),
        ({"true": "Asks for money back", "false": None}, "Refund?\ntrue: Asks for money back"),
        ({"true": None, "false": None}, "Refund?"),
    ),
    ids=("structured_criteria", "one_criterion_without_description", "no_criterion_descriptions"),
)
def test_bivia_noul_sends_criteria_values_as_readable_text(
    criteria: dict[Literal["true", "false"], DecisionsJSON | None], sent: str
) -> None:
    request: Final = DecisionsIRRequest(
        input=DecisionsIRState(state="Please refund my order."),
        questions=(DecisionsIRPredicateQuestion(name="refund", instructions="Refund?", criteria=criteria),),
    )

    body: Final = BiviaDecisionsConfig().transform_decisions_request(
        model="dec-1", request=request, custom_llm_provider="bivia"
    )

    assert isinstance(body, Mapping)
    assert body["questions"]["refund"]["instructions"] == sent


def test_bivia_sends_json_state_as_readable_text() -> None:
    cfg: Final = BiviaDecisionsConfig()
    request: Final = DecisionsIRRequest(
        input=DecisionsIRState(state={"ticket": 42, "note": "返金を希望", "urgent": True}),
        questions=(DecisionsIRPredicateQuestion(name="urgent", instructions="Is this urgent?"),),
    )
    body: Final = cfg.transform_decisions_request(model="dec-1", request=request, custom_llm_provider="bivia")
    assert isinstance(body, Mapping)
    assert body["state"] == '{"ticket":42,"note":"返金を希望","urgent":true}'


_SYSTEMONE_URL: Final = "https://api.articul8.ai/bivia/v1/systemone"
_PNG_DATA_URL: Final = "data:image/png;base64,AA=="
_URGENT: Final = {"urgent": {"type": "noul", "instructions": "Is this urgent?"}}
_ANSWERED: Final = {
    "model": "dec-1",
    "answers": {"urgent": {"type": "noul", "noul": 0.95}},
    "usage": {"input_tokens": 20, "output_tokens": 0, "billable_tokens": 1000},
}


def _png_assets(count: int, decoded_bytes: int) -> Mapping[str, Mapping[str, str]]:
    data: Final = base64.b64encode(bytes(decoded_bytes)).decode()
    return {f"photo-{index}": {"format": "png", "data_base64": data} for index in range(count)}


@pytest.mark.parametrize(("image_count", "asset_count"), ((0, 17), (16, 1)), ids=("assets_only", "images_and_assets"))
def test_bivia_counts_assets_toward_its_16_images_before_any_http(
    image_count: int, asset_count: int, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_SYSTEMONE_URL).respond(json=_ANSWERED)

    with pytest.raises(litellm.BadRequestError, match="bivia takes at most 16 images per request, got 17") as caught:
        litellm.systemone(
            model="bivia/dec-1",
            state="Compare the photos.",
            questions=_URGENT,
            images=[_PNG_DATA_URL] * image_count,
            assets=_png_assets(asset_count, 1),
            api_key="a8-test-key",
        )

    assert caught.value.status_code == 400
    assert not route.called


def test_bivia_takes_16_images_split_between_images_and_assets(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_SYSTEMONE_URL).respond(json=_ANSWERED)

    litellm.systemone(
        model="bivia/dec-1",
        state="Compare the photos.",
        questions=_URGENT,
        images=[_PNG_DATA_URL] * 8,
        assets=_png_assets(8, 1),
        api_key="a8-test-key",
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert len(sent["images"]) + len(sent["assets"]) == 16


def test_bivia_refuses_an_asset_over_25_mib_before_any_http(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_SYSTEMONE_URL).respond(json=_ANSWERED)
    refusal: Final = "bivia takes images of at most 26,214,400 bytes (25 MiB) each, got one of 26,214,401 bytes"

    with pytest.raises(litellm.BadRequestError, match=re.escape(refusal)) as caught:
        litellm.systemone(
            model="bivia/dec-1",
            state="Check the photo.",
            questions=_URGENT,
            assets=_png_assets(1, 25 * 1024 * 1024 + 1),
            api_key="a8-test-key",
        )

    assert caught.value.status_code == 400
    assert not route.called


_OPENAI_URGENT: Final = ({"type": "predicate", "name": "urgent", "instructions": "Is this urgent?"},)


def _bivia_call(route: str, **kwargs: object) -> DecisionsResponse | OpenAIDecisionResponse:
    if route == "systemone":
        return litellm.systemone(
            model="bivia/dec-1", state="The package arrived broken.", questions=_URGENT, api_key="a8-test-key", **kwargs
        )
    return litellm.decisions(
        model="bivia/dec-1",
        input="The package arrived broken.",
        questions=list(_OPENAI_URGENT),
        api_key="a8-test-key",
        **kwargs,
    )


@pytest.mark.parametrize("route", ("systemone", "decisions"))
def test_bivia_bills_its_billable_tokens_at_the_cost_map_rate(route: str, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_SYSTEMONE_URL).respond(json=_ANSWERED)

    response: Final = _bivia_call(route)

    rate: Final = float(litellm.model_cost["bivia/dec-1"]["input_cost_per_token"])
    assert response.usage.input_tokens == 1000
    assert response._hidden_params["response_cost"] == pytest.approx(1000 * rate)


@pytest.mark.parametrize("route", ("systemone", "decisions"))
async def test_bivia_bills_its_billable_tokens_at_a_deployment_price(
    route: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post(_SYSTEMONE_URL).respond(json=_ANSWERED)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "bivia",
                "litellm_params": {
                    "model": "bivia/dec-1",
                    "api_key": "a8-test-key",
                    "input_cost_per_token": 1e-06,
                    "output_cost_per_token": 0.0,
                },
            }
        ]
    )

    response: Final = await (
        router.asystemone(model="bivia", state="The package arrived broken.", questions=_URGENT)
        if route == "systemone"
        else router.adecisions(model="bivia", input="The package arrived broken.", questions=list(_OPENAI_URGENT))
    )

    assert response._hidden_params["response_cost"] == pytest.approx(1000 * 1e-06)


_BIVIA_REQUEST_OPTIONS: Final = {
    "mode": "deep",
    "documents": [{"b64": "SGVsbG8=", "filename": "note.txt", "mime": "text/plain"}],
    "signals": [{"name": "heart_rate", "data": [72, 75], "fs": 1}],
}


@pytest.mark.parametrize("route", ("systemone", "decisions"))
@pytest.mark.parametrize(
    "documents",
    (
        [{"b64": "SGVsbG8=", "filename": "note.txt", "mime": "text/plain"}],
        ["https://example.com/a.pdf"],
        [{"content_type": "application/pdf", "base64": "JVBERi0xLjQ="}],
    ),
    ids=("bivia_dict", "url_list", "base64_pdf_dict"),
)
def test_bivia_forwards_its_documented_request_options(
    route: str,
    documents: list[object],
    respx_mock: respx.MockRouter,
) -> None:
    sent: Final = respx_mock.post(_SYSTEMONE_URL).respond(json=_ANSWERED)
    options: Final = {**_BIVIA_REQUEST_OPTIONS, "documents": documents}

    _bivia_call(route, **options)
    with_options: Final = json.loads(sent.calls.last.request.content)
    _bivia_call(route)
    without_options: Final = json.loads(sent.calls.last.request.content)

    assert {name: with_options[name] for name in options} == options
    assert not options.keys() & without_options.keys()


_JEV: Final = ("hosted_vllm/jev-fake", "http://127.0.0.1:4010")


def _logging_obj(route: str) -> Logging:
    return Logging(
        model="bivia/dec-1",
        messages="placeholder",
        stream=False,
        call_type=f"a{route}",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="bivia-options",
        function_id="bivia-options",
    )


def _prepare(route: str, model: str, api_base: str | None, kwargs: Mapping[str, object]) -> DecisionsCall:
    connection: Final = {
        "model": model,
        "safety_identifier": None,
        "api_key": "fake-provider-key",
        "api_base": api_base,
        "timeout": None,
        "custom_llm_provider": None,
        "extra_headers": None,
    }
    if route == "systemone":
        return _prepare_systemone_call(
            **connection,
            state="The package arrived broken.",
            questions=_URGENT,
            images=None,
            assets=None,
            audio=None,
            videos=None,
            kwargs=kwargs,
        )
    return _prepare_decisions_call(
        **connection,
        decision_input="The package arrived broken.",
        questions=list(_OPENAI_URGENT),
        audio=None,
        videos=None,
        prompt_cache_key=None,
        prompt_cache_options=None,
        kwargs=kwargs,
    )


def _logged_request(logging_obj: Logging) -> Mapping[str, object]:
    messages: Final = logging_obj.model_call_details["messages"]
    assert len(messages) == 1
    return json.loads(messages[0]["content"])


@pytest.mark.parametrize("route", ("systemone", "decisions"))
def test_bivia_request_options_are_logged_with_the_request(route: str) -> None:
    logging_obj: Final = _logging_obj(route)

    call: Final = _prepare(route, "bivia/dec-1", None, {"litellm_logging_obj": logging_obj, **_BIVIA_REQUEST_OPTIONS})

    logged: Final = _logged_request(logging_obj)
    assert {name: logged[name] for name in _BIVIA_REQUEST_OPTIONS} == _BIVIA_REQUEST_OPTIONS
    assert dict(call.ir_request.provider_fields) == _BIVIA_REQUEST_OPTIONS


@pytest.mark.parametrize("drop_params", (False, True))
@pytest.mark.parametrize("route", ("systemone", "decisions"))
def test_another_provider_ignores_bivia_request_options_and_still_logs_them(route: str, drop_params: bool) -> None:
    logging_obj: Final = _logging_obj(route)

    call: Final = _prepare(
        route,
        *_JEV,
        {"litellm_logging_obj": logging_obj, "drop_params": drop_params, **_BIVIA_REQUEST_OPTIONS},
    )

    assert not call.ir_request.provider_fields
    assert {name: _logged_request(logging_obj)[name] for name in _BIVIA_REQUEST_OPTIONS} == _BIVIA_REQUEST_OPTIONS
