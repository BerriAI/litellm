import base64
import json
import re
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.bivia.decisions.transformation import BiviaDecisionsConfig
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
    DecisionsResponse,
    OpenAIDecisionResponse,
)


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
            images=(
                DecisionsBase64Image(content_type="image/png", base64="abc-123_xyz=="),
            ),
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


@pytest.mark.parametrize(
    "instructions",
    ("Does the customer ask for a refund?", {"ask": "Does the customer ask for a refund?"}),
    ids=("text_instructions", "json_instructions"),
)
def test_bivia_noul_criteria_never_replace_the_callers_instructions(instructions: str | dict[str, str]) -> None:
    request: Final = DecisionsIRRequest(
        input=DecisionsIRState(state="Please refund my order."),
        questions=(
            DecisionsIRPredicateQuestion(
                name="refund",
                instructions=instructions,
                criteria={"true": "Asks for money back", "false": "No refund ask"},
            ),
        ),
    )

    body: Final = BiviaDecisionsConfig().transform_decisions_request(
        model="dec-1", request=request, custom_llm_provider="bivia"
    )

    assert isinstance(body, Mapping)
    assert body["questions"]["refund"]["instructions"] == instructions


def test_bivia_serializes_json_state() -> None:
    cfg: Final = BiviaDecisionsConfig()
    request: Final = DecisionsIRRequest(
        input=DecisionsIRState(state={"ticket": 42, "urgent": True}),
        questions=(DecisionsIRPredicateQuestion(name="urgent", instructions="Is this urgent?"),),
    )
    body: Final = cfg.transform_decisions_request(model="dec-1", request=request, custom_llm_provider="bivia")
    assert isinstance(body, Mapping)
    assert isinstance(body["state"], str)
    assert json.loads(body["state"]) == {"ticket": 42, "urgent": True}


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


_OPENAI_URGENT: Final = (
    {"type": "predicate", "name": "urgent", "instructions": "Is this urgent?"},
)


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
def test_bivia_forwards_its_documented_request_options(route: str, respx_mock: respx.MockRouter) -> None:
    sent: Final = respx_mock.post(_SYSTEMONE_URL).respond(json=_ANSWERED)

    _bivia_call(route, **_BIVIA_REQUEST_OPTIONS)
    with_options: Final = json.loads(sent.calls.last.request.content)
    _bivia_call(route)
    without_options: Final = json.loads(sent.calls.last.request.content)

    assert {name: with_options[name] for name in _BIVIA_REQUEST_OPTIONS} == _BIVIA_REQUEST_OPTIONS
    assert not _BIVIA_REQUEST_OPTIONS.keys() & without_options.keys()
