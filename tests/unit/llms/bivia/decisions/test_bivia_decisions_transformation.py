import json
from collections.abc import Mapping

import httpx
import pytest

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
    request = DecisionsIRRequest(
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

    body = BiviaDecisionsConfig().transform_decisions_request(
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

    questions = body["questions"]
    assert isinstance(questions, Mapping)
    score_q = questions["risk"]
    assert isinstance(score_q, Mapping)
    assert score_q["levels"] == ["low", "high"]
    assert "criteria" not in score_q


def test_transform_response_parses_bivia_answers_and_abstention() -> None:
    request = DecisionsIRRequest(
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

    payload = {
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

    raw_response = httpx.Response(
        status_code=200,
        content=json.dumps(payload).encode(),
        request=httpx.Request("POST", "https://api.articul8.ai/bivia/v1/systemone"),
    )

    parsed = BiviaDecisionsConfig().transform_decisions_response(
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
    assert parsed.usage.input_tokens == 48
    assert parsed.usage.output_tokens == 0


def test_bivia_noul_abstention_criteria_folding_urlsafe_b64_and_max_images() -> None:
    cfg = BiviaDecisionsConfig()
    assert cfg.max_images == 16

    request = DecisionsIRRequest(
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

    body = cfg.transform_decisions_request(model="dec-1", request=request, custom_llm_provider="bivia")
    assert isinstance(body, Mapping)
    assert body["images"] == [{"b64": "abc+123/xyz==", "mime": "image/png"}]
    questions = body["questions"]
    assert isinstance(questions, Mapping)
    assert questions["has_pii"]["type"] == "noul"
    assert questions["has_pii"]["instructions"] == "true: Contains SSN or email; false: No PII"

    raw_response = httpx.Response(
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
    parsed = cfg.transform_decisions_response(
        model="dec-1", custom_llm_provider="bivia", raw_response=raw_response, request=request
    )
    assert isinstance(parsed.answers[0], DecisionsIRRefusal)


@pytest.mark.parametrize(
    "instructions",
    ("Does the customer ask for a refund?", {"ask": "Does the customer ask for a refund?"}),
    ids=("text_instructions", "json_instructions"),
)
def test_bivia_noul_criteria_never_replace_the_callers_instructions(instructions: str | dict[str, str]) -> None:
    request = DecisionsIRRequest(
        input=DecisionsIRState(state="Please refund my order."),
        questions=(
            DecisionsIRPredicateQuestion(
                name="refund",
                instructions=instructions,
                criteria={"true": "Asks for money back", "false": "No refund ask"},
            ),
        ),
    )

    body = BiviaDecisionsConfig().transform_decisions_request(
        model="dec-1", request=request, custom_llm_provider="bivia"
    )

    assert isinstance(body, Mapping)
    assert body["questions"]["refund"]["instructions"] == instructions


@pytest.mark.parametrize(
    ("raw_score", "probabilities", "expected_score"),
    (
        (0.75, {"0": 0.0, "1": 0.0, "2": 0.25, "3": 0.5, "4": 0.25}, 3.0),
        (3.2, {"0": 0.0, "1": 0.0, "2": 0.1, "3": 0.6, "4": 0.3}, 3.2),
    ),
    ids=("unit_interval_rescaled_to_level_index", "already_scaled_level_index_preserved"),
)
def test_bivia_score_normalizes_unit_interval_for_multi_level_rubrics(
    raw_score: float,
    probabilities: dict[str, float],
    expected_score: float,
) -> None:
    cfg = BiviaDecisionsConfig()
    request = DecisionsIRRequest(
        input=DecisionsIRState(state="Customer satisfaction survey."),
        questions=(
            DecisionsIRScoreQuestion(
                name="rating",
                instructions="Rate satisfaction",
                levels=tuple(DecisionsIRScoreLevel(label=f"L{i}", description=None) for i in range(5)),
            ),
        ),
    )
    raw_response = httpx.Response(
        status_code=200,
        content=json.dumps(
            {
                "model": "dec-1",
                "answers": {
                    "rating": {
                        "type": "score",
                        "score": raw_score,
                        "confidence": 0.8,
                        "legend": {str(i): f"L{i}" for i in range(5)},
                        "probabilities": probabilities,
                        "abstain": False,
                        "abstained": False,
                    }
                },
                "usage": {"input_tokens": 30, "output_tokens": 0, "billable_tokens": 1000},
            }
        ).encode(),
        request=httpx.Request("POST", "https://api.articul8.ai/bivia/v1/systemone"),
    )
    parsed = cfg.transform_decisions_response(
        model="dec-1", custom_llm_provider="bivia", raw_response=raw_response, request=request
    )
    assert isinstance(parsed.answers[0], DecisionsIRScoreAnswer)
    assert parsed.answers[0].score == pytest.approx(expected_score)


def test_bivia_serializes_json_state_and_uses_billable_tokens_cost() -> None:
    cfg = BiviaDecisionsConfig()
    request = DecisionsIRRequest(
        input=DecisionsIRState(state={"ticket": 42, "urgent": True}),
        questions=(DecisionsIRPredicateQuestion(name="urgent", instructions="Is this urgent?"),),
    )
    body = cfg.transform_decisions_request(model="dec-1", request=request, custom_llm_provider="bivia")
    assert isinstance(body, Mapping)
    assert isinstance(body["state"], str)
    assert json.loads(body["state"]) == {"ticket": 42, "urgent": True}

    raw_response = httpx.Response(
        status_code=200,
        content=json.dumps(
            {
                "model": "dec-1",
                "answers": {"urgent": {"type": "noul", "noul": 0.95}},
                "usage": {"input_tokens": 42, "output_tokens": 0, "billable_tokens": 1000},
            }
        ).encode(),
        request=httpx.Request("POST", "https://api.articul8.ai/bivia/v1/systemone"),
    )
    parsed = cfg.transform_decisions_response(
        model="dec-1", custom_llm_provider="bivia", raw_response=raw_response, request=request
    )
    import litellm

    expected_rate = float(litellm.model_cost["bivia/dec-1"]["input_cost_per_token"])
    assert cfg.provider_reported_cost(parsed) == pytest.approx(1000 * expected_rate)

