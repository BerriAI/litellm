from collections.abc import Mapping
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.proxy.decisions_endpoints.google_format import (
    InvalidGoogleDecisionsRequest,
    google_response,
    systemone_request,
)
from litellm.types.decisions import DecisionsResponse

_NOUL: Final[Mapping[str, object]] = {"type": "noul", "instructions": "Is it red?"}


@pytest.mark.parametrize(
    ("answer", "confidence"),
    (
        ({"type": "noul", "noul": 0.3}, 0.7),
        ({"type": "choice", "choice": "b", "probabilities": {"a": 0.2, "b": 0.5, "c": 0.3}}, 0.5),
        ({"type": "choice", "choice": "b", "confidence": 0.55, "probabilities": {"a": 0.4, "b": 0.6}}, 0.55),
        ({"type": "score", "score": 0.4, "legend": {"0": "Low", "1": "High"}, "probabilities": {"0": 0.6, "1": 0.4}}, 0.6),
    ),
    ids=("noul", "choice", "choice_reported", "score"),
)
def test_a_missing_confidence_is_filled_the_way_google_defines_it(
    answer: Mapping[str, object], confidence: float
) -> None:
    response: Final = DecisionsResponse.model_validate(
        {"model": "decider", "answers": {"q": answer}, "usage": {"input_tokens": 9, "output_tokens": 1}}
    )

    google: Final = google_response(response)

    assert google["answers"]["q"]["confidence"] == pytest.approx(confidence)
    assert "model" not in google


@pytest.mark.parametrize(
    ("usage", "total_tokens"),
    (({"input_tokens": 9, "output_tokens": 1}, 10), ({"input_tokens": 9, "output_tokens": 1, "total_tokens": 12}, 12)),
    ids=("summed", "reported"),
)
def test_usage_takes_googles_names_and_keeps_a_reported_total(usage: Mapping[str, int], total_tokens: int) -> None:
    response: Final = DecisionsResponse.model_validate(
        {"model": "decider", "answers": {"q": {"type": "noul", "noul": 0.3}}, "usage": usage}
    )

    assert google_response(response)["usage"] == {
        "total_input_tokens": 9,
        "total_output_tokens": 1,
        "total_tokens": total_tokens,
    }


def test_each_google_block_lands_in_its_system_one_field_in_order() -> None:
    translated: Final = systemone_request(
        {
            "model": "decider",
            "input": [
                {"type": "image", "uri": "https://example.com/mug.png"},
                {"type": "text", "text": "First"},
                {"type": "audio", "data": "Yw==", "mime_type": "audio/wav"},
                {"type": "image", "data": "YQ==", "mime_type": "image/png"},
                {"type": "video", "data": "ZA==", "mime_type": "video/mp4"},
                {"type": "text", "text": "Second"},
            ],
            "questions": {
                "red": {
                    "type": "noul",
                    "instructions": [{"type": "text", "text": "Look at the mug."}, {"type": "text", "text": "Is it red?"}],
                    "criteria": {"true_description": "Red"},
                },
                "plain": {"type": "noul", "criteria": {}},
            },
        },
        drops_params=False,
    )

    assert translated == {
        "model": "decider",
        "state": "First\n\nSecond",
        "questions": {
            "red": {"type": "noul", "instructions": "Look at the mug.\n\nIs it red?", "criteria": {"true": "Red"}},
            "plain": {"type": "noul"},
        },
        "images": ["https://example.com/mug.png", {"content_type": "image/png", "base64": "YQ=="}],
        "audio": [{"content_type": "audio/wav", "base64": "Yw=="}],
        "videos": [{"content_type": "video/mp4", "base64": "ZA=="}],
    }


@pytest.mark.parametrize(
    "body",
    (
        {"questions": {"red": _NOUL}},
        {"input": "mug", "questions": {"where": {"type": "box", "instructions": "Where is the mug?"}}},
    ),
    ids=("no_input", "box_question"),
)
def test_a_body_outside_googles_format_is_invalid(body: Mapping[str, object]) -> None:
    translated: Final = systemone_request(body, drops_params=True)

    assert isinstance(translated, InvalidGoogleDecisionsRequest)
    assert isinstance(translated.error, ValidationError)
