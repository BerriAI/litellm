from collections.abc import Mapping
from typing import Final

import jsonschema
import pytest

from litellm.types.decisions import OpenAIDecisionResponse

_USAGE: Final[Mapping[str, object]] = {
    "input_tokens": 10,
    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    "output_tokens": 0,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 10,
}
_ANSWERS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "predicate", "name": "is_defect", "probability": 0.9},
    {
        "type": "choice",
        "name": "area",
        "choice": "backend",
        "probabilities": [{"value": "backend", "probability": 0.8}, {"value": "frontend", "probability": 0.2}],
        "confidence": 0.8,
    },
    {
        "type": "score",
        "name": "severity",
        "score": 3,
        "probabilities": [{"value": 3, "label": "high", "probability": 0.7}],
        "confidence": 0.7,
    },
    {"type": "box", "name": "logo", "box": {"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.6}, "confidence": 0.6},
    {"type": "refusal", "name": "unsafe"},
    {"type": "ranking", "name": "a_type_openai_adds_later", "order": ["a", "b"]},
)


@pytest.mark.parametrize("answer", _ANSWERS, ids=lambda answer: str(answer["type"]))
def test_the_published_response_schema_accepts_every_answer_type(answer: Mapping[str, object]) -> None:
    response: Final = {"model": "gpt-6-luna", "answers": [answer], "usage": _USAGE}

    validator: Final = jsonschema.Draft202012Validator(OpenAIDecisionResponse.model_json_schema())

    assert [error.message for error in validator.iter_errors(response)] == []
