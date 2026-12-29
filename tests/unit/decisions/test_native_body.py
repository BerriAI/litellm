from types import MappingProxyType
from typing import Final

from litellm.decisions.native_body import body_format, native_body
from litellm.types.decisions import (
    DecisionsAsset,
    DecisionsBase64Document,
    OpenAIDecisionInputMessage,
    OpenAIPredicateQuestion,
)


def test_an_openai_body_holds_the_callers_fields_as_plain_json() -> None:
    request: Final = {
        "model": "openai/judge",
        "input": (OpenAIDecisionInputMessage(content=({"type": "input_text", "text": "hi"},)),),
        "questions": (OpenAIPredicateQuestion(type="predicate", instructions="Is it?"),),
        "safety_identifier": None,
        "prompt_cache_options": MappingProxyType({"ttl": "30m"}),
        "api_key": "<API_KEY>",
        "timeout": 5,
        "metadata": {"trace": "t"},
    }

    assert body_format(request) == "openai"
    assert native_body(request) == {
        "model": "openai/judge",
        "input": [{"role": "user", "type": "message", "content": [{"type": "input_text", "text": "hi"}]}],
        "questions": [{"type": "predicate", "instructions": "Is it?"}],
        "prompt_cache_options": {"ttl": "30m"},
    }


def test_a_system_one_body_keeps_the_nulls_inside_what_the_caller_wrote() -> None:
    request: Final = {
        "model": "typesafe/jev",
        "state": {"ticket": None, "lines": (1, 2)},
        "questions": {"mood": {"type": "choice", "criteria": {"good": None}}},
        "assets": {"a": DecisionsAsset(format="png", data_base64="AAAA")},
        "documents": (DecisionsBase64Document(content_type="application/pdf", base64="AAAA"),),
        "images": None,
    }

    assert body_format(request) == "system_one"
    assert native_body(request) == {
        "model": "typesafe/jev",
        "state": {"ticket": None, "lines": [1, 2]},
        "questions": {"mood": {"type": "choice", "criteria": {"good": None}}},
        "assets": {"a": {"format": "png", "data_base64": "AAAA"}},
        "documents": [{"content_type": "application/pdf", "base64": "AAAA"}],
    }


def test_a_field_only_a_provider_knows_is_sent_with_the_body() -> None:
    request: Final = {"model": "bivia/dec-1", "state": "s", "questions": {}, "mode": "fast", "metadata": {"a": 1}}

    assert native_body(request) == {"model": "bivia/dec-1", "state": "s", "questions": {}, "mode": "fast"}
