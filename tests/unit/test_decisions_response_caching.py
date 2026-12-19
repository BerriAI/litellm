"""Unit tests for response caching support on /v1/decisions and /v1/systemone endpoints."""

from __future__ import annotations

import pytest

import litellm
from litellm.caching.caching import Cache
from litellm.caching.caching_handler import LLMCachingHandler
from litellm.proxy.decisions_endpoints.endpoints import _fields_checked_before_routing
from litellm.types.caching import DEFAULT_CACHING_SUPPORTED_CALL_TYPES
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse


def test_default_supported_call_types_include_decisions_and_systemone() -> None:
    for call_type in ("decisions", "adecisions", "systemone", "asystemone"):
        assert call_type in DEFAULT_CACHING_SUPPORTED_CALL_TYPES


def test_decisions_and_systemone_cache_keys_vary_on_request_fields() -> None:
    cache = Cache(type="local")

    base_sys = {
        "model": "typesafe-decision",
        "state": {"ticket": "refund", "amount": 50},
        "questions": {"approve": {"type": "noul", "instructions": "Approve refund?"}},
    }
    k1 = cache.get_cache_key(**base_sys)
    k2 = cache.get_cache_key(**base_sys)
    assert k1 == k2

    # Different state produces a cache miss
    assert cache.get_cache_key(**{**base_sys, "state": {"ticket": "refund", "amount": 500}}) != k1
    # Different questions produce a cache miss
    assert (
        cache.get_cache_key(**{**base_sys, "questions": {"escalate": {"type": "noul", "instructions": "Escalate?"}}})
        != k1
    )
    # Different model produces a cache miss
    assert cache.get_cache_key(**{**base_sys, "model": "other-decision-model"}) != k1
    # Different namespace produces a cache miss
    assert cache.get_cache_key(**base_sys, cache={"namespace": "ns-a"}) != cache.get_cache_key(
        **base_sys, cache={"namespace": "ns-b"}
    )

    # /v1/decisions OpenAI-format input + questions
    base_dec = {
        "model": "gemini-decision-2",
        "input": "Customer asked for a replacement unit.",
        "questions": [{"id": "q1", "type": "predicate", "question": "Is this a replacement request?"}],
    }
    kd1 = cache.get_cache_key(**base_dec)
    assert cache.get_cache_key(**base_dec) == kd1
    assert cache.get_cache_key(**{**base_dec, "input": "Customer asked to cancel."}) != kd1
    assert (
        cache.get_cache_key(
            **{**base_dec, "questions": [{"id": "q1", "type": "predicate", "question": "Is this billing?"}]}
        )
        != kd1
    )


def test_is_call_type_supported_by_cache_covers_decisions_and_systemone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def adecisions() -> None:
        pass

    def asystemone() -> None:
        pass

    handler = LLMCachingHandler(
        original_function=adecisions,
        request_kwargs={},
        start_time=0.0,
    )
    monkeypatch.setattr(litellm, "cache", Cache(type="local", supported_call_types=["decisions", "systemone"]))
    assert handler._is_call_type_supported_by_cache(adecisions) is True
    assert handler._is_call_type_supported_by_cache(asystemone) is True

    monkeypatch.setattr(litellm, "cache", Cache(type="local", supported_call_types=["completion"]))
    assert handler._is_call_type_supported_by_cache(adecisions) is False
    assert handler._is_call_type_supported_by_cache(asystemone) is False


def test_convert_cached_result_rehydrates_decisions_and_systemone_responses() -> None:
    def asystemone() -> None:
        pass

    handler = LLMCachingHandler(
        original_function=asystemone,
        request_kwargs={},
        start_time=0.0,
    )

    sys_payload = {
        "model": "typesafe-decision",
        "answers": {"approve": {"type": "noul", "answer": True}},
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }
    sys_obj = handler._convert_cached_result_to_model_response(
        cached_result=sys_payload,
        call_type="asystemone",
        kwargs={},
        logging_obj=None,
        model="typesafe-decision",
        custom_llm_provider="typesafe",
        stored_model_prefix=None,
    )
    assert isinstance(sys_obj, DecisionsResponse)
    assert sys_obj._hidden_params.get("cache_hit") is True

    dec_payload = {
        "model": "gemini-decision-2",
        "answers": [{"id": "q1", "type": "predicate", "answer": True}],
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    }
    dec_obj = handler._convert_cached_result_to_model_response(
        cached_result=dec_payload,
        call_type="adecisions",
        kwargs={},
        logging_obj=None,
        model="gemini-decision-2",
        custom_llm_provider="vertex_ai",
        stored_model_prefix=None,
    )
    assert isinstance(dec_obj, OpenAIDecisionResponse)
    assert dec_obj._hidden_params.get("cache_hit") is True


def test_proxy_decisions_pre_routing_strips_cache_control_fields() -> None:
    raw = {
        "model": "typesafe-decision",
        "state": "hello",
        "questions": {"q1": {"type": "noul", "instructions": "Is it a greeting?"}},
        "cache": {"no-cache": False, "ttl": 60, "namespace": "prod"},
        "caching": True,
    }
    checked = _fields_checked_before_routing(raw, "asystemone")
    assert "cache" not in checked
    assert "caching" not in checked
    assert checked["state"] == "hello"
