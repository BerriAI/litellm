from collections.abc import Mapping
from typing import Final, Literal
from unittest.mock import Mock

import httpx
import pytest

import litellm
from litellm.decisions import main
from litellm.decisions.google_format import GOOGLE_REQUEST_KEY
from litellm.rust_bridge.catalog import (
    DECISIONS_PYTHON_FEATURES,
    DECISIONS_RUST_PROVIDERS,
    Feature,
    RouteContext,
)
from litellm.rust_bridge.decisions.dispatch import decisions_dispatch
from litellm.rust_bridge.public_call import signature
from litellm.systemone import main as systemone_main
from litellm.types.secret_managers.main import KeyManagementSystem

_DECISIONS: Final = decisions_dispatch(signature(main.decisions))  # noqa: TID251  # the signature dispatch binds to
_SYSTEMONE: Final = decisions_dispatch(signature(systemone_main.systemone))  # noqa: TID251  # the signature dispatch binds to
_PREDICATE: Final = {"type": "predicate", "instructions": "Is it?"}
_OPENAI_CALL: Final = {
    "model": "hosted_vllm/judge",
    "api_base": "https://judge.example/v1",
    "input": "the ticket",
    "questions": [_PREDICATE],
}
_SYSTEMONE_CALL: Final = {
    "model": "hosted_vllm/judge",
    "api_base": "https://judge.example/v1",
    "state": "the ticket",
    "questions": {"is_it": {"type": "noul", "instructions": "Is it?"}},
}


def _context(call: Mapping[str, object], **changes: object) -> RouteContext:  # kwargs-ok: the call's own arguments
    dispatch: Final = _SYSTEMONE if "state" in call else _DECISIONS
    request: Final = dispatch.request((), {**call, **changes})
    assert request is not None
    return dispatch.context(request)


@pytest.mark.parametrize("call", (_OPENAI_CALL, _SYSTEMONE_CALL), ids=("openai", "system_one"))
def test_a_plain_call_to_a_ported_provider_needs_no_python(call: Mapping[str, object]) -> None:
    context: Final = _context(call, timeout=30, drop_params=True, extra_headers={"x-trace": "7"})

    assert context.provider in DECISIONS_RUST_PROVIDERS
    assert not context.features


def test_a_provider_rust_does_not_serve_stays_on_python() -> None:
    assert _context(_OPENAI_CALL, model="ollama_chat/d3:4b").provider not in DECISIONS_RUST_PROVIDERS


@pytest.mark.parametrize("call", (_OPENAI_CALL, _SYSTEMONE_CALL), ids=("openai", "system_one"))
def test_documents_of_another_shape_reach_rust_for_the_provider_that_names_them(call: Mapping[str, object]) -> None:
    assert not _context(call, model="bivia/dec-1", documents=[{"id": "d1"}]).features


@pytest.mark.parametrize(
    ("changes", "feature"),
    (
        pytest.param({"timeout": httpx.Timeout(5, connect=1)}, Feature.TIMEOUT_VARIANTS, id="phase_timeout"),
        pytest.param({"timeout": 0}, Feature.TIMEOUT_VARIANTS, id="zero_timeout"),
        pytest.param({"timeout": "5"}, Feature.TIMEOUT_VARIANTS, id="text_timeout"),
        pytest.param({"questions": []}, Feature.UNREADABLE_BODY, id="no_questions"),
        pytest.param({"questions": [{**_PREDICATE, "extra": 1}]}, Feature.UNREADABLE_BODY, id="unknown_field"),
        pytest.param({"prompt_cache_key": "k" * 65}, Feature.UNREADABLE_BODY, id="long_cache_key"),
        pytest.param({"prompt_cache_options": {"ttl": "7d"}}, Feature.UNREADABLE_BODY, id="cache_option"),
        pytest.param({"documents": [{"id": "d1"}]}, Feature.UNREADABLE_BODY, id="document_shape"),
        pytest.param(
            {"input": [{"role": "user", "content": [{"type": "input_file"}]}]}, Feature.UNREADABLE_BODY, id="empty_file"
        ),
        pytest.param({"extra_headers": {"bad name": "x"}}, Feature.UNREADABLE_BODY, id="header_name"),
        pytest.param({"input": object()}, Feature.UNREADABLE_BODY, id="not_json"),
        pytest.param({"input": 2**70}, Feature.UNREADABLE_BODY, id="wide_integer"),
        pytest.param({"questions": [{**_PREDICATE, "name": float("nan")}]}, Feature.UNREADABLE_BODY, id="not_a_number"),
        pytest.param({"prompt_cache_key": "\ud800"}, Feature.UNREADABLE_BODY, id="lone_surrogate"),
        pytest.param({"questions": [{**_PREDICATE, "type": 0}]}, Feature.UNREADABLE_BODY, id="numbered_type"),
        pytest.param({"questions": [["predicate", None, "Is it?"]]}, Feature.UNREADABLE_BODY, id="listed_question"),
    ),
)
def test_a_call_rust_would_answer_differently_names_its_python_feature(
    changes: Mapping[str, object], feature: Feature
) -> None:
    features: Final = _context(_OPENAI_CALL, **changes).features

    assert feature in features
    assert feature in DECISIONS_PYTHON_FEATURES


@pytest.mark.parametrize(
    "api_base",
    (
        pytest.param("https://user:pw@judge.example/v1", id="credentials"),
        pytest.param("https://judge.example\\@127.0.0.1/v1", id="backslash_before_at"),
        pytest.param("judge.example/v1", id="no_scheme"),
        pytest.param("file:///etc/passwd", id="other_scheme"),
        pytest.param("https:///v1", id="no_host"),
        pytest.param("https://judge.example:port/v1", id="unreadable_port"),
        pytest.param("https://judge.exa\tmple/v1", id="control_character"),
        pytest.param("https://judge.ex\u00e4mple/v1", id="non_ascii"),
    ),
)
@pytest.mark.parametrize("source", ("call", "environment"))
def test_a_base_two_url_parsers_could_read_apart_never_reaches_rust_with_the_key(
    monkeypatch: pytest.MonkeyPatch, api_base: str, source: Literal["call", "environment"]
) -> None:
    monkeypatch.setenv("HOSTED_VLLM_API_BASE", api_base)
    changes: Final = {"api_base": api_base if source == "call" else None}

    assert Feature.UNSENDABLE_API_BASE in _context(_SYSTEMONE_CALL, **changes).features


def test_a_base_a_secret_manager_supplies_is_not_read_while_the_route_is_chosen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: Final = Mock()
    client.get_secret.return_value = None
    monkeypatch.setattr(litellm, "secret_manager_client", client)
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)

    context: Final = _context(_SYSTEMONE_CALL, api_base=None)

    assert Feature.UNSENDABLE_API_BASE not in context.features
    assert not any("HOSTED_VLLM_API_BASE" in str(read) for read in client.mock_calls)


def test_a_tls_policy_only_openssl_can_apply_needs_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSL_SECURITY_LEVEL", "DEFAULT@SECLEVEL=1")

    assert Feature.TLS_POLICY in _context(_OPENAI_CALL).features


def test_a_model_python_and_rust_resolve_apart_needs_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example")

    assert Feature.PROVIDER_RESOLUTION in _context(_OPENAI_CALL, use_litellm_proxy=True).features


def test_an_agentcore_runtime_named_as_the_base_needs_no_python() -> None:
    runtime: Final = "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/fake_decider-Ab12Cd34Ef"

    assert not _context(_SYSTEMONE_CALL, model="strands_decider/decider", api_base=runtime).features


@pytest.mark.parametrize("model", ("gemini/judge", "hosted_vllm/judge"))
def test_a_call_that_carries_a_google_request_needs_python(model: str) -> None:
    carried: Final = {GOOGLE_REQUEST_KEY: {"input": "the ticket", "questions": _SYSTEMONE_CALL["questions"]}}

    assert _context(_SYSTEMONE_CALL, model=model, **carried).features == {Feature.GOOGLE_REQUEST}
    assert Feature.GOOGLE_REQUEST in DECISIONS_PYTHON_FEATURES


def test_a_call_whose_provider_cannot_be_named_is_left_to_python() -> None:
    assert _context(_OPENAI_CALL, model="judge", api_base=None).provider is None
