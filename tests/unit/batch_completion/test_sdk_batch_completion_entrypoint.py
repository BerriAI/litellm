from __future__ import annotations

import json

import httpx
import pytest
import respx

import litellm
from tests._support.sdk_blackbox import disable_aiohttp_transport, openai_chat_response


def _echo_prompt_route(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content.decode("utf-8"))
    prompt = body["messages"][0]["content"]
    model = body["model"]
    return httpx.Response(
        200,
        json=openai_chat_response(
            content=f"{model}:{prompt}",
            model=model,
            response_id=f"chatcmpl-{model}-{prompt}",
        ),
    )


def test_batch_completion_multiple_messages_forwards_params_and_preserves_order() -> None:
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        return _echo_prompt_route(request)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        results = litellm.batch_completion(
            model="gpt-4o-mini",
            messages=[
                [{"role": "user", "content": "first"}],
                [{"role": "user", "content": "second"}],
                [{"role": "user", "content": "third"}],
            ],
            temperature=0.2,
            max_tokens=16,
            user="batch-user",
            max_workers=2,
            api_key="test-api-key",
        )

    assert len(results) == 3
    assert [r.choices[0].message.content for r in results] == [
        "gpt-4o-mini:first",
        "gpt-4o-mini:second",
        "gpt-4o-mini:third",
    ]
    assert len(captured_bodies) == 3
    for body in captured_bodies:
        assert body["model"] == "gpt-4o-mini"
        assert body["temperature"] == 0.2
        assert body["max_tokens"] == 16
        assert body["user"] == "batch-user"
        assert "max_workers" not in body


def test_batch_completion_provider_prefix_and_empty_messages() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_echo_prompt_route)

        prefixed = litellm.batch_completion(
            model="openai/gpt-4o-mini",
            messages=[[{"role": "user", "content": "prefixed"}]],
            api_key="test-api-key",
        )

    assert len(prefixed) == 1
    assert prefixed[0].choices[0].message.content == "gpt-4o-mini:prefixed"

    empty = litellm.batch_completion(model="gpt-4o-mini", messages=[], api_key="test-api-key")
    assert empty == []


def test_batch_completion_returns_exceptions_inline_on_partial_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        if prompt == "fail-me":
            return httpx.Response(
                400,
                json={"error": {"message": "bad prompt", "type": "invalid_request_error"}},
            )
        return _echo_prompt_route(request)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        results = litellm.batch_completion(
            model="gpt-4o-mini",
            messages=[
                [{"role": "user", "content": "ok-1"}],
                [{"role": "user", "content": "fail-me"}],
                [{"role": "user", "content": "ok-2"}],
            ],
            max_workers=2,
            api_key="test-api-key",
        )

    assert len(results) == 3
    assert isinstance(results[0], litellm.ModelResponse)
    assert results[0].choices[0].message.content == "gpt-4o-mini:ok-1"
    assert isinstance(results[1], litellm.BadRequestError)
    assert isinstance(results[2], litellm.ModelResponse)
    assert results[2].choices[0].message.content == "gpt-4o-mini:ok-2"


def test_batch_completion_models_returns_first_configured_model_response() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_echo_prompt_route)

        result = litellm.batch_completion_models(
            model="ignored-single-model",
            models=["gpt-4o-mini", "gpt-4o"],
            messages=[{"role": "user", "content": "hello"}],
            api_key="test-api-key",
        )

    assert isinstance(result, litellm.ModelResponse)
    assert result.model == "gpt-4o-mini"
    assert result.choices[0].message.content == "gpt-4o-mini:hello"


def test_batch_completion_models_without_models_or_deployments_returns_none() -> None:
    result = litellm.batch_completion_models(
        messages=[{"role": "user", "content": "hello"}],
        api_key="test-api-key",
    )
    assert result is None


def test_batch_completion_models_deployments_falls_back_on_partial_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["model"] == "gpt-4o-mini":
            return httpx.Response(
                500,
                json={"error": {"message": "upstream down", "type": "server_error"}},
            )
        return _echo_prompt_route(request)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        result = litellm.batch_completion_models(
            deployments=[
                {"model": "gpt-4o-mini", "api_key": "test-api-key"},
                {"model": "gpt-4o", "api_key": "test-api-key"},
            ],
            model_list=[],
            messages=[{"role": "user", "content": "fallback"}],
            kwargs={"temperature": 0.1},
        )

    assert isinstance(result, litellm.ModelResponse)
    assert result.model == "gpt-4o"
    assert result.choices[0].message.content == "gpt-4o:fallback"


def test_batch_completion_models_deployments_returns_none_when_all_fail() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                400,
                json={"error": {"message": "all failed", "type": "invalid_request_error"}},
            )
        )

        result = litellm.batch_completion_models(
            deployments=[
                {"model": "gpt-4o-mini", "api_key": "test-api-key"},
                {"model": "gpt-4o", "api_key": "test-api-key"},
            ],
            model_list=[],
            messages=[{"role": "user", "content": "fail"}],
        )

    assert result is None


def test_batch_completion_models_all_responses_collects_all_and_skips_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["model"] == "gpt-4o":
            return httpx.Response(
                400,
                json={"error": {"message": "bad model", "type": "invalid_request_error"}},
            )
        return _echo_prompt_route(request)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        responses = litellm.batch_completion_models_all_responses(
            model="ignored-model",
            models=["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
            messages=[{"role": "user", "content": "compare"}],
            api_key="test-api-key",
        )

    assert len(responses) == 2
    assert [r.model for r in responses] == ["gpt-4o-mini", "gpt-3.5-turbo"]
    assert [r.choices[0].message.content for r in responses] == [
        "gpt-4o-mini:compare",
        "gpt-3.5-turbo:compare",
    ]


def test_batch_completion_models_all_responses_string_empty_and_invalid_models() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_echo_prompt_route)

        single = litellm.batch_completion_models_all_responses(
            models="gpt-4o-mini",
            messages=[{"role": "user", "content": "single"}],
            api_key="test-api-key",
        )

    assert len(single) == 1
    assert single[0].choices[0].message.content == "gpt-4o-mini:single"

    assert (
        litellm.batch_completion_models_all_responses(
            models=[],
            messages=[{"role": "user", "content": "empty"}],
            api_key="test-api-key",
        )
        == []
    )

    with pytest.raises(Exception, match="'models' param not in kwargs"):
        litellm.batch_completion_models_all_responses(messages=[{"role": "user", "content": "missing"}])

    with pytest.raises(TypeError, match="'models' must be a string or list of strings"):
        litellm.batch_completion_models_all_responses(
            models=123,
            messages=[{"role": "user", "content": "wrong-type"}],
        )


def test_deployments_for_filters_and_validates_model_list() -> None:
    model_list = [
        {"model_name": "alias-a", "litellm_params": {"model": "gpt-4o-mini", "api_key": "test-api-key"}},
        {"model_name": "alias-b", "litellm_params": {"model": "gpt-4o", "api_key": "test-api-key"}},
        {"model_name": "alias-a", "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "test-api-key"}},
    ]
    deployments = litellm.deployments_for(model_list, "alias-a")
    assert len(deployments) == 2
    assert [d["model"] for d in deployments] == ["gpt-4o-mini", "gpt-3.5-turbo"]

    with pytest.raises(litellm.BadRequestError, match="no deployment named missing"):
        litellm.deployments_for(model_list, "missing")

    with pytest.raises(litellm.BadRequestError, match="needs a model in its litellm_params"):
        litellm.deployments_for([{"model_name": "bad", "litellm_params": {"api_key": "test-api-key"}}], "bad")


@pytest.mark.asyncio
async def test_acompletion_from_deployments_falls_back_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        if body["model"] == "gpt-4o-mini":
            return httpx.Response(
                400,
                json={"error": {"message": "first failed", "type": "invalid_request_error"}},
            )
        return _echo_prompt_route(request)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        result = await litellm.acompletion_from_deployments(
            deployments=[
                {"model": "gpt-4o-mini", "api_key": "test-api-key"},
                {"model": "gpt-4o", "api_key": "test-api-key"},
            ],
            request={"messages": [{"role": "user", "content": "async-fallback"}]},
            nested_kwargs={"temperature": 0.3},
        )

    assert seen_models == ["gpt-4o-mini", "gpt-4o"]
    assert isinstance(result, litellm.ModelResponse)
    assert result.choices[0].message.content == "gpt-4o:async-fallback"
