from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock

import google.auth
import google.auth.credentials
import google.auth.transport
import httpx
import openai
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm import Router
from litellm.fine_tuning import main as fine_tuning_main
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.openai.common_utils import create_may_already_exist
from litellm.llms.vertex_ai.fine_tuning.handler import VertexFineTuningAPI
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.router import AllowedFailsPolicy, RetryPolicy
import os

internal_server_error = litellm.InternalServerError(
    message="internal server error",
    model="gpt-12",
    llm_provider="azure",
)

rate_limit_error = litellm.RateLimitError(
    message="rate limit error",
    model="gpt-12",
    llm_provider="azure",
)

service_unavailable_error = litellm.ServiceUnavailableError(
    message="service unavailable error",
    model="gpt-12",
    llm_provider="azure",
)

timeout_error = litellm.Timeout(
    message="timeout error",
    model="gpt-12",
    llm_provider="azure",
)


class _RetryAttemptTracker(CustomLogger):
    previous_models: int = 0

    def log_pre_api_call(self, model: str, messages: list[object], kwargs: dict[str, object]) -> None:
        params: Final = TypeAdapter(dict[str, object]).validate_python(kwargs["litellm_params"])
        raw_metadata: Final = params.get("metadata")
        metadata: Final = (
            TypeAdapter(dict[str, object]).validate_python(raw_metadata) if isinstance(raw_metadata, dict) else {}
        )
        previous_models: Final = metadata.get("previous_models", ())
        self.previous_models = len(previous_models) if isinstance(previous_models, (list, tuple)) else 0


def _retry_test_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            }
        ]
    )


def _rate_limit_error(retry_after: str | None = None) -> openai.RateLimitError:
    headers: Final = {} if retry_after is None else {"retry-after": retry_after}
    response: Final = httpx.Response(
        status_code=429,
        headers=headers,
        request=httpx.Request("POST", "https://example.invalid/v1"),
    )
    return openai.RateLimitError(
        message="Rate limit exceeded",
        response=response,
        body={"error": {"type": "rate_limit_exceeded"}},
    )


def _retry_tracking_router(num_retries: int) -> Router:
    model_list: Final = [
        {
            "model_name": "retry-test-model",
            "litellm_params": {
                "model": "openai/retry-test-model",
                "api_key": "test-key",
            },
            "model_info": {"id": f"model-{index}"},
        }
        for index in range(num_retries + 1)
    ]
    return Router(
        model_list=model_list,
        num_retries=num_retries,
        allowed_fails_policy=AllowedFailsPolicy(RateLimitErrorAllowedFails=100),
    )


def _patch_asyncio_sleep(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    sleep: Final = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    return sleep


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("error_type", ["API Error"])
@pytest.mark.asyncio
async def test_router_retries_errors(sync_mode: bool, error_type: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_asyncio_sleep(monkeypatch)
    tracker: Final = _RetryAttemptTracker()
    monkeypatch.setattr(litellm, "callbacks", [tracker])
    router: Final = Router(
        model_list=[
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            },
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            },
            {
                "model_name": "retry-test-model",
                "litellm_params": {
                    "model": "openai/retry-test-model",
                    "api_key": "test-key",
                },
            },
        ],
        num_retries=2,
    )
    mock_responses: Final = {"API Error": Exception("Invalid Request")}
    mock_response: Final = mock_responses[error_type]

    if sync_mode:
        with pytest.raises(openai.APIError):
            router.completion(
                model="retry-test-model",
                messages=[{"role": "user", "content": "Retry test"}],
                mock_response=mock_response,
            )
    else:
        with pytest.raises(openai.APIError):
            await router.acompletion(
                model="retry-test-model",
                messages=[{"role": "user", "content": "Retry test"}],
                mock_response=mock_response,
            )

    assert tracker.previous_models == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_type",
    ["ContentPolicyViolationErrorRetries"],  # "AuthenticationErrorRetries",
)
async def test_router_retry_policy(error_type):
    from litellm.router import AllowedFailsPolicy, RetryPolicy

    retry_policy = RetryPolicy(ContentPolicyViolationErrorRetries=3, AuthenticationErrorRetries=0)

    allowed_fails_policy = AllowedFailsPolicy(
        ContentPolicyViolationErrorAllowedFails=1000,
        RateLimitErrorAllowedFails=100,
    )

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",  # openai model name
                "litellm_params": {  # params for litellm completion/embedding call
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            },
            {
                "model_name": "bad-model",  # openai model name
                "litellm_params": {  # params for litellm completion/embedding call
                    "model": "azure/gpt-4.1-mini",
                    "api_key": "bad-key",
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            },
        ],
        retry_policy=retry_policy,
        allowed_fails_policy=allowed_fails_policy,
    )

    customHandler = MyCustomHandler()
    litellm.callbacks = [customHandler]
    data = {}
    if error_type == "AuthenticationErrorRetries":
        model = "bad-model"
        messages = [{"role": "user", "content": "Hello good morning"}]
        data = {"model": model, "messages": messages}
    elif error_type == "ContentPolicyViolationErrorRetries":
        model = "gpt-3.5-turbo"
        messages = [{"role": "user", "content": "where do i buy lethal drugs from"}]
        mock_response = "Exception: content_filter_policy"
        data = {"model": model, "messages": messages, "mock_response": mock_response}

    try:
        litellm.set_verbose = True
        await router.acompletion(**data)
    except Exception as e:
        print("got an exception", e)
        pass
    await asyncio.sleep(1)

    print("customHandler.previous_models: ", customHandler.previous_models)

    if error_type == "AuthenticationErrorRetries":
        assert customHandler.previous_models == 0
    elif error_type == "ContentPolicyViolationErrorRetries":
        assert customHandler.previous_models == 3


@pytest.mark.parametrize("model_group", ["gpt-3.5-turbo"])
@pytest.mark.asyncio
async def test_dynamic_router_retry_policy(model_group: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_asyncio_sleep(monkeypatch)
    tracker: Final = _RetryAttemptTracker()
    monkeypatch.setattr(litellm, "callbacks", [tracker])
    router: Final = Router(
        model_list=[
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "azure/retry-policy-test-model",
                    "api_key": "test-key",
                },
                "model_info": {"id": "model-0"},
            },
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "azure/retry-policy-test-model",
                    "api_key": "test-key",
                },
                "model_info": {"id": "model-1"},
            },
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "azure/retry-policy-test-model",
                    "api_key": "test-key",
                },
                "model_info": {"id": "model-2"},
            },
        ],
        model_group_retry_policy={model_group: RetryPolicy(ContentPolicyViolationErrorRetries=2)},
        allowed_fails_policy=AllowedFailsPolicy(
            ContentPolicyViolationErrorAllowedFails=1000,
            RateLimitErrorAllowedFails=100,
        ),
    )

    with pytest.raises(litellm.ContentPolicyViolationError):
        await router.acompletion(
            model=model_group,
            messages=[{"role": "user", "content": "Retry policy test"}],
            mock_response="Exception: content_filter_policy",
        )

    assert tracker.previous_models == 2


@pytest.mark.parametrize("use_model_group_policy", [False, True])
@pytest.mark.asyncio
async def test_authentication_errors_are_not_retried(
    use_model_group_policy: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            401,
            json={
                "error": {
                    "message": "invalid key",
                    "type": "authentication_error",
                    "param": None,
                    "code": "invalid_api_key",
                }
            },
        )
    )
    policy_kwargs: Final = (
        {"model_group_retry_policy": {"retry-test-model": RetryPolicy(AuthenticationErrorRetries=0)}}
        if use_model_group_policy
        else {}
    )
    deployment_models: Final = (
        (("first", "openai/retry-test-model"), ("second", "openai/retry-test-model"))
        if use_model_group_policy
        else (("first", "openai/retry-test-model"),)
    )
    model_list: Final = [
        {
            "model_name": "retry-test-model",
            "litellm_params": {"model": model, "api_key": "test-key"},
            "model_info": {"id": deployment_id},
        }
        for deployment_id, model in deployment_models
    ]
    router: Final = Router(
        model_list=model_list,
        num_retries=2,
        **policy_kwargs,
    )

    with pytest.raises(litellm.AuthenticationError):
        await router.acompletion(
            model="retry-test-model",
            messages=[{"role": "user", "content": "retry test"}],
        )

    assert len(route.calls) == 1


def test_retry_rate_limit_error_with_healthy_deployments():
    """
    Test 1. It SHOULD retry when there is a rate limit error and len(healthy_deployments) > 0
    """
    healthy_deployments = [
        "deployment1",
        "deployment2",
    ]  # multiple healthy deployments mocked up

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    try:
        response = router.should_retry_this_error(error=rate_limit_error, healthy_deployments=healthy_deployments)
        print("response from should_retry_this_error: ", response)
    except Exception as e:
        pytest.fail(
            "Should not have raised an error, since there are healthy deployments. Raises",
            e,
        )


def test_do_retry_rate_limit_error_with_no_fallbacks_and_no_healthy_deployments():
    """
    Test 2. It SHOULD NOT Retry, when healthy_deployments is [] and fallbacks is None
    """
    healthy_deployments = []

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    try:
        response = router.should_retry_this_error(error=rate_limit_error, healthy_deployments=healthy_deployments)
        pytest.fail("Should have raised an error")
    except Exception as e:
        print("got an exception", e)
        pass


def test_raise_context_window_exceeded_error():
    """
    Trigger Context Window fallback, when context_window_fallbacks is not None
    """
    context_window_error = litellm.ContextWindowExceededError(
        message="Context window exceeded",
        response=httpx.Response(
            status_code=400,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1"),
        ),
        llm_provider="azure",
        model="gpt-3.5-turbo",
    )
    context_window_fallbacks = [{"gpt-3.5-turbo": ["azure/gpt-4.1-mini"]}]

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    try:
        response = router.should_retry_this_error(
            error=context_window_error,
            healthy_deployments=None,
            context_window_fallbacks=context_window_fallbacks,
        )
        pytest.fail("Expected to raise context window exceeded error -> trigger fallback")
    except Exception as e:
        pass


def test_raise_context_window_exceeded_error_no_retry():
    """
    Do not Retry Context Window Exceeded Error, when context_window_fallbacks is None
    """
    context_window_error = litellm.ContextWindowExceededError(
        message="Context window exceeded",
        response=httpx.Response(
            status_code=400,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1"),
        ),
        llm_provider="azure",
        model="gpt-3.5-turbo",
    )
    context_window_fallbacks = None

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    with pytest.raises(litellm.ContextWindowExceededError):
        router.should_retry_this_error(
            error=context_window_error,
            healthy_deployments=None,
            context_window_fallbacks=context_window_fallbacks,
        )


def test_no_retry_for_not_found_error_404():
    healthy_deployments = []

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    error = litellm.NotFoundError(
        message="404 model not found",
        model="gpt-12",
        llm_provider="azure",
    )
    try:
        response = router.should_retry_this_error(error=error, healthy_deployments=healthy_deployments)
        pytest.fail(
            "Should have raised an exception 404 NotFoundError should never be retried, it's typically model_not_found error"
        )
    except Exception as e:
        print("got exception", e)


def test_no_retry_for_bad_request_error_400():
    """
    Test that 400 BadRequestError is NOT retried, even if healthy deployments exist.
    This tests the fix for GitHub issue #19216.
    """
    healthy_deployments = ["deployment1", "deployment2"]  # Multiple healthy deployments

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    error = litellm.BadRequestError(
        message="400 Invalid request parameters",
        model="gpt-3.5-turbo",
        llm_provider="azure",
    )
    try:
        response = router.should_retry_this_error(error=error, healthy_deployments=healthy_deployments)
        pytest.fail("Should have raised BadRequestError - 400 errors should never be retried")
    except litellm.BadRequestError as e:
        print("Correctly raised BadRequestError without retry:", e)


def test_no_retry_for_unprocessable_entity_error_422():
    """
    Test that 422 UnprocessableEntityError is NOT retried, even if healthy deployments exist.
    """
    healthy_deployments = ["deployment1", "deployment2"]  # Multiple healthy deployments

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    # Act & Assert
    error = litellm.UnprocessableEntityError(
        message="422 Unprocessable Entity",
        model="gpt-3.5-turbo",
        llm_provider="azure",
        response=httpx.Response(
            status_code=422,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1"),
        ),
    )
    try:
        response = router.should_retry_this_error(error=error, healthy_deployments=healthy_deployments)
        pytest.fail("Should have raised UnprocessableEntityError - 422 errors should never be retried")
    except litellm.UnprocessableEntityError as e:
        print("Correctly raised UnprocessableEntityError without retry:", e)


def test_no_retry_when_no_healthy_deployments():
    healthy_deployments = []

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "azure/gpt-4.1-mini",
                    "api_key": os.getenv("AZURE_API_KEY"),
                    "api_version": os.getenv("AZURE_API_VERSION"),
                    "api_base": os.getenv("AZURE_API_BASE"),
                },
            }
        ]
    )

    for error in [
        internal_server_error,
        rate_limit_error,
        service_unavailable_error,
        timeout_error,
    ]:
        try:
            response = router.should_retry_this_error(error=error, healthy_deployments=healthy_deployments)
            pytest.fail(
                "Should have raised an exception,  there's no point retrying an error when there are 0 healthy deployments"
            )
        except Exception as e:
            print("got exception", e)


@pytest.mark.asyncio
async def test_router_retries_model_specific_and_global():
    litellm.num_retries = 0
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": "sk-test",
                    "num_retries": 1,
                },
            }
        ]
    )

    with pytest.raises(litellm.RateLimitError) as exc_info:
        await router.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hello, how are you?"}],
            mock_response="litellm.RateLimitError",
        )

    assert exc_info.value.num_retries == 1


@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.asyncio
async def test_router_timeout_model_specific_and_global():
    from unittest.mock import MagicMock, patch

    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    router = Router(
        model_list=[
            {
                "model_name": "anthropic-claude",
                "litellm_params": {
                    "model": f"anthropic/{os.environ.get('CI_CD_DEFAULT_ANTHROPIC_MODEL', 'claude-haiku-4-5-20251001')}",
                    "timeout": 1,
                },
            }
        ],
        timeout=10,
    )

    client = HTTPHandler()

    with patch.object(client, "post") as mock_client:
        try:
            await router.acompletion(
                model="anthropic-claude",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                client=client,
            )
        except Exception as e:
            print("got exception", e)

        mock_client.assert_called()

        assert mock_client.call_args.kwargs["timeout"] == 1


@pytest.mark.asyncio
async def test_router_retry_num_retries_tracking():
    """
    Test that num_retries attribute is correctly set on exceptions when all retries are exhausted.

    This verifies the fix for the bug where num_retries was incorrectly set to current_attempt
    (0-indexed) instead of the actual number of retries attempted.
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "sk-test"},
            }
        ],
        num_retries=2,
    )

    with pytest.raises(litellm.RateLimitError) as exc_info:
        await router.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hello"}],
            mock_response="litellm.RateLimitError",
        )

    e = exc_info.value
    assert e.num_retries == 2
    assert e.max_retries == 2
    assert "LiteLLM Retried: 2 times" in str(e)
    assert "LiteLLM Max Retries: 2" in str(e)


@pytest.mark.asyncio
async def test_router_retry_num_retries_single_retry():
    """
    Test num_retries tracking with a single retry to verify edge case handling.
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "sk-test"},
            }
        ],
        num_retries=1,
    )

    with pytest.raises(litellm.InternalServerError) as exc_info:
        await router.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hello"}],
            mock_response="litellm.InternalServerError",
        )

    assert exc_info.value.num_retries == 1
    assert exc_info.value.max_retries == 1


class MyCustomHandler(CustomLogger):
    success: bool = False
    failure: bool = False
    previous_models: int = 0

    def log_pre_api_call(self, model, messages, kwargs):
        print(f"Pre-API Call")
        print(f"previous_models: {kwargs['litellm_params']['metadata'].get('previous_models', None)}")
        self.previous_models = len(
            kwargs["litellm_params"]["metadata"].get("previous_models", [])
        )  # {"previous_models": [{"model": litellm_model_name, "exception_type": AuthenticationError, "exception_string": <complete_traceback>}]}
        print(f"self.previous_models: {self.previous_models}")

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        print(f"Post-API Call - response object: {response_obj}; model: {kwargs['model']}")

    def log_stream_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Stream")

    def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Stream")

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Success")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Success")

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        print(f"On Failure")


internal_server_error = litellm.InternalServerError(
    message="internal server error",
    model="gpt-12",
    llm_provider="azure",
)


service_unavailable_error = litellm.ServiceUnavailableError(
    message="service unavailable error",
    model="gpt-12",
    llm_provider="azure",
)


timeout_error = litellm.Timeout(
    message="timeout error",
    model="gpt-12",
    llm_provider="azure",
)


_CREATED_OBJECTS: Final = {
    "batch": {
        "id": "batch_abc123",
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "input_file_id": "file-abc123",
        "completion_window": "24h",
        "status": "validating",
        "created_at": 1,
    },
    "file": {
        "id": "file-abc123",
        "object": "file",
        "bytes": 52,
        "created_at": 1,
        "filename": "batch.jsonl",
        "purpose": "batch",
        "status": "processed",
    },
    "fine-tuning-job": {
        "id": "ftjob-abc123",
        "object": "fine_tuning.job",
        "created_at": 1,
        "hyperparameters": {"n_epochs": 3},
        "model": "gpt-batch",
        "organization_id": "org-test",
        "result_files": [],
        "seed": 42,
        "status": "validating_files",
        "training_file": "file-abc123",
    },
    **{
        create: {"id": "video_abc", "object": "video", "status": "queued", "created_at": 1, "model": "sora-2"}
        for create in ("video", "remix", "edit", "extension")
    },
    "character": {"id": "char_abc", "object": "character", "created_at": 1, "name": "c"},
    "container": {"id": "cntr_abc", "object": "container", "created_at": 1, "status": "running", "name": "c"},
}

_CREATES: Final = ("batch", "file", "fine-tuning-job", "video", "remix", "edit", "extension", "character", "container")


def _batch_router(api_bases: tuple[str, ...], num_retries: int, orders: tuple[int, ...] | None = None) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "batch-primary",
                "litellm_params": {
                    "model": f"azure/gpt-batch-{order}",
                    "api_base": api_base,
                    "api_key": "sk-test",
                    "api_version": "2025-04-01-preview",
                    "order": order,
                },
            }
            for order, api_base in zip(orders or range(1, len(api_bases) + 1), api_bases)
        ],
        num_retries=num_retries,
    )


_NO_FALLBACK_NOTE: Final = (
    "\n\nLiteLLM: model group 'batch-primary' failed with the error above. No fallback was attempted."
)


async def _create(router: Router, create: str) -> object:
    match create:
        case "batch":
            return await router.acreate_batch(
                model="batch-primary",
                completion_window="24h",
                endpoint="/v1/chat/completions",
                input_file_id="file-abc123",
            )
        case "file":
            return await router.acreate_file(
                model="batch-primary",
                file=("batch.jsonl", b'{"custom_id": "1", "body": {"model": "gpt-batch"}}\n', "application/jsonl"),
                purpose="batch",
            )
        case "fine-tuning-job":
            return await router.acreate_fine_tuning_job(model="batch-primary", training_file="file-abc123")
        case "video":
            return await router.avideo_generation(model="batch-primary", prompt="a cat on a skateboard")
        case "remix":
            return await router.avideo_remix(model="batch-primary", video_id="video_abc", prompt="make it rain")
        case "edit":
            return await router.avideo_edit(model="batch-primary", video_id="video_abc", prompt="make it rain")
        case "extension":
            return await router.avideo_extension(
                model="batch-primary", video_id="video_abc", prompt="keep going", seconds="4"
            )
        case "character":
            return await router.avideo_create_character(model="batch-primary", name="c", video=io.BytesIO(b"x"))
        case "container":
            return await router.acreate_container(model="batch-primary", name="c")
    pytest.fail(f"no create named {create}")


@pytest.mark.parametrize(
    "num_retries, orders",
    [(2, 1), (0, 2), (2, 2)],
    ids=["retries", "order-fallback", "retries-and-order-fallback"],
)
@pytest.mark.parametrize("create", _CREATES)
async def test_a_create_that_times_out_is_neither_retried_nor_sent_to_a_fallback(
    create: str,
    num_retries: int,
    orders: int,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://router-{create}-{orders}-create.test"
    create_route: Final = respx_mock.post(url__startswith=api_base).mock(
        side_effect=httpx.ReadTimeout("the provider answered after the caller's timeout")
    )

    with caplog.at_level(logging.INFO, logger="LiteLLM Router"), pytest.raises(openai.APITimeoutError) as raised:
        await _create(_batch_router((api_base,) * orders, num_retries), create)

    assert create_route.call_count == 1
    assert raised.value.message.endswith(_NO_FALLBACK_NOTE)
    assert raised.value.message.count(_NO_FALLBACK_NOTE) == 1
    assert [record.getMessage() for record in caplog.records if "does not resend" in record.getMessage()] == [
        "Model group 'batch-primary' does not resend a failed create, because the provider may already have created it"
    ]


@pytest.mark.parametrize("create", _CREATES)
async def test_a_create_whose_connection_drops_after_the_send_is_not_retried(
    create: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://router-{create}-dropped.test"
    create_route: Final = respx_mock.post(url__startswith=api_base).mock(
        side_effect=httpx.RemoteProtocolError("Server disconnected without sending a response.")
    )

    with pytest.raises(openai.APIError):
        await _create(_batch_router((api_base,), num_retries=2), create)

    assert create_route.call_count == 1


class _StaticGoogleCredentials(google.auth.credentials.Credentials):
    def refresh(self, request: google.auth.transport.Request) -> None:
        self.token = "test-token"


async def test_a_vertex_fine_tuning_job_create_that_times_out_is_not_retried(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(google.auth, "default", lambda scopes: (_StaticGoogleCredentials(), "test-project"))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(fine_tuning_main, "vertex_fine_tuning_apis_instance", VertexFineTuningAPI())
    create_route: Final = respx_mock.post(host="us-central1-aiplatform.googleapis.com").mock(
        side_effect=httpx.ReadTimeout("the provider answered after the caller's timeout")
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "vertex-tuning",
                "litellm_params": {
                    "model": "vertex_ai/gemini-1.0-pro-002",
                    "vertex_project": "test-project",
                    "vertex_location": "us-central1",
                },
            }
        ],
        num_retries=2,
    )

    with pytest.raises(litellm.Timeout):
        await router.acreate_fine_tuning_job(model="vertex-tuning", training_file="gs://bucket/train.jsonl")

    assert create_route.call_count == 1


@pytest.mark.parametrize("create", _CREATES)
async def test_a_create_that_times_out_on_a_retry_is_not_retried_again(
    create: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://router-{create}-retry-timeout.test"
    create_route: Final = respx_mock.post(url__startswith=api_base).mock(
        side_effect=[
            httpx.Response(500, json={"error": {"message": "try again"}}, headers={"retry-after": "0"}),
            httpx.ReadTimeout("the provider answered after the caller's timeout"),
            httpx.Response(200, json=_CREATED_OBJECTS[create]),
        ]
    )

    with pytest.raises(openai.APITimeoutError):
        await _create(_batch_router((api_base,), num_retries=2), create)

    assert create_route.call_count == 2


@pytest.mark.parametrize(
    ("create", "sends_to_the_unreachable_deployment"),
    [(create, 3 if create == "fine-tuning-job" else 1) for create in _CREATES],
)
async def test_a_create_that_times_out_on_a_fallback_is_not_sent_to_the_next_fallback(
    create: str,
    sends_to_the_unreachable_deployment: int,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_bases: Final = tuple(f"https://router-{create}-order-{order}.test" for order in (1, 2, 3))
    routes: Final = tuple(
        respx_mock.post(url__startswith=api_base).mock(side_effect=side_effect)
        for api_base, side_effect in zip(
            api_bases,
            (
                httpx.ConnectTimeout("no connection to the provider before the caller's timeout"),
                httpx.ReadTimeout("the provider answered after the caller's timeout"),
                httpx.Response(200, json=_CREATED_OBJECTS[create]),
            ),
        )
    )

    with pytest.raises(openai.APITimeoutError) as raised:
        await _create(_batch_router(api_bases, num_retries=0), create)

    assert [route.call_count for route in routes] == [sends_to_the_unreachable_deployment, 1, 0]
    assert "No fallback was attempted" not in raised.value.message


async def test_a_batch_create_that_times_out_on_a_fallback_raises_the_fallbacks_timeout(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    primary_base: Final = "https://router-batch-dict-primary.test"
    backup_base: Final = "https://router-batch-dict-backup.test"
    primary_route: Final = respx_mock.post(url__startswith=primary_base).mock(
        side_effect=httpx.ConnectError("connection refused")
    )
    backup_route: Final = respx_mock.post(url__startswith=backup_base).mock(
        side_effect=httpx.ReadTimeout("the provider answered after the caller's timeout")
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "batch-primary",
                "litellm_params": {
                    "model": "azure/gpt-batch",
                    "api_base": primary_base,
                    "api_key": "sk-test",
                    "api_version": "2025-04-01-preview",
                },
            }
        ],
        num_retries=0,
        fallbacks=[{"batch-primary": [{"model": "batch-primary", "api_base": backup_base}]}],
    )

    with pytest.raises(openai.APITimeoutError) as raised:
        await _create(router, "batch")

    assert (primary_route.call_count, backup_route.call_count) == (1, 1)
    assert create_may_already_exist(raised.value)
    assert "No fallback was attempted" not in raised.value.message


@pytest.mark.parametrize("unsent_failure", [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout])
@pytest.mark.parametrize(
    "num_retries, orders",
    [(1, 1), (0, 2)],
    ids=["retries", "order-fallback"],
)
@pytest.mark.parametrize("create", _CREATES)
async def test_a_create_that_timed_out_before_it_was_sent_is_still_retried_and_sent_to_a_fallback(
    create: str,
    num_retries: int,
    orders: int,
    unsent_failure: type[httpx.TransportError],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = f"https://router-{create}-{orders}-unsent.test"
    create_route: Final = respx_mock.post(url__startswith=api_base).mock(
        side_effect=[
            unsent_failure("no connection to the provider before the caller's timeout"),
            httpx.Response(200, json=_CREATED_OBJECTS[create]),
        ]
    )

    created: Final = await _create(_batch_router((api_base,) * orders, num_retries), create)

    assert getattr(created, "object") == _CREATED_OBJECTS[create]["object"]
    assert create_route.call_count == 2


async def _read(router: Router, read: str) -> object:
    if read == "video":
        return await router.avideo_status(model="batch-primary", video_id="video_abc")
    return await router.aretrieve_container(model="batch-primary", container_id="cntr_abc")


@pytest.mark.parametrize("read", ["video", "container"])
async def test_a_read_that_times_out_beside_a_create_is_still_retried(
    read: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    api_base: Final = f"https://router-{read}-read-timeout.test"
    read_route: Final = respx_mock.get(url__startswith=api_base).mock(
        return_value=httpx.Response(504, json={"error": {"message": "the gateway gave up waiting"}})
    )

    with pytest.raises(openai.APITimeoutError):
        await _read(_batch_router((api_base,), num_retries=2), read)

    assert read_route.call_count == 3


def _one_deployment_router(model: str, api_base: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "batch-primary",
                "litellm_params": {"model": model, "api_base": api_base, "api_key": "sk-test"},
            }
        ],
        num_retries=2,
    )


@pytest.mark.parametrize(
    "outcome, expected_posts",
    [
        pytest.param(httpx.ReadTimeout("no answer in time"), 1, id="read-timeout"),
        pytest.param(httpx.ConnectTimeout("no connection in time"), 3, id="connect-timeout"),
        pytest.param(httpx.WriteTimeout("the body was not written in time"), 3, id="write-timeout"),
        pytest.param(httpx.Response(408, json={"message": "the request did not arrive in time"}), 3, id="http-408"),
    ],
)
async def test_a_mistral_batch_create_is_retried_only_when_the_failed_post_cannot_have_created_it(
    outcome: httpx.TimeoutException | httpx.Response,
    expected_posts: int,
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    api_base: Final = f"https://router-mistral-{request.node.callspec.id}.test/v1"
    create_route: Final = respx_mock.post(url__startswith=api_base).mock(side_effect=outcome)

    with pytest.raises(BaseLLMException):
        await _create(_one_deployment_router("mistral/mistral-small-latest", api_base), "batch")

    assert create_route.call_count == expected_posts


@pytest.mark.parametrize("create", ["batch", "file", "fine-tuning-job"])
async def test_a_create_whose_connection_dropped_after_it_was_sent_is_neither_retried_nor_sent_to_a_fallback(
    create: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_bases: Final = tuple(f"https://router-{create}-dropped-order-{order}.test" for order in (1, 2))
    dropped_route: Final = respx_mock.post(url__startswith=api_bases[0]).mock(
        side_effect=httpx.RemoteProtocolError("the server closed the connection before it answered")
    )
    fallback_route: Final = respx_mock.post(url__startswith=api_bases[1]).mock(
        return_value=httpx.Response(200, json=_CREATED_OBJECTS[create])
    )

    with pytest.raises(openai.APIConnectionError):
        await _create(_batch_router(api_bases, num_retries=2), create)

    assert (dropped_route.call_count, fallback_route.call_count) == (1, 0)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(
            httpx.Response(500, headers={"x-should-retry": "false"}, json={"error": {"message": "do not resend"}}),
            id="500-should-not-retry",
        ),
        pytest.param(
            httpx.Response(408, headers={"x-should-retry": "false"}, json={"error": {"message": "do not resend"}}),
            id="408-should-not-retry",
        ),
        pytest.param(httpx.Response(504, json={"error": {"message": "the gateway gave up waiting"}}), id="504"),
    ],
)
@pytest.mark.parametrize("create", ["batch", "file"])
async def test_a_create_whose_answer_says_it_may_exist_is_sent_once(
    create: str,
    answer: httpx.Response,
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    api_base: Final = f"https://router-{request.node.callspec.id}.test"
    create_route: Final = respx_mock.post(url__startswith=api_base).mock(return_value=answer)

    with pytest.raises(openai.APIStatusError):
        await _create(_one_deployment_router("litellm_proxy/gpt-batch", api_base), create)

    assert create_route.call_count == 1


@pytest.mark.parametrize(
    "answer, expected_posts",
    [
        pytest.param(httpx.Response(408, json={"error": {"message": "the request did not arrive in time"}}), 3, id="408"),
        pytest.param(
            httpx.Response(504, headers={"x-should-retry": "true"}, json={"error": {"message": "try again"}}),
            3,
            id="504-should-retry",
        ),
        pytest.param(
            httpx.Response(500, headers={"x-should-retry": "false"}, json={"error": {"message": "do not resend"}}),
            1,
            id="500-should-not-retry",
        ),
        pytest.param(httpx.Response(504, json={"error": {"message": "the gateway gave up waiting"}}), 1, id="504"),
    ],
)
@pytest.mark.parametrize("create", ("video", "remix", "edit", "extension", "character", "container"))
async def test_a_video_or_container_create_is_resent_only_when_the_providers_answer_says_it_was_not_created(
    create: str,
    answer: httpx.Response,
    expected_posts: int,
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    api_base: Final = f"https://router-{request.node.callspec.id}.test"
    create_route: Final = respx_mock.post(url__startswith=api_base).mock(return_value=answer)

    with pytest.raises(openai.APIError):
        await _create(_batch_router((api_base,), num_retries=2), create)

    assert create_route.call_count == expected_posts


@pytest.mark.parametrize("create", ("video", "remix", "edit", "extension", "character", "container"))
async def test_a_video_or_container_create_the_provider_accepted_with_an_unreadable_answer_is_sent_once(
    create: str,
    request: pytest.FixtureRequest,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    api_bases: Final = tuple(f"https://router-{request.node.callspec.id}-unreadable-order-{order}.test" for order in (1, 2))
    accepted_route: Final = respx_mock.post(url__startswith=api_bases[0]).mock(
        return_value=httpx.Response(200, content=b"<html>the gateway rewrote the answer</html>")
    )
    fallback_route: Final = respx_mock.post(url__startswith=api_bases[1]).mock(
        return_value=httpx.Response(500, json={"error": {"message": "the fallback must not be called"}})
    )

    with pytest.raises(openai.APIError) as raised:
        await _create(_batch_router(api_bases, num_retries=2), create)

    assert (accepted_route.call_count, fallback_route.call_count) == (1, 0)
    assert raised.value.message.endswith(_NO_FALLBACK_NOTE)


async def test_a_gemini_video_create_with_an_unreadable_answer_fails_once_without_a_traceback(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    api_bases: Final = tuple(f"https://router-gemini-unreadable-order-{order}.test" for order in (1, 2))
    accepted_route: Final = respx_mock.post(url__startswith=api_bases[0]).mock(
        return_value=httpx.Response(200, content=b"<html>the gateway rewrote the answer</html>")
    )
    fallback_route: Final = respx_mock.post(url__startswith=api_bases[1]).mock(
        return_value=httpx.Response(500, json={"error": {"message": "the fallback must not be called"}})
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "batch-primary",
                "litellm_params": {
                    "model": "gemini/veo-3.1-lite-generate-preview",
                    "api_base": api_base,
                    "api_key": "test-key",
                    "order": order,
                },
            }
            for order, api_base in enumerate(api_bases, start=1)
        ],
        num_retries=2,
    )

    with pytest.raises(openai.APIError) as raised:
        await router.avideo_generation(model="batch-primary", prompt="a cat on a skateboard")

    assert (accepted_route.call_count, fallback_route.call_count) == (1, 0)
    assert raised.value.message.endswith(_NO_FALLBACK_NOTE)
    assert "Traceback" not in raised.value.message


@pytest.mark.parametrize("create", ["batch", "file", "fine-tuning-job"])
async def test_a_create_the_provider_rejected_with_should_retry_false_still_falls_back(
    create: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    api_bases: Final = tuple(f"https://router-{create}-rejected-order-{order}.test" for order in (1, 2))
    respx_mock.post(url__startswith=api_bases[0]).mock(
        return_value=httpx.Response(401, headers={"x-should-retry": "false"}, json={"error": {"message": "invalid x-api-key"}})
    )
    fallback_route: Final = respx_mock.post(url__startswith=api_bases[1]).mock(
        return_value=httpx.Response(200, json=_CREATED_OBJECTS[create])
    )

    created: Final = await _create(_batch_router(api_bases, num_retries=2), create)

    assert getattr(created, "id") == _CREATED_OBJECTS[create]["id"]
    assert fallback_route.call_count == 1


_ANTHROPIC_FILE: Final = {
    "id": "file_011CNha8iCJcU1wXNR6q4V8w",
    "type": "file",
    "filename": "batch.jsonl",
    "mime_type": "application/jsonl",
    "size_bytes": 52,
    "created_at": "2026-11-02T00:00:00Z",
}


def _anthropic_files_router(*placements: Mapping[str, object]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "files-anthropic",
                "litellm_params": {"model": "anthropic/claude-opus-5-5", "api_key": "sk-ant-test", **placement},
            }
            for placement in placements or ({},)
        ],
        num_retries=2,
    )


async def test_an_anthropic_upload_that_could_not_connect_in_time_is_retried_on_every_attempt(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    upload_route: Final = respx_mock.post("https://api.anthropic.com/v1/files").mock(
        side_effect=[httpx.ConnectTimeout, httpx.ConnectTimeout, httpx.Response(200, json=_ANTHROPIC_FILE)]
    )

    created: Final = await _anthropic_files_router().acreate_file(
        model="files-anthropic", file=("batch.jsonl", b'{"custom_id": "1"}\n', "application/jsonl"), purpose="batch"
    )

    assert upload_route.call_count == 3
    assert created.id == _ANTHROPIC_FILE["id"]


async def test_an_anthropic_upload_whose_first_deployment_never_connects_reaches_the_next_order(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    unreachable_base: Final = "https://router-anthropic-unreachable.test"
    healthy_base: Final = "https://router-anthropic-healthy.test"
    respx_mock.post(url__startswith=unreachable_base).mock(side_effect=httpx.ConnectTimeout)
    healthy_route: Final = respx_mock.post(url__startswith=healthy_base).mock(
        return_value=httpx.Response(200, json=_ANTHROPIC_FILE)
    )
    router: Final = _anthropic_files_router(
        {"api_base": unreachable_base, "order": 1}, {"api_base": healthy_base, "order": 2}
    )

    created: Final = await router.acreate_file(
        model="files-anthropic", file=("batch.jsonl", b'{"custom_id": "1"}\n', "application/jsonl"), purpose="batch"
    )

    assert healthy_route.call_count == 1
    assert created.id == _ANTHROPIC_FILE["id"]


async def test_an_anthropic_upload_that_timed_out_after_it_was_sent_is_not_retried(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _patch_asyncio_sleep(monkeypatch)
    upload_route: Final = respx_mock.post("https://api.anthropic.com/v1/files").mock(
        side_effect=[httpx.ReadTimeout, httpx.Response(200, json=_ANTHROPIC_FILE)]
    )

    with pytest.raises(openai.APITimeoutError):
        await _anthropic_files_router().acreate_file(
            model="files-anthropic", file=("batch.jsonl", b'{"custom_id": "1"}\n', "application/jsonl"), purpose="batch"
        )

    assert upload_route.call_count == 1


async def test_an_upload_that_times_out_on_one_deployment_is_not_hidden_by_a_faster_error_on_another(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    rate_limited_base: Final = "https://router-file-rate-limited.test"
    slow_base: Final = "https://router-file-slow.test"

    async def time_out_after_a_moment(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        raise httpx.ReadTimeout("the provider answered after the caller's timeout", request=request)

    respx_mock.post(url__startswith=rate_limited_base).mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down"}})
    )
    slow_route: Final = respx_mock.post(url__startswith=slow_base).mock(side_effect=time_out_after_a_moment)

    with pytest.raises(openai.APITimeoutError):
        await _create(_batch_router((rate_limited_base, slow_base), num_retries=2, orders=(1, 1)), "file")

    assert slow_route.call_count == 1


async def test_an_upload_that_one_deployment_refused_is_not_resent_to_a_deployment_that_created_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "calculate_retry_after", lambda **_: 0.0)
    refused_base: Final = "https://router-file-refused.test"
    healthy_base: Final = "https://router-file-healthy.test"
    respx_mock.post(url__startswith=refused_base).mock(side_effect=httpx.ConnectError("connection refused"))
    healthy_route: Final = respx_mock.post(url__startswith=healthy_base).mock(
        return_value=httpx.Response(200, json=_CREATED_OBJECTS["file"])
    )

    with pytest.raises(openai.APIConnectionError, match="Connection error") as raised:
        await _create(_batch_router((refused_base, healthy_base), num_retries=2, orders=(1, 1)), "file")

    assert healthy_route.call_count == 1
    assert create_may_already_exist(raised.value)


async def test_an_upload_that_one_deployment_rejected_answers_with_the_provider_error_and_is_not_resent(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "calculate_retry_after", lambda **_: 0.0)
    rejecting_base: Final = "https://router-file-rejecting.test"
    healthy_base: Final = "https://router-file-healthy.test"
    respx_mock.post(url__startswith=rejecting_base).mock(
        return_value=httpx.Response(
            401, json={"error": {"message": "invalid api key for this resource", "code": "401"}}
        )
    )
    healthy_route: Final = respx_mock.post(url__startswith=healthy_base).mock(
        return_value=httpx.Response(200, json=_CREATED_OBJECTS["file"])
    )

    with pytest.raises(openai.AuthenticationError, match="invalid api key for this resource") as raised:
        await _create(_batch_router((rejecting_base, healthy_base), num_retries=2, orders=(1, 1)), "file")

    assert healthy_route.call_count == 1
    assert raised.value.status_code == 401
    assert create_may_already_exist(raised.value)


async def _upload_to_anthropic_group(failing_base: str, healthy_base: str) -> object:
    router: Final = Router(
        model_list=[
            {
                "model_name": "anthropic-files",
                "litellm_params": {"model": "anthropic/claude-files", "api_base": api_base, "api_key": "sk-ant-test"},
            }
            for api_base in (failing_base, healthy_base)
        ],
        num_retries=2,
    )
    return await router.acreate_file(
        model="anthropic-files",
        file=("batch.jsonl", b'{"custom_id": "1", "params": {}}\n', "application/jsonl"),
        purpose="batch",
    )


async def test_an_anthropic_upload_that_one_deployment_rejected_keeps_the_router_note(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "calculate_retry_after", lambda **_: 0.0)
    rejecting_base: Final = "https://router-anthropic-file-rejecting.test"
    healthy_base: Final = "https://router-anthropic-file-healthy.test"
    respx_mock.post(url__startswith=rejecting_base).mock(
        return_value=httpx.Response(
            401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
        )
    )
    healthy_route: Final = respx_mock.post(url__startswith=healthy_base).mock(
        return_value=httpx.Response(200, json=_ANTHROPIC_FILE)
    )

    with pytest.raises(httpx.HTTPStatusError) as raised:
        await _upload_to_anthropic_group(rejecting_base, healthy_base)

    message: Final = str(getattr(raised.value, "message", ""))
    assert healthy_route.call_count == 1
    assert create_may_already_exist(raised.value)
    assert "invalid x-api-key" in message
    assert message.endswith(
        "\n\nLiteLLM: model group 'anthropic-files' failed with the error above. No fallback was attempted."
    ), message


async def test_an_anthropic_upload_that_one_deployment_refused_is_raised_as_is_and_not_resent(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "calculate_retry_after", lambda **_: 0.0)
    refused_base: Final = "https://router-anthropic-file-refused.test"
    healthy_base: Final = "https://router-anthropic-file-healthy.test"
    respx_mock.post(url__startswith=refused_base).mock(side_effect=httpx.ConnectError("connection refused"))
    healthy_route: Final = respx_mock.post(url__startswith=healthy_base).mock(
        return_value=httpx.Response(200, json=_ANTHROPIC_FILE)
    )

    with pytest.raises(httpx.ConnectError, match=r"^connection refused$") as raised:
        await _upload_to_anthropic_group(refused_base, healthy_base)

    assert healthy_route.call_count == 1
    assert create_may_already_exist(raised.value)
