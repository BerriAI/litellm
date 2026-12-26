from __future__ import annotations

import importlib
import json
import os
import pickle
import sys
from collections.abc import Sequence
from typing import Final

import httpx
import openai
import pytest
import respx

import litellm
import litellm.caching.caching
import litellm.exceptions
import litellm.integrations.custom_logger
import litellm.llms.custom_llm
import litellm.router
import litellm.types.utils
import litellm.utils
from tests._support.sdk_blackbox import anthropic_message_response, openai_chat_response
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

DOCUMENTED_SUBMODULES: Final[tuple[str, ...]] = (
    "litellm.utils",
    "litellm.exceptions",
    "litellm.types.utils",
    "litellm.types.router",
    "litellm.types.llms",
    "litellm.router",
    "litellm.integrations.custom_logger",
    "litellm.llms.custom_llm",
    "litellm.litellm_core_utils.token_counter",
    "litellm.litellm_core_utils.litellm_logging",
    "litellm.litellm_core_utils.streaming_handler",
    "litellm.litellm_core_utils.get_model_cost_map",
    "litellm.litellm_core_utils.core_helpers",
    "litellm.litellm_core_utils.get_litellm_params",
)

LAZY_PUBLIC_NAMES: Final[tuple[str, ...]] = (
    "Router",
    "Cache",
    "DualCache",
    "InMemoryCache",
    "RedisCache",
    "CustomLogger",
    "Logging",
    "anthropic_messages",
    "completion_cost",
    "cost_per_token",
    "response_cost_calculator",
    "token_counter",
    "encode",
    "decode",
    "get_model_info",
    "get_max_tokens",
    "validate_environment",
    "register_model",
    "ModelResponse",
    "ModelResponseStream",
    "EmbeddingResponse",
    "ImageResponse",
    "TranscriptionResponse",
    "TextCompletionResponse",
    "ModelResponseListIterator",
    "provider_list",
    "in_memory_llm_clients_cache",
    "logging_callback_manager",
    "priority_reservation_settings",
    "openaiOSeriesConfig",
    "openAIGPTConfig",
    "openAIGPTAudioConfig",
    "openAIGPT5Config",
    "nvidiaNimConfig",
    "nvidiaNimEmbeddingConfig",
    "module_level_client",
    "module_level_aclient",
    "proxy",
    "fine_tuning",
    "guardrails",
    "anthropic",
    "anthropic_interface",
    "messages",
    "router",
    "harness",
)

EXCEPTION_NAMES: Final[tuple[str, ...]] = (
    "AuthenticationError",
    "BadRequestError",
    "InvalidRequestError",
    "NotFoundError",
    "PermissionDeniedError",
    "RateLimitError",
    "ServiceUnavailableError",
    "BadGatewayError",
    "OpenAIError",
    "ContextWindowExceededError",
    "ContentPolicyViolationError",
    "BudgetExceededError",
    "APIError",
    "Timeout",
    "APIConnectionError",
    "UnsupportedParamsError",
    "APIResponseValidationError",
    "UnprocessableEntityError",
    "InternalServerError",
    "JSONSchemaValidationError",
    "MockException",
    "ModelNotMappedError",
    "PaymentRequiredError",
    "UnsupportedEndpointError",
    "CallerCredentialAuthenticationError",
    "CallerCredentialRateLimitError",
    "DocumentFetchError",
    "ImageFetchError",
    "MalformedRequestFieldError",
    "MissingMessageRoleError",
    "VectorStoreSearchError",
    "RequestOverDeploymentTpmError",
)

OPTIONAL_SDKS: Final[tuple[str, ...]] = (
    "boto3",
    "google.genai",
    "anthropic",
    "cohere",
    "vertexai",
    "mistralai",
    "fastapi",
    "uvicorn",
)


def _from_import(module_name: str, attr_name: str) -> object:
    namespace: dict[str, object] = {}
    exec(f"from {module_name} import {attr_name} as _imported", namespace)
    return namespace["_imported"]


def test_every_public_name_in_dir_and_all_resolves_via_getattr_and_from_import() -> None:
    dir_names: Final = tuple(name for name in dir(litellm) if not name.startswith("_"))
    all_names: Final[Sequence[str]] = getattr(litellm, "__all__", ())
    public_names: Final = tuple(dict.fromkeys((*dir_names, *all_names)))
    assert len(public_names) > 0

    failures: Final = tuple(
        name for name in public_names if _from_import("litellm", name) is not getattr(litellm, name)
    )
    assert failures == (), f"public names with getattr/from-import mismatch: {failures}"


@pytest.mark.parametrize("name", LAZY_PUBLIC_NAMES)
def test_lazy_public_name_resolves_identically_via_getattr_and_from_import(name: str) -> None:
    attr: Final = getattr(litellm, name)
    imported: Final = _from_import("litellm", name)
    assert attr is imported


@pytest.mark.parametrize("module", [litellm, litellm.utils])
def test_unknown_attribute_raises_attribute_error(module: object) -> None:
    with pytest.raises(AttributeError, match="definitely_not_a_public_litellm_symbol"):
        getattr(module, "definitely_not_a_public_litellm_symbol")


@pytest.mark.parametrize("module_path", DOCUMENTED_SUBMODULES)
def test_documented_submodule_import_path_loads(module_path: str) -> None:
    module: Final = importlib.import_module(module_path)
    assert module.__name__ == module_path


def test_core_types_and_classes_share_identity_across_exposure_paths() -> None:
    assert litellm.ModelResponse is litellm.types.utils.ModelResponse
    assert litellm.ModelResponse is litellm.utils.ModelResponse
    assert litellm.ModelResponseStream is litellm.types.utils.ModelResponseStream
    assert litellm.EmbeddingResponse is litellm.types.utils.EmbeddingResponse
    assert litellm.ImageResponse is litellm.types.utils.ImageResponse
    assert litellm.TranscriptionResponse is litellm.types.utils.TranscriptionResponse
    assert litellm.TextCompletionResponse is litellm.types.utils.TextCompletionResponse
    assert litellm.Router is litellm.router.Router
    assert litellm.CustomLogger is litellm.integrations.custom_logger.CustomLogger
    assert litellm.CustomLLM is litellm.llms.custom_llm.CustomLLM
    assert litellm.Cache is importlib.import_module("litellm.caching.caching").Cache
    assert litellm.LlmProviders is litellm.types.utils.LlmProviders


def test_model_response_pickles_and_preserves_equality() -> None:
    response: Final = litellm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "ping"}],
        mock_response="pong",
    )
    round_tripped: Final = pickle.loads(pickle.dumps(response))
    assert isinstance(round_tripped, litellm.ModelResponse)
    assert isinstance(round_tripped, litellm.types.utils.ModelResponse)
    assert round_tripped == response
    assert round_tripped.choices[0].message.content == "pong"


@pytest.mark.parametrize("name", EXCEPTION_NAMES)
def test_exception_class_identity_and_pickle_across_litellm_and_exceptions(name: str) -> None:
    from_root: Final = getattr(litellm, name)
    from_exceptions: Final = getattr(litellm.exceptions, name)
    assert from_root is from_exceptions
    assert from_root == from_exceptions
    assert pickle.loads(pickle.dumps(from_root)) is from_root


def test_exception_raised_from_exceptions_is_caught_via_root_namespace() -> None:
    err: Final = litellm.exceptions.AuthenticationError(
        message="invalid credentials",
        llm_provider="openai",
        model="gpt-4o-mini",
    )
    assert isinstance(err, litellm.AuthenticationError)
    assert isinstance(err, openai.OpenAIError)
    with pytest.raises(litellm.AuthenticationError) as exc_info:
        raise err
    assert exc_info.value is err


@pytest.mark.skip(
    reason=(
        "main finding: LiteLLM exception instances (e.g. AuthenticationError, RateLimitError, "
        "BadRequestError, BudgetExceededError) fail pickle.loads(pickle.dumps(...)) with TypeError "
        "because __reduce__ is not implemented for their required __init__ arguments"
    )
)
def test_exception_instance_round_trips_through_pickle() -> None:
    err: Final = litellm.AuthenticationError(
        message="invalid credentials",
        llm_provider="openai",
        model="gpt-4o-mini",
    )
    round_tripped: Final = pickle.loads(pickle.dumps(err))
    assert isinstance(round_tripped, litellm.AuthenticationError)
    assert str(round_tripped) == str(err)


def test_global_api_key_and_api_base_are_honored_on_outgoing_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_base: Final = "https://fake-sdk-namespace.example/v1"
    monkeypatch.setattr(litellm, "api_key", "test-global-api-key")
    monkeypatch.setattr(litellm, "api_base", custom_base)
    assert litellm.api_key == "test-global-api-key"
    assert litellm.api_base == custom_base

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(f"{custom_base}/chat/completions").mock(
            return_value=httpx.Response(200, json=openai_chat_response(content="from custom base"))
        )
        response = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
        )

    assert response.choices[0].message.content == "from custom base"
    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"] == " ".join(("Bearer", "test-global-api-key"))


def test_global_drop_params_controls_unsupported_parameter_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.completion(
            model="anthropic/claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "hello"}],
            frequency_penalty=0.5,
            api_key="test-anthropic-key",
        )

    monkeypatch.setattr(litellm, "drop_params", True)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=anthropic_message_response(text="dropped cleanly"))
        )
        response = litellm.completion(
            model="anthropic/claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "hello"}],
            frequency_penalty=0.5,
            api_key="test-anthropic-key",
        )

    assert response.choices[0].message.content == "dropped cleanly"
    sent_body: Final = json.loads(route.calls[0].request.content)
    assert "frequency_penalty" not in sent_body


def test_global_callback_and_message_logging_attributes_are_monkeypatchable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel_logger: Final = litellm.CustomLogger()

    def noop_callback(
        kwargs: dict[str, object],
        completion_response: object,
        start_time: object,
        end_time: object,
    ) -> None:
        return None

    monkeypatch.setattr(litellm, "callbacks", [sentinel_logger])
    monkeypatch.setattr(litellm, "success_callback", [noop_callback])
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)

    assert litellm.callbacks == [sentinel_logger]
    assert litellm.success_callback == [noop_callback]
    assert litellm.turn_off_message_logging is True


@pytest.mark.skip(
    reason=(
        "main finding: callback delivery in litellm_logging.should_run_callback fails with "
        "ModuleNotFoundError/ImportError (missing meteorjson via EnterpriseCallbackControls -> "
        "CustomLoggerRegistry -> litellm.proxy.hooks), silently dropping callbacks and success_callback"
    )
)
def test_global_callbacks_and_success_callback_receive_completion_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_logger_events: list[dict[str, object]] = []
    fn_events: list[tuple[dict[str, object], object]] = []

    class RecordingLogger(litellm.CustomLogger):
        def log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: object,
            end_time: object,
        ) -> None:
            custom_logger_events.append(kwargs)

    def on_success(
        kwargs: dict[str, object],
        completion_response: object,
        start_time: object,
        end_time: object,
    ) -> None:
        fn_events.append((kwargs, completion_response))

    monkeypatch.setattr(litellm, "callbacks", [RecordingLogger()])
    monkeypatch.setattr(litellm, "success_callback", [on_success])

    response: Final = litellm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "callback check"}],
        mock_response="callback ok",
    )

    assert response.choices[0].message.content == "callback ok"
    assert len(custom_logger_events) == 1
    assert custom_logger_events[0]["model"] == "gpt-4o-mini"
    assert len(fn_events) == 1
    assert fn_events[0][1].choices[0].message.content == "callback ok"


def test_global_cache_serves_repeated_completion_without_second_http_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    monkeypatch.setattr(litellm, "api_key", "test-cache-key")

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=openai_chat_response(content="cached answer"))
        )
        first = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "cache-key-unique-prompt"}],
        )
        second = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "cache-key-unique-prompt"}],
        )

    assert route.call_count == 1
    assert first.choices[0].message.content == "cached answer"
    assert second.choices[0].message.content == "cached answer"


def test_global_num_retries_controls_retry_attempts_on_server_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "num_retries", 2)

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.anthropic.com/v1/messages").mock(
            side_effect=(
                httpx.Response(500, json={"error": {"type": "api_error", "message": "transient 1"}}),
                httpx.Response(500, json={"error": {"type": "api_error", "message": "transient 2"}}),
                httpx.Response(200, json=anthropic_message_response(text="recovered")),
            )
        )
        response = litellm.completion(
            model="anthropic/claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "retry me"}],
            api_key="test-retry-key",
        )

    assert response.choices[0].message.content == "recovered"
    assert route.call_count == 3

    monkeypatch.setattr(litellm, "num_retries", 0)
    with respx.mock(assert_all_called=True) as mock_router:
        fail_route = mock_router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(500, json={"error": {"type": "api_error", "message": "hard failure"}})
        )
        with pytest.raises(litellm.InternalServerError):
            litellm.completion(
                model="anthropic/claude-sonnet-4-20250514",
                messages=[{"role": "user", "content": "no retry"}],
                api_key="test-retry-key",
            )
    assert fail_route.call_count == 1


def test_global_model_cost_is_honored_by_get_model_info_and_completion_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_model: Final = "openai/sdk-namespace-custom-priced-model"
    monkeypatch.setitem(
        litellm.model_cost,
        custom_model,
        {
            "max_tokens": 4096,
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )

    info: Final = litellm.get_model_info(model=custom_model)
    assert info["input_cost_per_token"] == pytest.approx(0.001)
    assert info["output_cost_per_token"] == pytest.approx(0.002)

    cost: Final = litellm.completion_cost(
        model=custom_model,
        prompt="hello",
        completion="world",
    )
    assert cost > 0.0


def test_global_request_timeout_and_verbosity_flags_are_monkeypatchable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "request_timeout", 12.5)
    monkeypatch.setattr(litellm, "suppress_debug_info", True)
    monkeypatch.setattr(litellm, "set_verbose", True)

    assert litellm.request_timeout == 12.5
    assert litellm.suppress_debug_info is True
    assert litellm.set_verbose is True

    for client_attr in ("module_level_client", "module_level_aclient"):
        monkeypatch.delattr(litellm, client_attr, raising=False)
    try:
        assert litellm.module_level_client.timeout == 12.5
        assert litellm.module_level_aclient.timeout == 12.5
    finally:
        for client_attr in ("module_level_client", "module_level_aclient"):
            if client_attr in vars(litellm):
                delattr(litellm, client_attr)


@pytest.mark.skip(
    reason=(
        "main finding: callback delivery in litellm_logging.should_run_callback fails with "
        "ModuleNotFoundError/ImportError (missing meteorjson via EnterpriseCallbackControls -> "
        "CustomLoggerRegistry -> litellm.proxy.hooks), blocking end-to-end turn_off_message_logging callback checks"
    )
)
def test_global_turn_off_message_logging_redacts_messages_in_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged_messages: list[object] = []

    class MessageCapturingLogger(litellm.CustomLogger):
        def log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: object,
            end_time: object,
        ) -> None:
            logged_messages.append(kwargs.get("messages"))

    monkeypatch.setattr(litellm, "callbacks", [MessageCapturingLogger()])
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)

    litellm.completion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "sensitive prompt text"}],
        mock_response="redacted reply",
    )

    assert len(logged_messages) == 1
    assert "sensitive prompt text" not in str(logged_messages[0])


def test_public_model_classification_and_global_config_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert litellm.is_bedrock_pricing_only_model("bedrock/us-east-1/anthropic.claude-3") is True
    assert litellm.is_bedrock_pricing_only_model("bedrock/month-commitment-plan") is True
    assert litellm.is_bedrock_pricing_only_model("anthropic.claude-3-sonnet") is False

    assert litellm.is_openai_finetune_model("ft:gpt-4o-mini") is True
    assert litellm.is_openai_finetune_model("ft:gpt-4o-mini:org:suffix") is False
    assert litellm.is_openai_finetune_model("gpt-4o-mini") is False

    monkeypatch.setattr(litellm, "global_bitbucket_config", None)
    litellm.set_global_bitbucket_config({"workspace": "acme"})
    assert litellm.global_bitbucket_config == {"workspace": "acme"}

    monkeypatch.setattr(litellm, "global_gitlab_config", None)
    litellm.set_global_gitlab_config({"project": "demo"})
    assert litellm.global_gitlab_config == {"project": "demo"}

    litellm.identify({"user": "namespace-test-user"})
    litellm.identify({})


def test_add_known_models_and_add_registered_models_update_provider_sets() -> None:
    custom_name: Final = "sdk-namespace-added-openai-model"
    custom_map: Final = {
        custom_name: {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 0.0001,
            "output_cost_per_token": 0.0002,
        }
    }
    try:
        litellm.add_registered_models(custom_map)
        assert custom_name in litellm.open_ai_chat_completion_models
        assert custom_name in litellm.model_list_set

        litellm.add_registered_models(custom_map)
        assert custom_name in litellm.model_list_set

        litellm.add_known_models(custom_map)
        assert custom_name in litellm.models_by_provider["openai"]
    finally:
        litellm.open_ai_chat_completion_models.discard(custom_name)
        litellm.model_list_set.discard(custom_name)
        if custom_name in litellm.model_list:
            litellm.model_list.remove(custom_name)


def test_disable_lazy_loading_populates_namespace_at_import_in_fresh_process() -> None:
    result: Final = run_child_interpreter(
        "import json, litellm\n"
        "names = set(dir(litellm))\n"
        "expected = ['Router', 'Cache', 'provider_list', 'completion_cost', 'CustomLogger']\n"
        "print(json.dumps([n for n in expected if n not in names]))\n",
        env={**os.environ, "LITELLM_DISABLE_LAZY_LOADING": "1"},
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == []


def test_import_litellm_succeeds_when_optional_provider_sdks_are_blocked() -> None:
    blocked_literal: Final = repr(OPTIONAL_SDKS)
    expected_file: Final = repr(litellm.__file__)
    inner_script: Final = (
        "import importlib.abc, json, sys\n"
        f"BLOCKED = {blocked_literal}\n"
        "class OptionalSdkBlocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for prefix in BLOCKED:\n"
        "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
        "                raise ModuleNotFoundError(f'blocked optional sdk: {fullname}', name=fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, OptionalSdkBlocker())\n"
        "import litellm\n"
        f"assert litellm.__file__ == {expected_file}\n"
        "resp = litellm.completion(\n"
        "    model='gpt-4o-mini',\n"
        "    messages=[{'role': 'user', 'content': 'ping'}],\n"
        "    mock_response='optional-sdk-free',\n"
        ")\n"
        "print(json.dumps({'content': resp.choices[0].message.content}))\n"
    )
    outer_script: Final = (
        "import subprocess, sys\n"
        f"proc = subprocess.run([sys.executable, '-I', '-c', {inner_script!r}], capture_output=True, text=True)\n"
        "if proc.returncode != 0:\n"
        "    sys.stderr.write(proc.stderr)\n"
        "    sys.exit(proc.returncode)\n"
        "print(proc.stdout.strip())\n"
    )
    result: Final = run_child_interpreter(outer_script, timeout=120)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == {"content": "optional-sdk-free"}
