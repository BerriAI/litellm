from collections.abc import Mapping
from itertools import product
from typing import Final

import httpx
import pytest

import litellm
from litellm import main as litellm_main
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.types.utils import LlmProviders

_MODEL_SHAPED_ROUTE_INPUTS = (
    "ft:babbage-002:acme",
    "ft:davinci-002:acme",
    "ft:gpt-3.5-turbo:acme",
    "replicate/llama",
    "gpt-4o",
    "an-unlisted-model",
)
_MODEL_LISTS_READ_BY_ROUTING = (
    "replicate_models",
    "petals_models",
    "snowflake_models",
    "ovhcloud_models",
    "open_ai_chat_completion_models",
)
_REGISTERED_CUSTOM_LLMS = ("my-custom-llm", "anthropic", "langgraph")


def _if_chain_route_name(model: str, custom_llm_provider: str | None, text_completion: bool) -> str | None:
    """The provider if/elif chain completion() used before the route table, kept as the reference."""
    if custom_llm_provider == "azure":
        return "_complete_azure"
    if custom_llm_provider == "azure_text":
        return "_complete_azure_text"
    if custom_llm_provider == "deepseek":
        return "_complete_with_provider_config"
    if custom_llm_provider == "azure_ai":
        return "_complete_azure_ai"
    if (
        custom_llm_provider == "text-completion-openai"
        or "ft:babbage-002" in model
        or "ft:davinci-002" in model
        or (custom_llm_provider in litellm.openai_text_completion_compatible_providers and text_completion)
    ):
        return "_complete_text_completion_openai"
    if custom_llm_provider == "fireworks_ai":
        return "_complete_fireworks_ai"
    if custom_llm_provider == "together_ai":
        return "_complete_with_provider_config"
    if custom_llm_provider == "heroku":
        return "_complete_with_provider_config"
    if custom_llm_provider == "ragflow":
        return "_complete_with_provider_config"
    if custom_llm_provider == "scaledown":
        return "_complete_with_provider_config"
    if custom_llm_provider == "xai":
        return "_complete_with_provider_config"
    if custom_llm_provider == "groq":
        return "_complete_groq"
    if custom_llm_provider == "opencode_go":
        return "_complete_with_provider_config"
    if custom_llm_provider == "bedrock_mantle":
        return "_complete_bedrock_mantle"
    if custom_llm_provider == "a2a":
        return "_complete_a2a"
    if custom_llm_provider == "gigachat":
        return "_complete_gigachat"
    if custom_llm_provider == "sap":
        return "_complete_sap"
    if custom_llm_provider == "aiohttp_openai":
        return "_complete_aiohttp_openai"
    if custom_llm_provider == "cometapi":
        return "_complete_cometapi"
    if custom_llm_provider == "minimax":
        return "_complete_minimax"
    if custom_llm_provider == "hosted_vllm":
        return "_complete_hosted_vllm"
    if custom_llm_provider == "edenai":
        return "_complete_edenai"
    if custom_llm_provider == "fal_ai":
        return "_complete_fal_ai"
    if (
        model in litellm.open_ai_chat_completion_models
        and custom_llm_provider in (None, "openai")
        or custom_llm_provider == "custom_openai"
        or custom_llm_provider == "deepinfra"
        or (custom_llm_provider == "perplexity")
        or (custom_llm_provider == "nvidia_nim")
        or (custom_llm_provider == "cerebras")
        or (custom_llm_provider == "baseten")
        or (custom_llm_provider == "sambanova")
        or (custom_llm_provider == "volcengine")
        or (custom_llm_provider == "anyscale")
        or (custom_llm_provider == "openai")
        or (custom_llm_provider == "nebius")
        or (custom_llm_provider == "wandb")
        or (custom_llm_provider == "clarifai")
        or (custom_llm_provider == "bigmodel")
        or (custom_llm_provider in litellm.openai_compatible_providers)
        or JSONProviderRegistry.exists(custom_llm_provider)
        or ("ft:gpt-3.5-turbo" in model)
    ):
        return "_complete_custom_openai"
    if custom_llm_provider == "mistral":
        return "_complete_mistral"
    if "replicate" in model or custom_llm_provider == "replicate" or model in litellm.replicate_models:
        return "_complete_replicate"
    if custom_llm_provider == "anthropic_text":
        return "_complete_anthropic_text"
    if custom_llm_provider == "anthropic":
        return "_complete_anthropic"
    if custom_llm_provider == "nlp_cloud":
        return "_complete_nlp_cloud"
    if custom_llm_provider == "aleph_alpha":
        return "_complete_aleph_alpha"
    if custom_llm_provider == "cohere_chat" or custom_llm_provider == "cohere":
        return "_complete_cohere_chat"
    if custom_llm_provider == "maritalk":
        return "_complete_maritalk"
    if custom_llm_provider == "amazon_nova":
        return "_complete_amazon_nova"
    if custom_llm_provider == "huggingface":
        return "_complete_huggingface"
    if custom_llm_provider == "oci":
        return "_complete_with_provider_config"
    if custom_llm_provider == "compactifai":
        return "_complete_compactifai"
    if custom_llm_provider == "oobabooga":
        return "_complete_oobabooga"
    if custom_llm_provider == "databricks":
        return "_complete_databricks"
    if custom_llm_provider == "datarobot":
        return "_complete_with_provider_config"
    if custom_llm_provider == "openrouter":
        return "_complete_openrouter"
    if custom_llm_provider == "nadir":
        return "_complete_nadir"
    if custom_llm_provider == "vercel_ai_gateway":
        return "_complete_vercel_ai_gateway"
    if custom_llm_provider == "palm":
        return "_complete_palm"
    if custom_llm_provider == "vertex_ai_beta" or custom_llm_provider == "gemini":
        return "_complete_vertex_ai_beta"
    if custom_llm_provider == "vertex_ai":
        return "_complete_vertex_ai"
    if custom_llm_provider == "predibase":
        return "_complete_predibase"
    if custom_llm_provider == "text-completion-codestral":
        return "_complete_text_completion_codestral"
    if custom_llm_provider == "text-completion-inception":
        return "_complete_text_completion_inception"
    if custom_llm_provider in ("sagemaker_chat", "sagemaker_nova"):
        return "_complete_with_provider_config"
    if custom_llm_provider == "sagemaker":
        return "_complete_sagemaker"
    if custom_llm_provider == "bedrock":
        return "_complete_bedrock"
    if custom_llm_provider == "watsonx":
        return "_complete_watsonx"
    if custom_llm_provider == "watsonx_text":
        return "_complete_watsonx_text"
    if custom_llm_provider == "vllm":
        return "_complete_vllm"
    if custom_llm_provider == "ollama":
        return "_complete_ollama"
    if custom_llm_provider == "ollama_chat":
        return "_complete_ollama_chat"
    if custom_llm_provider == "triton":
        return "_complete_triton"
    if custom_llm_provider == "cloudflare":
        return "_complete_cloudflare"
    if custom_llm_provider == "petals" or model in litellm.petals_models:
        return "_complete_petals"
    if custom_llm_provider == "snowflake" or model in litellm.snowflake_models:
        return "_complete_snowflake"
    if custom_llm_provider == "gradient_ai":
        return "_complete_gradient_ai"
    if custom_llm_provider == "gdc":
        return "_complete_gdc"
    if custom_llm_provider == "bytez":
        return "_complete_bytez"
    if custom_llm_provider == "lemonade":
        return "_complete_lemonade"
    if custom_llm_provider == "ovhcloud" or model in litellm.ovhcloud_models:
        return "_complete_ovhcloud"
    if custom_llm_provider == "custom":
        return "_complete_custom"
    if custom_llm_provider in litellm._custom_providers:
        return "_complete_custom_providers"
    if custom_llm_provider == "langgraph":
        return "_complete_langgraph"
    if custom_llm_provider == "microsoft_365_copilot":
        return "_complete_microsoft_365_copilot"
    if custom_llm_provider == "langflow":
        return "_complete_langflow"
    if custom_llm_provider == "databricks_agent":
        return "_complete_databricks_agent"
    return None


def _route_cases() -> set[tuple[str, str | None, bool]]:
    providers = (
        {provider.value for provider in LlmProviders}
        | set(litellm.openai_compatible_providers)
        | set(litellm.openai_text_completion_compatible_providers)
        | set(JSONProviderRegistry.list_providers())
        | {"palm", "text-completion-openai", "custom", "custom_openai", "an-unknown-provider", None}
        | set(_REGISTERED_CUSTOM_LLMS)
    )
    listed_models = (model for name in _MODEL_LISTS_READ_BY_ROUTING for model in sorted(getattr(litellm, name))[:2])
    cross_product = set(product((*_MODEL_SHAPED_ROUTE_INPUTS, *listed_models), providers, (True, False)))
    cost_map = {
        (model, provider, text_completion)
        for key, info in litellm.model_cost.items()
        for model in (key, key.split("/", 1)[-1])
        for provider in (info.get("litellm_provider"), None)
        for text_completion in (True, False)
    }
    return cross_product | cost_map


def test_completion_route_matches_the_if_chain_for_every_provider_and_cost_map_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "_custom_providers", list(_REGISTERED_CUSTOM_LLMS))
    cases = _route_cases()

    mismatches = [
        (case, expected, getattr(route, "__name__", None))
        for case in cases
        for expected, route in [(_if_chain_route_name(*case), litellm_main._completion_route(*case))]
        if getattr(route, "__name__", None) != expected
    ]

    assert len(cases) > 10_000
    assert mismatches == []


class _FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[tuple[object, object], ...] = ()

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failures = (*self.failures, (kwargs.get("api_key"), kwargs.get("original_response")))


def _logged_failures(monkeypatch: pytest.MonkeyPatch, model: str, api_key: str) -> tuple[tuple[object, object], ...]:
    recorder: Final = _FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    upstream: Final = httpx.MockTransport(lambda _: httpx.Response(500, json={"error": "upstream failed"}))
    with pytest.raises(litellm.InternalServerError):
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            api_key=api_key,
            api_base="https://example.invalid",
            client=HTTPHandler(client=httpx.Client(transport=upstream)),
            num_retries=0,
        )
    return recorder.failures


@pytest.mark.parametrize(
    "model",
    ["deepseek/deepseek-chat", "together_ai/some-model", "heroku/some-model", "ragflow/chat/abc/model", "xai/grok-3"],
)
def test_failure_callbacks_see_the_callers_api_key_and_the_upstream_error(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    api_key: Final = "-".join(["caller", "key"])

    assert _logged_failures(monkeypatch, model, api_key) == ((api_key, '{"error":"upstream failed"}'),)


@pytest.mark.parametrize("model", ["opencode_go/some-model", "datarobot/azure/gpt-4o"])
def test_failure_callbacks_get_no_upstream_error_for_providers_that_never_logged_it(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    api_key: Final = "-".join(["caller", "key"])

    assert _logged_failures(monkeypatch, model, api_key) == ((api_key, None),)
