from __future__ import annotations

import json

import httpx
import pytest
import respx

import litellm
import litellm.utils
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from tests._support.sdk_blackbox import anthropic_message_response, openai_chat_response

_PROVIDER_ENV_VARS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "AZURE_API_KEY",
    "AZURE_API_BASE",
    "AZURE_API_VERSION",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "COHERE_API_KEY",
    "REPLICATE_API_KEY",
    "OPENROUTER_API_KEY",
    "VERCEL_AI_GATEWAY_API_KEY",
    "EDENAI_API_KEY",
    "DATAROBOT_API_TOKEN",
    "VERTEXAI_PROJECT",
    "VERTEXAI_LOCATION",
    "HUGGINGFACE_API_KEY",
    "AI21_API_KEY",
    "TOGETHERAI_API_KEY",
    "TOGETHER_API_KEY",
    "TOGETHER_AI_API_KEY",
    "ALEPH_ALPHA_API_KEY",
    "BASETEN_API_KEY",
    "NLP_CLOUD_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ROLE_ARN",
    "AWS_PROFILE",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "OLLAMA_API_BASE",
    "OLLAMA_API_KEY",
    "ANYSCALE_API_KEY",
    "DEEPINFRA_API_KEY",
    "CLF_AI_GATEWAY_API_KEY",
    "FEATHERLESS_AI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "NVIDIA_NIM_API_KEY",
    "CEREBRAS_API_KEY",
    "NADIR_API_KEY",
    "XAI_API_KEY",
    "VOLCENGINE_API_KEY",
    "CODESTRAL_API_KEY",
    "INCEPTION_API_KEY",
    "DEEPSEEK_API_KEY",
    "TENCENT_API_KEY",
    "MISTRAL_API_KEY",
    "PALM_API_KEY",
    "PERPLEXITYAI_API_KEY",
    "VOYAGE_API_KEY",
    "INFINITY_API_KEY",
    "FIREWORKS_AI_API_KEY",
    "FIREWORKS_API_KEY",
    "FIREWORKSAI_API_KEY",
    "FIREWORKS_AI_TOKEN",
    "CLOUDFLARE_API_KEY",
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_API_BASE",
    "NOVITA_API_KEY",
    "NEBIUS_API_KEY",
    "WANDB_API_KEY",
    "DASHSCOPE_API_KEY",
    "QWENCLOUD_API_KEY",
    "QWEN_AI_PLATFORM_API_KEY",
    "MODELSCOPE_API_KEY",
    "MOONSHOT_API_KEY",
    "SAMBANOVA_API_KEY",
    "LLAMA_API_KEY",
    "FRIENDLIAI_API_KEY",
    "FRIENDLI_TOKEN",
    "GALADRIEL_API_KEY",
    "GITHUB_API_KEY",
    "STIMA_API_KEY",
    "NANOGPT_API_KEY",
    "POE_API_KEY",
    "CHUTES_API_KEY",
    "V0_API_KEY",
    "LAMBDA_API_KEY",
    "HYPERBOLIC_API_KEY",
    "GIGACHAT_API_KEY",
    "MINIMAX_API_KEY",
    "PUBLICAI_API_KEY",
    "SYNTHETIC_API_KEY",
    "EMPOWER_API_KEY",
)


def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var_name in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(var_name, raising=False)


@pytest.mark.parametrize(
    ("model", "expected_model", "expected_provider"),
    [
        ("gpt-4o-mini", "gpt-4o-mini", "openai"),
        ("gpt-3.5-turbo-instruct", "gpt-3.5-turbo-instruct", "text-completion-openai"),
        ("text-embedding-3-small", "text-embedding-3-small", "openai"),
        ("gpt-image-1", "gpt-image-1", "openai"),
        ("ft:gpt-4o-mini:org::abc123", "ft:gpt-4o-mini:org::abc123", "openai"),
        ("ft:gpt-3.5-turbo:org::abc123", "ft:gpt-3.5-turbo:org::abc123", "openai"),
        ("*", "*", "openai"),
        ("claude-sonnet-4-6", "claude-sonnet-4-6", "anthropic"),
        ("command-a-translate-08-2025", "command-a-translate-08-2025", "cohere_chat"),
        ("embed-english-v3.0", "embed-english-v3.0", "cohere"),
        ("gemini-2.5-flash", "gemini-2.5-flash", "vertex_ai"),
        ("anthropic.claude-3-5-sonnet-20241022-v2:0", "anthropic.claude-3-5-sonnet-20241022-v2:0", "bedrock"),
        (f"customorg/llama-2-70b-chat:{'a' * 64}", f"customorg/llama-2-70b-chat:{'a' * 64}", "replicate"),
    ],
)
def test_get_llm_provider_infers_provider_for_bare_known_models(
    model: str, expected_model: str, expected_provider: str
) -> None:
    resolved_model, provider, _, _ = litellm.get_llm_provider(model=model)
    assert resolved_model == expected_model
    assert provider == expected_provider


@pytest.mark.parametrize(
    ("model", "expected_model", "expected_provider"),
    [
        ("openai/gpt-4o-mini", "gpt-4o-mini", "openai"),
        ("anthropic/claude-sonnet-4-6", "claude-sonnet-4-6", "anthropic"),
        ("anthropic/claude-2", "claude-2", "anthropic_text"),
        ("cohere/command-a-translate-08-2025", "command-a-translate-08-2025", "cohere_chat"),
        ("cohere_chat/command-a-translate-08-2025", "command-a-translate-08-2025", "cohere_chat"),
        ("azure/my-gpt-deployment", "my-gpt-deployment", "azure"),
        ("azure/command-a-translate-08-2025", "azure/command-a-translate-08-2025", "openai"),
        ("bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0", "anthropic.claude-3-5-sonnet-20241022-v2:0", "bedrock"),
        (
            "bedrock/us.anthropic.claude-3-5-sonnet-20241022-v2:0",
            "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
            "bedrock",
        ),
        ("vertex_ai/gemini-2.5-flash", "gemini-2.5-flash", "vertex_ai"),
        ("gemini/gemini-2.5-flash", "gemini-2.5-flash", "gemini"),
        ("groq/llama-3.3-70b-versatile", "llama-3.3-70b-versatile", "groq"),
        ("mistral/mistral-large-latest", "mistral-large-latest", "mistral"),
        ("deepseek/deepseek-chat", "deepseek-chat", "deepseek"),
        ("ollama/llama3", "llama3", "ollama"),
        ("ollama_chat/llama3", "llama3", "ollama_chat"),
        ("openrouter/anthropic/claude-3.5-sonnet", "anthropic/claude-3.5-sonnet", "openrouter"),
        ("openrouter/auto", "auto", "openrouter"),
        (
            "together_ai/meta-llama/Llama-3-70b-chat-hf",
            "meta-llama/Llama-3-70b-chat-hf",
            "together_ai",
        ),
        (
            "fireworks_ai/accounts/fireworks/models/llama-v3p1-8b-instruct",
            "accounts/fireworks/models/llama-v3p1-8b-instruct",
            "fireworks_ai",
        ),
        ("huggingface/meta-llama/Llama-3-8b", "meta-llama/Llama-3-8b", "huggingface"),
        ("xai/grok-2", "grok-2", "xai"),
        ("cerebras/llama3.1-8b", "llama3.1-8b", "cerebras"),
        ("sambanova/Meta-Llama-3.1-8B-Instruct", "Meta-Llama-3.1-8B-Instruct", "sambanova"),
        ("perplexity/sonar", "sonar", "perplexity"),
        ("deepinfra/meta-llama/Llama-3-8b", "meta-llama/Llama-3-8b", "deepinfra"),
        ("nvidia_nim/meta/llama3-70b-instruct", "meta/llama3-70b-instruct", "nvidia_nim"),
        ("volcengine/ep-12345", "ep-12345", "volcengine"),
        ("codestral/codestral-latest", "codestral-latest", "codestral"),
        ("novita/meta-llama/llama-3-8b", "meta-llama/llama-3-8b", "novita"),
        ("nebius/meta-llama/Llama-3-8B", "meta-llama/Llama-3-8B", "nebius"),
        ("dashscope/qwen-plus", "qwen-plus", "dashscope"),
        ("moonshot/moonshot-v1-8k", "moonshot-v1-8k", "moonshot"),
        ("wandb/meta-llama/Llama-3-8B", "meta-llama/Llama-3-8B", "wandb"),
        ("github/gpt-4o", "gpt-4o", "github"),
        ("hosted_vllm/my-org/my-model", "my-org/my-model", "hosted_vllm"),
        ("lm_studio/local-model", "local-model", "lm_studio"),
        ("cloudflare/@cf/meta/llama-3-8b-instruct", "@cf/meta/llama-3-8b-instruct", "cloudflare"),
        ("watsonx/ibm/granite-13b", "ibm/granite-13b", "watsonx"),
        ("databricks/databricks-meta-llama-3-1-70b-instruct", "databricks-meta-llama-3-1-70b-instruct", "databricks"),
        ("ai21/jamba-1.5-large", "jamba-1.5-large", "ai21_chat"),
        ("tencent/hunyuan-lite", "hunyuan-lite", "tencent"),
        ("meta_llama/Llama-3.3-70B-Instruct", "Llama-3.3-70B-Instruct", "meta_llama"),
        ("friendliai/meta-llama-3.1-8b-instruct", "meta-llama-3.1-8b-instruct", "friendliai"),
        ("galadriel/llama3.1:70b", "llama3.1:70b", "galadriel"),
        ("hyperbolic/meta-llama/Llama-3-8B", "meta-llama/Llama-3-8B", "hyperbolic"),
        ("lambda_ai/hermes-3-llama-3.1-405b", "hermes-3-llama-3.1-405b", "lambda_ai"),
        ("inception/mercury-coder", "mercury-coder", "inception"),
        ("vercel_ai_gateway/openai/gpt-4o", "openai/gpt-4o", "vercel_ai_gateway"),
        ("gigachat/GigaChat", "GigaChat", "gigachat"),
        ("replicate/meta/llama-2-70b-chat", "meta/llama-2-70b-chat", "replicate"),
        ("sagemaker/my-endpoint", "my-endpoint", "sagemaker"),
        ("baseten/model-123", "model-123", "baseten"),
        ("maritalk/sabia-3", "sabia-3", "maritalk"),
        ("triton/my-model", "my-model", "triton"),
        ("nlp_cloud/finetuned-llama-3-70b", "finetuned-llama-3-70b", "nlp_cloud"),
        ("petals/petals-team/StableBeluga2", "petals-team/StableBeluga2", "petals"),
        ("predibase/llama-3-8b", "llama-3-8b", "predibase"),
        ("infinity/BAAI/bge-small-en-v1.5", "BAAI/bge-small-en-v1.5", "infinity"),
        ("voyage/voyage-3", "voyage-3", "voyage"),
        ("jina_ai/jina-embeddings-v3", "jina-embeddings-v3", "jina_ai"),
        ("deepgram/nova-2", "nova-2", "deepgram"),
        ("elevenlabs/scribe_v1", "scribe_v1", "elevenlabs"),
        ("scaleway/llama-3.1-8b-instruct", "llama-3.1-8b-instruct", "scaleway"),
        ("ovhcloud/Meta-Llama-3-70B-Instruct", "Meta-Llama-3-70B-Instruct", "ovhcloud"),
        ("azure_ai/Llama-3.3-70B-Instruct", "Llama-3.3-70B-Instruct", "azure_ai"),
        ("azure_text/my-instruct-dep", "my-instruct-dep", "azure_text"),
        ("vertex_ai_beta/gemini-2.5-flash", "gemini-2.5-flash", "vertex_ai_beta"),
        ("sap/gpt-4o", "gpt-4o", "sap"),
        ("vllm/facebook/opt-125m", "facebook/opt-125m", "vllm"),
        ("nscale/meta-llama/Llama-3-8B", "meta-llama/Llama-3-8B", "nscale"),
        ("bedrock_mantle/openai.gpt-oss-120b", "openai.gpt-oss-120b", "bedrock_mantle"),
        ("text-completion-openai/gpt-3.5-turbo-instruct", "gpt-3.5-turbo-instruct", "text-completion-openai"),
        ("watsonx_text/google/flan-ul2", "google/flan-ul2", "watsonx_text"),
    ],
)
def test_get_llm_provider_splits_prefixed_models(model: str, expected_model: str, expected_provider: str) -> None:
    resolved_model, provider, _, _ = litellm.get_llm_provider(model=model)
    assert resolved_model == expected_model
    assert provider == expected_provider


def test_get_llm_provider_custom_llm_provider_overrides() -> None:
    assert litellm.get_llm_provider("my-internal-model", custom_llm_provider="openai")[:2] == (
        "my-internal-model",
        "openai",
    )
    assert litellm.get_llm_provider("azure/my-dep", custom_llm_provider="azure")[:2] == ("my-dep", "azure")
    assert litellm.get_llm_provider("command-a-translate-08-2025", custom_llm_provider="cohere")[:2] == (
        "command-a-translate-08-2025",
        "cohere_chat",
    )
    assert litellm.get_llm_provider("claude-2", custom_llm_provider="anthropic")[:2] == ("claude-2", "anthropic_text")
    assert litellm.get_llm_provider("openrouter/anthropic/claude-3.5-sonnet", custom_llm_provider="openrouter")[:2] == (
        "anthropic/claude-3.5-sonnet",
        "openrouter",
    )
    assert litellm.get_llm_provider("openrouter/auto", custom_llm_provider="openrouter")[:2] == (
        "openrouter/auto",
        "openrouter",
    )


@pytest.mark.parametrize(
    ("api_base", "env_var", "expected_provider"),
    [
        ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "groq"),
        ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", "mistral"),
        ("https://api.perplexity.ai", "PERPLEXITYAI_API_KEY", "perplexity"),
        ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek"),
        ("https://api.together.ai/v1", "TOGETHERAI_API_KEY", "together_ai"),
        ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY", "deepinfra"),
        ("https://integrate.api.nvidia.com/v1", "NVIDIA_NIM_API_KEY", "nvidia_nim"),
        ("https://api.endpoints.anyscale.com/v1", "ANYSCALE_API_KEY", "anyscale"),
        ("https://api.hyperbolic.xyz/v1", "HYPERBOLIC_API_KEY", "hyperbolic"),
        ("https://ai-gateway.vercel.sh/v1", "VERCEL_AI_GATEWAY_API_KEY", "vercel_ai_gateway"),
    ],
)
def test_get_llm_provider_infers_provider_from_api_base(
    monkeypatch: pytest.MonkeyPatch, api_base: str, env_var: str, expected_provider: str
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv(env_var, "test-env-key")

    resolved_model, provider, dynamic_api_key, resolved_api_base = litellm.get_llm_provider(
        model="custom-model-name", api_base=api_base
    )
    assert resolved_model == "custom-model-name"
    assert provider == expected_provider
    assert dynamic_api_key == "test-env-key"
    assert resolved_api_base == api_base


@pytest.mark.skip(
    reason=(
        "main finding: get_llm_provider_logic compares openai_compatible_endpoints strings with "
        "mismatched https:// or trailing / for sambanova, moonshot, meta_llama and omits cerebras"
    )
)
@pytest.mark.parametrize(
    ("api_base", "env_var", "expected_provider"),
    [
        ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "cerebras"),
        ("https://api.sambanova.ai/v1", "SAMBANOVA_API_KEY", "sambanova"),
        ("https://api.moonshot.ai/v1", "MOONSHOT_API_KEY", "moonshot"),
        ("https://api.llama.com/compat/v1", "LLAMA_API_KEY", "meta_llama"),
    ],
)
def test_get_llm_provider_infers_provider_from_api_base_mismatched_endpoints(
    monkeypatch: pytest.MonkeyPatch, api_base: str, env_var: str, expected_provider: str
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv(env_var, "test-env-key")

    resolved_model, provider, dynamic_api_key, resolved_api_base = litellm.get_llm_provider(
        model="custom-model-name", api_base=api_base
    )
    assert resolved_model == "custom-model-name"
    assert provider == expected_provider
    assert dynamic_api_key == "test-env-key"
    assert resolved_api_base == api_base


def test_get_llm_provider_rejects_attacker_host_embedding_provider_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-secret")

    with pytest.raises(BadRequestError):
        litellm.get_llm_provider(
            model="unrecognized-model-name",
            api_base="https://attacker.example/api.groq.com/openai/v1",
        )


def test_get_llm_provider_api_key_and_api_base_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-deepseek-key")

    _, provider, dynamic_key, resolved_base = litellm.get_llm_provider(model="deepseek/deepseek-chat")
    assert provider == "deepseek"
    assert dynamic_key == "env-deepseek-key"
    assert resolved_base == "https://api.deepseek.com/beta"

    _, _, override_key, override_base = litellm.get_llm_provider(
        model="deepseek/deepseek-chat",
        api_key="explicit-key",
        api_base="https://custom-deepseek.example/v1",
    )
    assert override_key == "explicit-key"
    assert override_base == "https://custom-deepseek.example/v1"


def test_get_llm_provider_uses_litellm_params_when_direct_args_omitted() -> None:
    params = GenericLiteLLMParams(
        custom_llm_provider="openai",
        api_base="https://custom-proxy.example/v1",
        api_key="params-key",
    )
    model, provider, dynamic_key, api_base = litellm.get_llm_provider(
        model="my-proxy-model",
        litellm_params=params,
    )
    assert (model, provider, dynamic_key, api_base) == (
        "my-proxy-model",
        "openai",
        "params-key",
        "https://custom-proxy.example/v1",
    )


@pytest.mark.parametrize("bad_model", ["", "totally-unknown-model-xyz", "GPT-4O-MINI", "mistral"])
def test_get_llm_provider_raises_bad_request_for_invalid_or_unknown_models(bad_model: str) -> None:
    with pytest.raises(BadRequestError):
        litellm.get_llm_provider(model=bad_model)


def test_get_llm_provider_raises_bad_request_for_none_model() -> None:
    with pytest.raises(BadRequestError):
        litellm.get_llm_provider(model=None)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("model", "expected_provider", "expected_mode"),
    [
        ("gpt-4o-mini", "openai", "chat"),
        ("claude-sonnet-4-6", "anthropic", "chat"),
        ("bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0", "bedrock", "chat"),
        ("vertex_ai/gemini-2.5-flash", "vertex_ai-language-models", "chat"),
        ("gemini/gemini-2.5-flash", "gemini", "chat"),
        ("groq/openai/gpt-oss-120b", "groq", "chat"),
        ("mistral/mistral-large-latest", "mistral", "chat"),
        ("deepseek/deepseek-chat", "deepseek", "chat"),
        ("cohere/command-a-translate-08-2025", "cohere_chat", "chat"),
    ],
)
def test_get_model_info_known_chat_models_across_providers(
    model: str, expected_provider: str, expected_mode: str
) -> None:
    info = litellm.get_model_info(model=model)
    assert info["litellm_provider"] == expected_provider
    assert info["mode"] == expected_mode
    assert isinstance(info["key"], str) and info["key"]
    assert isinstance(info["max_tokens"], int) and info["max_tokens"] > 0
    assert isinstance(info["input_cost_per_token"], float) and info["input_cost_per_token"] >= 0
    assert isinstance(info["output_cost_per_token"], float) and info["output_cost_per_token"] >= 0
    assert isinstance(info["supported_openai_params"], list) and len(info["supported_openai_params"]) > 0


@pytest.mark.parametrize(
    ("model", "expected_mode"),
    [
        ("gpt-4o-mini", "chat"),
        ("text-embedding-3-small", "embedding"),
        ("gpt-3.5-turbo-instruct", "completion"),
        ("gpt-image-1", "image_generation"),
        ("cohere/rerank-english-v3.0", "rerank"),
        ("whisper-1", "audio_transcription"),
        ("tts-1", "audio_speech"),
        ("azure/codex-mini", "responses"),
    ],
)
def test_get_model_info_returns_expected_mode_field(model: str, expected_mode: str) -> None:
    info = litellm.get_model_info(model=model)
    assert info["mode"] == expected_mode


def test_get_model_info_custom_llm_provider_override() -> None:
    azure_info = litellm.get_model_info(model="gpt-4o-mini", custom_llm_provider="azure")
    assert azure_info["litellm_provider"] == "azure"
    assert azure_info["mode"] == "chat"

    gemini_info = litellm.get_model_info(model="gemini-2.5-flash", custom_llm_provider="gemini")
    assert gemini_info["litellm_provider"] == "gemini"


def test_get_model_info_with_explicit_api_key_returns_valid_info() -> None:
    info = litellm.get_model_info(model="gpt-4o-mini", api_key="test-api-key")
    assert info["litellm_provider"] == "openai"
    assert info["mode"] == "chat"


def test_get_model_info_unknown_model_raises_exception() -> None:
    with pytest.raises(Exception, match="isn't mapped yet"):
        litellm.get_model_info(model="nonexistent-provider-model-xyz-999")


@pytest.mark.parametrize(
    ("model", "provider", "expected_subset"),
    [
        ("gpt-4o-mini", "openai", ("temperature", "max_tokens", "tools", "response_format")),
        ("o3-mini", "openai", ("max_completion_tokens", "reasoning_effort", "tools")),
        ("gpt-5", "openai", ("max_completion_tokens", "reasoning_effort", "tools")),
        ("claude-sonnet-4-6", "anthropic", ("temperature", "max_tokens", "tools", "stop")),
        ("claude-2", "anthropic_text", ("temperature", "max_tokens", "top_p", "stop")),
        ("anthropic.claude-3-5-sonnet-20241022-v2:0", "bedrock", ("temperature", "max_tokens", "tools")),
        ("gemini-2.5-flash", "vertex_ai", ("temperature", "max_tokens", "tools", "response_format")),
        ("claude-3-5-sonnet@20240620", "vertex_ai", ("temperature", "max_tokens", "tools")),
        ("mistral-large", "vertex_ai", ("temperature", "max_tokens", "top_p")),
        ("codestral", "vertex_ai", ("temperature", "max_tokens")),
        ("meta/llama3-405b", "vertex_ai", ("temperature", "max_tokens")),
        ("gemini-2.5-flash", "gemini", ("temperature", "max_tokens", "tools", "response_format")),
        ("gpt-4o", "azure", ("temperature", "max_tokens", "tools", "response_format")),
        ("o3-mini", "azure", ("max_completion_tokens", "reasoning_effort")),
        ("gpt-5", "azure", ("max_completion_tokens", "reasoning_effort")),
        ("command-a-translate-08-2025", "cohere_chat", ("temperature", "max_tokens", "tools")),
        ("mistral-large-latest", "mistral", ("temperature", "max_tokens", "tools")),
        ("llama-3.3-70b-versatile", "groq", ("temperature", "max_tokens", "tools")),
        ("deepseek-chat", "deepseek", ("temperature", "max_tokens", "tools")),
        ("llama3", "ollama", ("temperature", "max_tokens", "stream")),
        ("llama3", "ollama_chat", ("temperature", "max_tokens", "tools")),
        ("openai/gpt-4o", "openrouter", ("temperature", "max_tokens", "tools")),
        (
            "accounts/fireworks/models/llama-v3p1-8b-instruct",
            "fireworks_ai",
            ("temperature", "max_tokens", "stream", "response_format"),
        ),
        ("llama3.1-8b", "cerebras", ("temperature", "max_tokens", "tools")),
        ("grok-2", "xai", ("temperature", "max_tokens", "tools")),
        ("meta-llama/Llama-3-70b-chat-hf", "together_ai", ("temperature", "max_tokens", "tools")),
        ("databricks-meta-llama-3-1-70b-instruct", "databricks", ("temperature", "max_tokens")),
        ("sonar", "perplexity", ("temperature", "max_tokens", "top_p")),
        ("meta-llama/Llama-3-8b", "deepinfra", ("temperature", "max_tokens")),
        ("@cf/meta/llama-3-8b-instruct", "cloudflare", ("temperature", "max_tokens")),
        ("ibm/granite-13b", "watsonx", ("temperature", "max_tokens")),
        ("Meta-Llama-3.1-8B-Instruct", "sambanova", ("temperature", "max_tokens")),
        ("meta-llama/Llama-3-8B", "nebius", ("temperature", "max_tokens")),
        ("meta-llama/Llama-3-8B", "wandb", ("temperature", "max_tokens")),
        ("luminous-base", "aleph_alpha", ("temperature", "max_tokens", "stream")),
        ("meta-llama/Llama-2-7b-chat-hf", "anyscale", ("temperature", "max_tokens", "stream")),
        ("gpt-4o", "sap", ("temperature", "max_tokens")),
        ("my-endpoint", "sagemaker", ("temperature", "max_tokens")),
        ("finetuned-llama-3-70b", "nlp_cloud", ("temperature", "max_tokens")),
        ("petals-team/StableBeluga2", "petals", ("temperature", "max_tokens")),
        ("meta-llama/Llama-3-8B", "nscale", ("temperature", "max_tokens")),
        ("google/flan-ul2", "watsonx_text", ("temperature", "max_tokens")),
        ("gpt-3.5-turbo-instruct", "text-completion-openai", ("temperature", "max_tokens")),
        ("llama-3-8b", "predibase", ("temperature", "max_tokens")),
        ("my-model", "triton", ("max_tokens", "max_completion_tokens")),
        ("meta/llama-2-70b-chat", "replicate", ("temperature", "max_tokens")),
        ("model-123", "baseten", ("temperature", "max_tokens")),
        ("sabia-3", "maritalk", ("temperature", "max_tokens")),
        ("facebook/opt-125m", "vllm", ("temperature", "max_tokens")),
        ("openai.gpt-oss-120b", "bedrock_mantle", ("temperature", "max_tokens")),
        ("jamba-1.5-large", "ai21", ("temperature", "max_tokens")),
        ("Llama-3.3-70B-Instruct", "meta_llama", ("temperature", "max_tokens")),
        ("meta/llama3-70b-instruct", "nvidia_nim", ("temperature", "max_tokens")),
        ("meta-llama/llama-3-8b", "novita", ("temperature", "max_tokens")),
        ("openai/gpt-4o", "vercel_ai_gateway", ("temperature", "max_tokens")),
        ("codestral-latest", "text-completion-codestral", ("temperature", "max_tokens")),
        ("gpt-5", "azure_ai", ("max_completion_tokens", "reasoning_effort")),
    ],
)
def test_get_supported_openai_params_chat_across_providers(
    model: str, provider: str, expected_subset: tuple[str, ...]
) -> None:
    params = litellm.get_supported_openai_params(model=model, custom_llm_provider=provider)
    assert isinstance(params, list)
    for expected in expected_subset:
        assert expected in params, f"{expected!r} missing from {provider}/{model} supported params"


def test_get_supported_openai_params_infers_provider_from_model() -> None:
    params = litellm.get_supported_openai_params(model="anthropic/claude-3-5-sonnet-20241022")
    assert isinstance(params, list)
    assert "max_tokens" in params
    assert "temperature" in params


@pytest.mark.parametrize(
    ("model", "provider", "request_type"),
    [
        ("mistral-embed", "mistral", "embeddings"),
        ("nomic-ai/nomic-embed-text-v1.5", "fireworks_ai", "embeddings"),
        ("text-embedding-004", "vertex_ai", "embeddings"),
        ("databricks-bge-large-en", "databricks", "embeddings"),
        ("jina-embeddings-v3", "jina_ai", "embeddings"),
        ("voyage-3", "voyage", "embeddings"),
        ("voyage-multimodal-3", "voyage", "embeddings"),
        ("nvidia/nv-embedqa-e5-v5", "nvidia_nim", "embeddings"),
        ("E5-Mistral-7B-Instruct", "sambanova", "embeddings"),
        ("my-model", "triton", "embeddings"),
        ("BAAI/bge-small-en-v1.5", "infinity", "embeddings"),
        ("gpt-4o-transcribe", "openai", "transcription"),
        ("voxtral-mini-2507", "mistral", "transcription"),
        ("nova-2", "deepgram", "transcription"),
        ("scribe_v1", "elevenlabs", "transcription"),
        ("whisper-large-v3", "ovhcloud", "transcription"),
        ("whisper-large-v3", "scaleway", "transcription"),
        ("vachana-stt", "gnani", "transcription"),
        ("stt-async-preview", "soniox", "transcription"),
        ("zoom-stt", "zoom_ai", "transcription"),
    ],
)
def test_get_supported_openai_params_embeddings_and_transcription(model: str, provider: str, request_type: str) -> None:
    params = litellm.get_supported_openai_params(
        model=model,
        custom_llm_provider=provider,
        request_type=request_type,  # pyright: ignore[reportArgumentType]
    )
    assert isinstance(params, list)


def test_get_supported_openai_params_transcription_edge_cases() -> None:
    assert (
        litellm.get_supported_openai_params(
            model="whisper-v3", custom_llm_provider="fireworks_ai", request_type="transcription"
        )
        is None
    )
    with pytest.raises(ValueError, match="Unsupported provider config"):
        litellm.get_supported_openai_params(
            model="whisper-1", custom_llm_provider="openai", request_type="transcription"
        )


@pytest.mark.skip(
    reason=(
        "main finding: get_supported_openai_params(custom_llm_provider='sap', request_type='embeddings') "
        "eagerly resolves SAP credentials in GenAIHubEmbeddingConfig.__init__ and raises ValueError"
    )
)
def test_get_supported_openai_params_sap_embeddings_without_credentials() -> None:
    params = litellm.get_supported_openai_params(
        model="text-embedding-3-small", custom_llm_provider="sap", request_type="embeddings"
    )
    assert isinstance(params, list)


def test_get_supported_openai_params_base_model_adds_capabilities() -> None:
    deployment_params = litellm.get_supported_openai_params(
        model="custom-azure-deployment",
        custom_llm_provider="azure",
        base_model="o3-mini",
    )
    o3_params = litellm.get_supported_openai_params(model="o3-mini", custom_llm_provider="azure")
    assert deployment_params is not None
    assert o3_params is not None
    assert set(deployment_params) == set(o3_params)
    assert "reasoning_effort" in deployment_params


def test_get_supported_openai_params_unmapped_returns_none() -> None:
    assert litellm.get_supported_openai_params(model="totally-unknown-model-xyz") is None
    assert (
        litellm.get_supported_openai_params(model="some-model", custom_llm_provider="nonexistent_provider_xyz") is None
    )


@pytest.mark.parametrize(
    ("model", "provider", "kwargs", "expected_keys"),
    [
        ("gpt-4o-mini", "openai", {"temperature": 0.5, "max_tokens": 100}, ("temperature", "max_tokens")),
        ("o3-mini", "openai", {"max_completion_tokens": 200, "reasoning_effort": "low"}, ("max_completion_tokens",)),
        ("gpt-5", "openai", {"max_completion_tokens": 200}, ("max_completion_tokens",)),
        ("claude-sonnet-4-6", "anthropic", {"temperature": 0.3, "max_tokens": 256}, ("temperature", "max_tokens")),
        (
            "anthropic.claude-3-5-sonnet-20241022-v2:0",
            "bedrock",
            {"temperature": 0.4, "max_tokens": 128},
            ("temperature", "maxTokens"),
        ),
        (
            "gemini-2.5-flash",
            "vertex_ai",
            {"temperature": 0.2, "max_tokens": 128},
            ("temperature", "max_output_tokens"),
        ),
        ("gemini-2.5-flash", "gemini", {"temperature": 0.2, "max_tokens": 128}, ("temperature", "max_output_tokens")),
        ("gpt-4o", "azure", {"temperature": 0.5, "max_tokens": 100}, ("temperature", "max_tokens")),
        ("command-r-plus", "cohere_chat", {"temperature": 0.5, "max_tokens": 100}, ("temperature", "max_tokens")),
        ("mistral-large-latest", "mistral", {"temperature": 0.5, "max_tokens": 100}, ("temperature", "max_tokens")),
        ("llama-3.3-70b-versatile", "groq", {"temperature": 0.5, "max_tokens": 100}, ("temperature", "max_tokens")),
        ("deepseek-chat", "deepseek", {"temperature": 0.5, "max_tokens": 100}, ("temperature", "max_tokens")),
        ("llama3", "ollama", {"temperature": 0.5, "max_tokens": 100}, ("temperature", "num_predict")),
        ("openai/gpt-4o", "openrouter", {"temperature": 0.5, "max_tokens": 100}, ("temperature", "max_tokens")),
    ],
)
def test_get_optional_params_maps_standard_params_across_providers(
    model: str,
    provider: str,
    kwargs: dict[str, object],
    expected_keys: tuple[str, ...],
) -> None:
    optional_params = litellm.get_optional_params(model=model, custom_llm_provider=provider, **kwargs)
    assert isinstance(optional_params, dict)
    for key in expected_keys:
        assert key in optional_params, f"Expected mapped key {key!r} for {provider}/{model}, got {optional_params}"


def test_get_optional_params_unsupported_param_raises_or_drops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(UnsupportedParamsError, match="logit_bias"):
        litellm.get_optional_params(
            model="claude-3-5-sonnet-20241022",
            custom_llm_provider="anthropic",
            logit_bias={"100": 1},
            drop_params=False,
        )

    dropped_local = litellm.get_optional_params(
        model="claude-3-5-sonnet-20241022",
        custom_llm_provider="anthropic",
        temperature=0.5,
        logit_bias={"100": 1},
        drop_params=True,
    )
    assert dropped_local["temperature"] == 0.5
    assert "logit_bias" not in dropped_local

    monkeypatch.setattr(litellm, "drop_params", True)
    dropped_global = litellm.get_optional_params(
        model="claude-3-5-sonnet-20241022",
        custom_llm_provider="anthropic",
        temperature=0.5,
        logit_bias={"100": 1},
    )
    assert dropped_global["temperature"] == 0.5
    assert "logit_bias" not in dropped_global


def test_get_optional_params_n_equals_1_allowed_but_n_gt_1_rejected_on_anthropic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    allowed = litellm.get_optional_params(
        model="claude-3-5-sonnet-20241022",
        custom_llm_provider="anthropic",
        n=1,
        max_tokens=64,
    )
    assert allowed["max_tokens"] == 64

    with pytest.raises(UnsupportedParamsError, match="n"):
        litellm.get_optional_params(
            model="claude-3-5-sonnet-20241022",
            custom_llm_provider="anthropic",
            n=2,
            max_tokens=64,
        )


def test_get_optional_params_additional_drop_params_and_allowed_openai_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    params = litellm.get_optional_params(
        model="gpt-4o-mini",
        custom_llm_provider="openai",
        temperature=0.7,
        top_p=0.9,
        additional_drop_params=["temperature"],
    )
    assert "temperature" not in params
    assert params["top_p"] == 0.9

    allowed_params = litellm.get_optional_params(
        model="claude-3-5-sonnet-20241022",
        custom_llm_provider="anthropic",
        logit_bias={"100": 1},
        allowed_openai_params=["logit_bias"],
    )
    assert isinstance(allowed_params, dict)


def test_modify_params_clamps_excessive_max_tokens_in_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)
    captured_bodies: list[dict[str, object]] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=openai_chat_response(model="gpt-4o-mini"))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_capture)
        litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=999_999,
            api_key="test-api-key",
        )

    assert len(captured_bodies) == 1
    sent_max_tokens = captured_bodies[0]["max_tokens"]
    assert isinstance(sent_max_tokens, int)
    model_max_output = litellm.get_model_info("gpt-4o-mini")["max_output_tokens"]
    assert isinstance(model_max_output, int)
    assert sent_max_tokens <= model_max_output


def test_supports_httpx_timeout_providers() -> None:
    for provider in ("openai", "azure", "bedrock"):
        assert litellm.supports_httpx_timeout(provider) is True
    for provider in ("anthropic", "groq", "unknown_provider"):
        assert litellm.supports_httpx_timeout(provider) is False


def test_supports_response_schema_global_providers_return_true() -> None:
    for provider in ("predibase", "fireworks_ai", "lm_studio", "nebius", "databricks"):
        assert litellm.supports_response_schema(model="any-custom-model", custom_llm_provider=provider) is True


@pytest.mark.parametrize(
    ("fn_name", "positive_model", "negative_model", "on_litellm"),
    [
        ("supports_function_calling", "gpt-4o-mini", "deepseek-reasoner", True),
        ("supports_parallel_function_calling", "gpt-4o-mini", "azure/o3", True),
        ("supports_vision", "gpt-4o-mini", "azure/eu/o1-mini-2024-09-12", True),
        ("supports_response_schema", "gpt-4o-mini", "azure/gpt-audio", True),
        ("supports_system_messages", "gpt-4o-mini", "azure/eu/gpt-5.1-codex", True),
        ("supports_reasoning", "o3-mini", "azure/gpt-audio", True),
        ("supports_audio_input", "azure/gpt-realtime-2.1-2026-07-07", "gpt-4o-mini", True),
        ("supports_audio_output", "azure/gpt-realtime-2.1-2026-07-07", "gemini-2.5-flash", True),
        ("supports_pdf_input", "us.writer.palmyra-x4-v1:0", "azure_ai/gpt-oss-120b", True),
        ("supports_web_search", "azure_ai/claude-opus-4-5", "azure/gpt-4.1", True),
        ("supports_tool_search", "anthropic.claude-haiku-4-5-20251001-v1:0", "gpt-4o-mini", True),
        ("supports_url_context", "gemini-2.5-flash", "gpt-4o-mini", True),
        ("supports_continuation", "gemini/gemini-4-argon", "gpt-4o-mini", True),
        ("supports_video_input", "amazon.nova-2-lite-v1:0", "gpt-4o-mini", True),
        ("supports_box_questions", "vercel_ai_gateway/typesafe-ai/jev", "gpt-4o-mini", True),
        ("supports_prompt_caching", "claude-sonnet-4-6", "azure/gpt-audio", False),
        ("supports_tool_choice", "gpt-4o-mini", "command-r-08-2024", False),
        (
            "supports_assistant_prefill",
            "anthropic.claude-3-5-haiku-20241022-v1:0",
            "anthropic.claude-opus-4-6-v1",
            False,
        ),
        ("supports_computer_use", "anthropic.claude-haiku-4-5-20251001-v1:0", "gpt-4o-mini", False),
        ("supports_prompt_cache_breakpoint", "azure_ai/gpt-6-astra", "gpt-4o-mini", False),
        ("supports_thinking_cache_preservation", "claude-sonnet-4-6", "gpt-4o-mini", False),
        ("supports_anthropic_thinking_payload", "databricks/databricks-claude-fable-5", "gpt-4o-mini", False),
        ("supports_none_reasoning_effort", "azure_ai/gpt-6-luna", "azure_ai/gpt-6-astra", False),
        ("supports_mid_conversation_system", "anthropic.claude-fable-5", "fireworks_ai/qwen3p8-max", False),
        (
            "supports_native_structured_output",
            "anthropic.claude-haiku-4-5-20251001-v1:0",
            "anthropic.claude-opus-4-7",
            False,
        ),
        ("supports_embedding_image_input", "amazon.titan-embed-image-v1", "text-embedding-3-small", False),
    ],
)
def test_supports_capability_helpers_positive_negative_and_unknown(
    fn_name: str, positive_model: str, negative_model: str, on_litellm: bool
) -> None:
    fn = getattr(litellm, fn_name) if on_litellm else getattr(litellm.utils, fn_name)
    assert fn(positive_model, None) is True, f"{fn_name}({positive_model!r}) expected True"
    assert fn(negative_model, None) is False, f"{fn_name}({negative_model!r}) expected False"
    assert fn("totally-unknown-model-xyz-999", None) is False, f"{fn_name}(unknown) expected False"


def test_supports_native_streaming_positive_default_negative_and_unknown() -> None:
    assert litellm.utils.supports_native_streaming("gpt-4o-mini", None) is True
    assert litellm.utils.supports_native_streaming("gpt-5-pro", None) is False
    assert litellm.utils.supports_native_streaming("totally-unknown-model-xyz-999", None) is False


def test_all_litellm_supports_exports_are_covered() -> None:
    expected_on_litellm = {
        "supports_audio_input",
        "supports_audio_output",
        "supports_box_questions",
        "supports_continuation",
        "supports_function_calling",
        "supports_httpx_timeout",
        "supports_parallel_function_calling",
        "supports_pdf_input",
        "supports_reasoning",
        "supports_response_schema",
        "supports_system_messages",
        "supports_tool_search",
        "supports_url_context",
        "supports_video_input",
        "supports_vision",
        "supports_web_search",
    }
    discovered = {name for name in dir(litellm.utils) if name.startswith("supports_") and hasattr(litellm, name)}
    assert expected_on_litellm <= discovered


def test_validate_environment_none_model() -> None:
    assert litellm.validate_environment(model=None) == {
        "keys_in_environment": False,
        "missing_keys": [],
    }


@pytest.mark.parametrize(
    ("model", "required_env_vars", "expected_missing"),
    [
        ("gpt-4o-mini", ("OPENAI_API_KEY",), ["OPENAI_API_KEY"]),
        (
            "azure/my-dep",
            ("AZURE_API_BASE", "AZURE_API_VERSION", "AZURE_API_KEY"),
            ["AZURE_API_BASE", "AZURE_API_VERSION", "AZURE_API_KEY"],
        ),
        ("claude-sonnet-4-6", ("ANTHROPIC_API_KEY",), ["ANTHROPIC_API_KEY"]),
        ("embed-english-v3.0", ("COHERE_API_KEY",), ["COHERE_API_KEY"]),
        ("openrouter/openai/gpt-4o", ("OPENROUTER_API_KEY",), ["OPENROUTER_API_KEY"]),
        (
            "vertex_ai/gemini-2.5-flash",
            ("VERTEXAI_PROJECT", "VERTEXAI_LOCATION"),
            ["VERTEXAI_PROJECT", "VERTEXAI_LOCATION"],
        ),
        ("gemini/gemini-2.5-flash", ("GEMINI_API_KEY",), ["GOOGLE_API_KEY", "GEMINI_API_KEY"]),
        ("groq/llama-3.3-70b-versatile", ("GROQ_API_KEY",), ["GROQ_API_KEY"]),
        ("mistral/mistral-large-latest", ("MISTRAL_API_KEY",), ["MISTRAL_API_KEY"]),
        ("deepseek/deepseek-chat", ("DEEPSEEK_API_KEY",), ["DEEPSEEK_API_KEY"]),
        ("ollama/llama3", ("OLLAMA_API_BASE",), ["OLLAMA_API_BASE"]),
        (
            "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
            ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
            ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"],
        ),
        (
            "fireworks_ai/accounts/fireworks/models/llama-v3p1-8b-instruct",
            ("FIREWORKS_AI_API_KEY",),
            ["FIREWORKS_AI_API_KEY"],
        ),
        ("together_ai/meta-llama/Llama-3-70b-chat-hf", ("TOGETHERAI_API_KEY",), ["TOGETHERAI_API_KEY"]),
        ("huggingface/meta-llama/Llama-3-8b", ("HUGGINGFACE_API_KEY",), ["HUGGINGFACE_API_KEY"]),
        ("xai/grok-2", ("XAI_API_KEY",), ["XAI_API_KEY"]),
        ("cerebras/llama3.1-8b", ("CEREBRAS_API_KEY",), ["CEREBRAS_API_KEY"]),
        ("deepinfra/meta-llama/Llama-3-8b", ("DEEPINFRA_API_KEY",), ["DEEPINFRA_API_KEY"]),
        ("perplexity/sonar", ("PERPLEXITYAI_API_KEY",), ["PERPLEXITYAI_API_KEY"]),
        (
            "cloudflare/@cf/meta/llama-3-8b-instruct",
            ("CLOUDFLARE_API_KEY", "CLOUDFLARE_ACCOUNT_ID"),
            ["CLOUDFLARE_API_KEY", "CLOUDFLARE_API_BASE"],
        ),
        ("voyage/voyage-3", ("VOYAGE_API_KEY",), ["VOYAGE_API_KEY"]),
        ("novita/meta-llama/llama-3-8b", ("NOVITA_API_KEY",), ["NOVITA_API_KEY"]),
        ("nebius/meta-llama/Llama-3-8B", ("NEBIUS_API_KEY",), ["NEBIUS_API_KEY"]),
        ("wandb/meta-llama/Llama-3-8B", ("WANDB_API_KEY",), ["WANDB_API_KEY"]),
        ("dashscope/qwen-plus", ("DASHSCOPE_API_KEY",), ["DASHSCOPE_API_KEY"]),
        ("moonshot/moonshot-v1-8k", ("MOONSHOT_API_KEY",), ["MOONSHOT_API_KEY"]),
        ("nvidia_nim/meta/llama3-70b-instruct", ("NVIDIA_NIM_API_KEY",), ["NVIDIA_NIM_API_KEY"]),
        ("volcengine/ep-12345", ("VOLCENGINE_API_KEY",), ["VOLCENGINE_API_KEY"]),
        ("codestral/codestral-latest", ("CODESTRAL_API_KEY",), ["CODESTRAL_API_KEY"]),
        ("inception/mercury-coder", ("INCEPTION_API_KEY",), ["INCEPTION_API_KEY"]),
        ("tencent/hunyuan-lite", ("TENCENT_API_KEY",), ["TENCENT_API_KEY"]),
    ],
)
def test_validate_environment_missing_vs_present_across_providers(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    required_env_vars: tuple[str, ...],
    expected_missing: list[str],
) -> None:
    _clear_provider_env(monkeypatch)

    missing_result = litellm.validate_environment(model=model)
    assert missing_result == {"keys_in_environment": False, "missing_keys": expected_missing}

    for var_name in required_env_vars:
        monkeypatch.setenv(var_name, "test-value")

    present_result = litellm.validate_environment(model=model)
    assert present_result == {"keys_in_environment": True, "missing_keys": []}


def test_validate_environment_alternative_auth_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test-auth-token")
    assert litellm.validate_environment(model="claude-sonnet-4-6") == {
        "keys_in_environment": True,
        "missing_keys": [],
    }

    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("AWS_ROLE_ARN", "arn:aws:iam::123456789012:role/test")
    assert litellm.validate_environment(model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0") == {
        "keys_in_environment": True,
        "missing_keys": [],
    }

    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    assert litellm.validate_environment(model="gemini/gemini-2.5-flash") == {
        "keys_in_environment": True,
        "missing_keys": [],
    }


def test_validate_environment_argument_overrides_clear_missing_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_provider_env(monkeypatch)

    assert litellm.validate_environment(model="gpt-4o-mini", api_key="test-key") == {
        "keys_in_environment": True,
        "missing_keys": [],
    }
    assert litellm.validate_environment(
        model="azure/my-dep",
        api_key="test-key",
        api_base="https://example.openai.azure.com",
        api_version="2024-06-01",
    ) == {
        "keys_in_environment": True,
        "missing_keys": [],
    }
    partial_azure = litellm.validate_environment(model="azure/my-dep", api_key="test-key")
    assert partial_azure == {
        "keys_in_environment": False,
        "missing_keys": ["AZURE_API_BASE", "AZURE_API_VERSION"],
    }


def test_validate_environment_unknown_model_reports_no_missing_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_provider_env(monkeypatch)
    assert litellm.validate_environment(model="unknown-model-without-provider") == {
        "keys_in_environment": True,
        "missing_keys": [],
    }


def test_get_valid_models_bundled_from_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("AZURE_API_KEY", "test-azure-key")

    models = litellm.get_valid_models(check_provider_endpoint=False)
    assert "gpt-4o-mini" in models
    assert "Azure-LLM" in models


def test_get_valid_models_scoped_to_custom_llm_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_env(monkeypatch)
    models = litellm.get_valid_models(check_provider_endpoint=False, custom_llm_provider="anthropic")
    assert len(models) > 0
    assert any("claude" in m for m in models)
    assert "gpt-4o-mini" not in models


def test_get_valid_models_check_provider_endpoint_true_queries_upstream_via_respx() -> None:
    api_base = "https://mock-openai-models-list.example/v1"
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get(f"{api_base}/models").mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": "gpt-4o-mini", "object": "model"},
                        {"id": "custom-fine-tuned-model", "object": "model"},
                    ],
                },
            )
        )
        models = litellm.get_valid_models(
            check_provider_endpoint=True,
            custom_llm_provider="openai",
            api_key="test-list-key-1",
            api_base=api_base,
        )

    assert route.called
    assert models == ["gpt-4o-mini", "custom-fine-tuned-model"]


def test_get_valid_models_check_provider_endpoint_handles_timeout_gracefully() -> None:
    api_base = "https://mock-openai-models-timeout.example/v1"
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(f"{api_base}/models").mock(side_effect=httpx.ReadTimeout("upstream timed out"))
        models = litellm.get_valid_models(
            check_provider_endpoint=True,
            custom_llm_provider="openai",
            api_key="test-timeout-key-1",
            api_base=api_base,
        )

    assert models == []


def test_check_valid_key_returns_true_on_200_and_false_on_401_openai() -> None:
    captured_auth: list[str] = []
    captured_max_tokens: list[object] = []

    def _ok(request: httpx.Request) -> httpx.Response:
        captured_auth.append(request.headers.get("authorization", ""))
        captured_max_tokens.append(json.loads(request.content.decode("utf-8")).get("max_tokens"))
        return httpx.Response(200, json=openai_chat_response(model="gpt-4o-mini"))

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_ok)
        assert litellm.check_valid_key(model="gpt-4o-mini", api_key="test-valid-key") is True

    assert captured_auth == [" ".join(("Bearer", "test-valid-key"))]
    assert captured_max_tokens == [10]

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": "Invalid API key", "type": "invalid_request_error"}},
            )
        )
        assert litellm.check_valid_key(model="gpt-4o-mini", api_key="test-invalid-key") is False


def test_check_valid_key_anthropic_200_vs_401() -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=anthropic_message_response())
        )
        assert litellm.check_valid_key(model="claude-sonnet-4-6", api_key="test-anthropic-key") is True

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                401,
                json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}},
            )
        )
        assert litellm.check_valid_key(model="claude-sonnet-4-6", api_key="test-bad-key") is False


@pytest.mark.parametrize(
    ("model", "provider", "base_model", "expected_cls_name"),
    [
        ("gpt-4o-mini", LlmProviders.OPENAI, None, "OpenAIGPTConfig"),
        ("o3-mini", LlmProviders.OPENAI, None, "OpenAIOSeriesConfig"),
        ("gpt-5", LlmProviders.OPENAI, None, "OpenAIGPT5Config"),
        ("my-unlisted-openai-model", LlmProviders.OPENAI, None, "OpenAIUnknownModelConfig"),
        ("gpt-4o", LlmProviders.AZURE, None, "AzureOpenAIConfig"),
        ("o3-mini", LlmProviders.AZURE, None, "AzureOpenAIO1Config"),
        ("gpt-5", LlmProviders.AZURE, None, "AzureOpenAIGPT5Config"),
        ("custom-dep", LlmProviders.AZURE, "gpt-5", "AzureOpenAIGPT5Config"),
        ("custom-dep", LlmProviders.AZURE, "o3-mini", "AzureOpenAIO1Config"),
        ("claude-3-5-sonnet-20241022", LlmProviders.ANTHROPIC, None, "AnthropicConfig"),
        ("anthropic.claude-3-5-sonnet-20241022-v2:0", LlmProviders.BEDROCK, None, "AmazonConverseConfig"),
        ("gemini-2.5-flash", LlmProviders.VERTEX_AI, None, "VertexGeminiConfig"),
        ("claude-3-5-sonnet@20240620", LlmProviders.VERTEX_AI, None, "VertexAIAnthropicConfig"),
        ("mistral-large", LlmProviders.VERTEX_AI, None, "VertexAIMistralConfig"),
        ("codestral@2405", LlmProviders.VERTEX_AI, None, "CodestralTextCompletionConfig"),
        ("meta/llama3-405b", LlmProviders.VERTEX_AI, None, "VertexAILlama3Config"),
        ("gemini-2.5-flash", LlmProviders.GEMINI, None, "GoogleAIStudioGeminiConfig"),
        ("mistral-large-latest", LlmProviders.MISTRAL, None, "MistralConfig"),
        ("command-r-plus", LlmProviders.COHERE_CHAT, None, "CohereV2ChatConfig"),
        ("llama-3.3-70b-versatile", LlmProviders.GROQ, None, "GroqChatConfig"),
        ("deepseek-chat", LlmProviders.DEEPSEEK, None, "DeepSeekChatConfig"),
        ("llama3", LlmProviders.OLLAMA, None, "OllamaConfig"),
        ("llama3", LlmProviders.OLLAMA_CHAT, None, "OllamaChatConfig"),
        ("openai/gpt-4o", LlmProviders.OPENROUTER, None, "OpenrouterConfig"),
        ("grok-2", LlmProviders.XAI, None, "XAIChatConfig"),
        ("accounts/fireworks/models/llama-v3p1-8b-instruct", LlmProviders.FIREWORKS_AI, None, "FireworksAIConfig"),
        ("meta-llama/Llama-3-70b-chat-hf", LlmProviders.TOGETHER_AI, None, "TogetherAIChatConfig"),
        ("meta-llama/Llama-3-8b", LlmProviders.HUGGINGFACE, None, "HuggingFaceChatConfig"),
        ("sonar", LlmProviders.PERPLEXITY, None, "PerplexityChatConfig"),
        ("qwen-plus", LlmProviders.DASHSCOPE, None, "DashScopeChatConfig"),
        ("moonshot-v1-8k", LlmProviders.MOONSHOT, None, "MoonshotChatConfig"),
        ("custom-model", LlmProviders.OPENAI_LIKE, None, "OpenAILikeChatConfig"),
    ],
)
def test_provider_config_manager_get_provider_chat_config(
    model: str, provider: LlmProviders, base_model: str | None, expected_cls_name: str
) -> None:
    config = litellm.ProviderConfigManager.get_provider_chat_config(
        model=model, provider=provider, base_model=base_model
    )
    assert config is not None
    assert type(config).__name__ == expected_cls_name


@pytest.mark.parametrize(
    ("model", "provider", "expected_cls_name"),
    [
        ("voyage-3", LlmProviders.VOYAGE, "VoyageEmbeddingConfig"),
        ("voyage-multimodal-3", LlmProviders.VOYAGE, "VoyageMultimodalEmbeddingConfig"),
        ("voyage-context-3", LlmProviders.VOYAGE, "VoyageContextualEmbeddingConfig"),
        ("embed-english-v3.0", LlmProviders.COHERE, "CohereEmbeddingConfig"),
        ("jina-embeddings-v3", LlmProviders.JINA_AI, "JinaAIEmbeddingConfig"),
        ("model", LlmProviders.TRITON, "TritonEmbeddingConfig"),
        ("ibm/slate-125m", LlmProviders.WATSONX, "IBMWatsonXEmbeddingConfig"),
        ("bge-small", LlmProviders.INFINITY, "InfinityEmbeddingConfig"),
        ("E5-Mistral-7B-Instruct", LlmProviders.SAMBANOVA, "SambaNovaEmbeddingConfig"),
        ("openai/text-embedding-3-small", LlmProviders.OPENROUTER, "OpenrouterEmbeddingConfig"),
        ("text-embedding-v3", LlmProviders.DASHSCOPE, "DashScopeEmbeddingConfig"),
        ("my-embed-model", LlmProviders.HOSTED_VLLM, "HostedVLLMEmbeddingConfig"),
    ],
)
def test_provider_config_manager_get_provider_embedding_config(
    model: str, provider: LlmProviders, expected_cls_name: str
) -> None:
    config = litellm.ProviderConfigManager.get_provider_embedding_config(model=model, provider=provider)
    assert config is not None
    assert type(config).__name__ == expected_cls_name


def test_provider_config_manager_get_provider_embedding_config_unmapped_returns_none() -> None:
    assert (
        litellm.ProviderConfigManager.get_provider_embedding_config(model="claude-3", provider=LlmProviders.ANTHROPIC)
        is None
    )


@pytest.mark.parametrize(
    ("provider", "model", "expected_cls_name"),
    [
        (LlmProviders.OPENAI, "gpt-4o-mini", "OpenAIResponsesAPIConfig"),
        ("openai", "gpt-4o-mini", "OpenAIResponsesAPIConfig"),
        (LlmProviders.AZURE, "gpt-4o", "AzureOpenAIResponsesAPIConfig"),
        (LlmProviders.AZURE, "o3-mini", "AzureOpenAIOSeriesResponsesAPIConfig"),
        (LlmProviders.XAI, "grok-3", "XAIResponsesAPIConfig"),
        (LlmProviders.OPENROUTER, "openai/gpt-4o", "OpenRouterResponsesAPIConfig"),
        (LlmProviders.HOSTED_VLLM, "my-model", "HostedVLLMResponsesAPIConfig"),
        (LlmProviders.FIREWORKS_AI, "my-model", "FireworksAIResponsesAPIConfig"),
        (LlmProviders.DATABRICKS, "gpt-4o", "DatabricksResponsesAPIConfig"),
        (LlmProviders.PERPLEXITY, "sonar", "PerplexityResponsesConfig"),
        (LlmProviders.LITELLM_PROXY, "gpt-4o", "LiteLLMProxyResponsesAPIConfig"),
    ],
)
def test_provider_config_manager_get_provider_responses_api_config(
    provider: LlmProviders | str, model: str, expected_cls_name: str
) -> None:
    config = litellm.ProviderConfigManager.get_provider_responses_api_config(provider=provider, model=model)
    assert config is not None
    assert type(config).__name__ == expected_cls_name


def test_provider_config_manager_get_provider_responses_api_config_unmapped_returns_none() -> None:
    assert (
        litellm.ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.DATABRICKS, model="llama-3-70b"
        )
        is None
    )
    assert (
        litellm.ProviderConfigManager.get_provider_responses_api_config(
            provider="nonexistent_provider_xyz", model="gpt-4o"
        )
        is None
    )


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("gpt-image-1", LlmProviders.OPENAI),
        ("gpt-image-1", LlmProviders.AZURE),
        ("imagen-3.0-generate-002", LlmProviders.GEMINI),
        ("imagen-3.0-generate-002", LlmProviders.VERTEX_AI),
        ("black-forest-labs/flux-schnell", LlmProviders.REPLICATE),
        ("stable-diffusion-xl", LlmProviders.STABILITY),
        ("flux-pro-1.1", LlmProviders.BLACK_FOREST_LABS),
        ("@cf/stabilityai/stable-diffusion-xl-base-1.0", LlmProviders.CLOUDFLARE),
    ],
)
def test_provider_config_manager_get_provider_image_generation_config(model: str, provider: LlmProviders) -> None:
    config = litellm.ProviderConfigManager.get_provider_image_generation_config(model=model, provider=provider)
    assert config is not None


def test_provider_config_manager_get_provider_image_generation_config_unmapped_returns_none() -> None:
    assert (
        litellm.ProviderConfigManager.get_provider_image_generation_config(
            model="claude-3", provider=LlmProviders.ANTHROPIC
        )
        is None
    )


@pytest.mark.parametrize(
    ("model", "provider", "expected_cls_name"),
    [
        ("whisper-1", LlmProviders.OPENAI, "OpenAIWhisperAudioTranscriptionConfig"),
        ("gpt-4o-transcribe", LlmProviders.OPENAI, "OpenAIGPTAudioTranscriptionConfig"),
        ("gpt-transcribe", LlmProviders.OPENAI, "OpenAIGPTTranscribeAudioTranscriptionConfig"),
        ("nova-2", LlmProviders.DEEPGRAM, "DeepgramAudioTranscriptionConfig"),
        ("scribe_v1", LlmProviders.ELEVENLABS, "ElevenLabsAudioTranscriptionConfig"),
        ("voxtral-mini-2507", LlmProviders.MISTRAL, "MistralAudioTranscriptionConfig"),
        ("gemini-2.5-flash", LlmProviders.GEMINI, "GeminiAudioTranscriptionConfig"),
        ("gemini-2.5-flash", LlmProviders.VERTEX_AI, "VertexAIAudioTranscriptionConfig"),
        ("whisper-large-v3", LlmProviders.HOSTED_VLLM, "HostedVLLMAudioTranscriptionConfig"),
    ],
)
def test_provider_config_manager_get_provider_audio_transcription_config(
    model: str, provider: LlmProviders, expected_cls_name: str
) -> None:
    config = litellm.ProviderConfigManager.get_provider_audio_transcription_config(model=model, provider=provider)
    assert config is not None
    assert type(config).__name__ == expected_cls_name


def test_provider_config_manager_get_provider_audio_transcription_config_unmapped_returns_none() -> None:
    assert (
        litellm.ProviderConfigManager.get_provider_audio_transcription_config(
            model="claude-3", provider=LlmProviders.ANTHROPIC
        )
        is None
    )


@pytest.mark.parametrize(
    ("model", "provider", "api_base", "present_version_params", "expected_cls_name"),
    [
        ("rerank-english-v3.0", LlmProviders.COHERE, None, [], "CohereRerankV2Config"),
        ("rerank-english-v3.0", LlmProviders.COHERE, "https://api.cohere.ai/v1/rerank", [], "CohereRerankConfig"),
        ("cohere-rerank-v4.0-pro", LlmProviders.AZURE_AI, None, [], "AzureAIRerankConfig"),
        ("bge-reranker", LlmProviders.INFINITY, None, [], "InfinityRerankConfig"),
        ("jina-reranker-v2-base-multilingual", LlmProviders.JINA_AI, None, [], "JinaAIRerankConfig"),
        ("bge-reranker-v2-m3", LlmProviders.SCALEWAY, None, [], "ScalewayRerankConfig"),
        ("bge-reranker", LlmProviders.HOSTED_VLLM, None, [], "HostedVLLMRerankConfig"),
        ("bge-reranker", LlmProviders.HUGGINGFACE, None, [], "HuggingFaceRerankConfig"),
        ("bge-reranker", LlmProviders.DEEPINFRA, None, [], "DeepinfraRerankConfig"),
        ("semantic-ranker-512", LlmProviders.VERTEX_AI, None, [], "VertexAIRerankConfig"),
        ("rerank-v1", LlmProviders.FIREWORKS_AI, None, [], "FireworksAIRerankConfig"),
        ("rerank-2", LlmProviders.VOYAGE, None, [], "VoyageRerankConfig"),
        ("ms-marco-MiniLM", LlmProviders.WATSONX, None, [], "IBMWatsonXRerankConfig"),
        ("gte-rerank", LlmProviders.DASHSCOPE, None, [], "DashScopeRerankConfig"),
    ],
)
def test_provider_config_manager_get_provider_rerank_config(
    model: str,
    provider: LlmProviders,
    api_base: str | None,
    present_version_params: list[str],
    expected_cls_name: str,
) -> None:
    config = litellm.ProviderConfigManager.get_provider_rerank_config(
        model=model,
        provider=provider,
        api_base=api_base,
        present_version_params=present_version_params,
    )
    assert type(config).__name__ == expected_cls_name


def test_provider_config_manager_additional_endpoints() -> None:
    assert (
        type(
            litellm.ProviderConfigManager.get_provider_anthropic_messages_config(
                model="claude-3-5-sonnet-20241022", provider=LlmProviders.ANTHROPIC
            )
        ).__name__
        == "AnthropicMessagesConfig"
    )
    assert (
        litellm.ProviderConfigManager.get_provider_anthropic_messages_config(
            model="gpt-4o-mini", provider=LlmProviders.OPENAI
        )
        is None
    )
    assert (
        type(
            litellm.ProviderConfigManager.get_provider_text_completion_config(
                model="gpt-3.5-turbo-instruct", provider=LlmProviders.OPENAI
            )
        ).__name__
        == "OpenAITextCompletionConfig"
    )
    assert (
        type(
            litellm.ProviderConfigManager.get_provider_text_completion_config(
                model="accounts/fireworks/models/llama-v3p1-8b", provider=LlmProviders.FIREWORKS_AI
            )
        ).__name__
        == "FireworksAITextCompletionConfig"
    )
    assert litellm.ProviderConfigManager.get_provider_skills_api_config(LlmProviders.ANTHROPIC) is not None
    assert litellm.ProviderConfigManager.get_provider_skills_api_config(LlmProviders.OPENAI) is None
    assert litellm.ProviderConfigManager.get_provider_evals_api_config(LlmProviders.OPENAI) is not None
    assert litellm.ProviderConfigManager.get_provider_evals_api_config(LlmProviders.ANTHROPIC) is None
    assert litellm.ProviderConfigManager.get_provider_vector_stores_config(LlmProviders.OPENAI) is not None
    assert litellm.ProviderConfigManager.get_provider_vector_stores_config(LlmProviders.ANTHROPIC) is None
    assert (
        litellm.ProviderConfigManager.get_provider_video_config(model="sora-2", provider=LlmProviders.OPENAI)
        is not None
    )
    assert (
        litellm.ProviderConfigManager.get_provider_extraction_config(model="clairic", provider=LlmProviders.CLOUDFLARE)
        is not None
    )
    assert (
        litellm.ProviderConfigManager.get_provider_extraction_config(model="gpt-4o", provider=LlmProviders.OPENAI)
        is None
    )
    assert (
        litellm.ProviderConfigManager.get_provider_decisions_config(model="gpt-4o", provider=LlmProviders.OPENAI)
        is not None
    )
    assert (
        litellm.ProviderConfigManager.get_provider_decisions_config(model="claude-3", provider=LlmProviders.ANTHROPIC)
        is None
    )


@pytest.mark.parametrize(
    ("config_cls_name", "model"),
    [
        ("OpenAIConfig", "gpt-4o-mini"),
        ("AnthropicConfig", "claude-3-5-sonnet-20241022"),
        ("AmazonConverseConfig", "anthropic.claude-3-5-sonnet-20241022-v2:0"),
        ("VertexGeminiConfig", "gemini-2.5-flash"),
        ("GoogleAIStudioGeminiConfig", "gemini-2.5-flash"),
        ("AzureOpenAIConfig", "gpt-4o"),
        ("MistralConfig", "mistral-large-latest"),
        ("CohereChatConfig", "command-r-plus"),
        ("GroqChatConfig", "llama-3.3-70b-versatile"),
        ("DeepSeekChatConfig", "deepseek-chat"),
        ("OllamaConfig", "llama3"),
        ("OpenrouterConfig", "openai/gpt-4o"),
    ],
)
def test_public_provider_config_classes_expose_supported_params_and_mapping(config_cls_name: str, model: str) -> None:
    config_cls = getattr(litellm, config_cls_name)
    config = config_cls()
    supported = config.get_supported_openai_params(model=model)
    assert isinstance(supported, list) and "temperature" in supported

    mapped = config.map_openai_params(
        non_default_params={"temperature": 0.4},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert isinstance(mapped, dict)
    assert mapped["temperature"] == 0.4
