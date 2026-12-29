import json
import math
import re
from pathlib import Path
from typing import Final, Literal

import pytest
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm import completion, get_llm_provider
from litellm.llms.dashscope.chat.transformation import DashScopeChatConfig
from litellm.llms.dashscope.common_utils import missing_dashscope_family_key_message
from litellm.llms.dashscope.embed.transformation import DashScopeEmbeddingConfig
from litellm.llms.dashscope.image_generation.transformation import (
    DashScopeImageGenerationConfig,
)
from litellm.llms.dashscope.qwen_ai_platform import (
    QWEN_AI_PLATFORM_API_BASE,
    QWEN_AI_PLATFORM_IMAGE_API_BASE,
    QWEN_AI_PLATFORM_RERANK_API_BASE,
    QwenAIPlatformChatConfig,
    QwenAIPlatformEmbeddingConfig,
    QwenAIPlatformImageGenerationConfig,
    QwenAIPlatformRerankConfig,
)
from litellm.llms.dashscope.qwencloud import (
    QWENCLOUD_API_BASE,
    QWENCLOUD_IMAGE_API_BASE,
    QWENCLOUD_RERANK_API_BASE,
    QwenCloudChatConfig,
    QwenCloudEmbeddingConfig,
    QwenCloudImageGenerationConfig,
    QwenCloudRerankConfig,
)
from litellm.llms.dashscope.rerank.transformation import DashScopeRerankConfig
from litellm.types.utils import LlmProviders, Usage
from litellm.utils import ProviderConfigManager
from contextlib import nullcontext
from datetime import datetime
from litellm._internal_context import pinned_billing_time


def dashscope_cost_per_token(
    model: str,
    usage: Usage,
    custom_llm_provider: str = "dashscope",
    current_time: datetime | None = None,
    service_tier: str | None = None,
) -> tuple[float, float]:
    with pinned_billing_time(current_time) if current_time is not None else nullcontext():
        return litellm.cost_per_token(
            model=model, custom_llm_provider=custom_llm_provider, usage_object=usage, service_tier=service_tier
        )


DASHSCOPE_FAMILY_ENV_VARS = [
    "DASHSCOPE_API_KEY",
    "DASHSCOPE_API_BASE",
    "DASHSCOPE_API_BASE_RERANK",
    "DASHSCOPE_API_BASE_IMAGE",
    "QWENCLOUD_API_KEY",
    "QWENCLOUD_API_BASE",
    "QWENCLOUD_API_BASE_RERANK",
    "QWENCLOUD_API_BASE_IMAGE",
    "QWEN_AI_PLATFORM_API_KEY",
    "QWEN_AI_PLATFORM_API_BASE",
    "QWEN_AI_PLATFORM_API_BASE_RERANK",
    "QWEN_AI_PLATFORM_API_BASE_IMAGE",
]


class BrandCase(TypedDict):
    provider: ReadOnly[str]
    display_name: ReadOnly[str]
    enum: ReadOnly[LlmProviders]
    key_env: ReadOnly[str]
    base_env: ReadOnly[str]
    default_base: ReadOnly[str]
    default_rerank_base: ReadOnly[str]
    default_image_base: ReadOnly[str]
    chat_config: ReadOnly[type[DashScopeChatConfig]]
    embedding_config: ReadOnly[type[DashScopeEmbeddingConfig]]
    rerank_config: ReadOnly[type[DashScopeRerankConfig]]
    image_config: ReadOnly[type[DashScopeImageGenerationConfig]]


BRAND_CASES = [
    pytest.param(
        {
            "provider": "qwencloud",
            "display_name": "QwenCloud",
            "enum": LlmProviders.QWENCLOUD,
            "key_env": "QWENCLOUD_API_KEY",
            "base_env": "QWENCLOUD_API_BASE",
            "default_base": QWENCLOUD_API_BASE,
            "default_rerank_base": QWENCLOUD_RERANK_API_BASE,
            "default_image_base": QWENCLOUD_IMAGE_API_BASE,
            "chat_config": QwenCloudChatConfig,
            "embedding_config": QwenCloudEmbeddingConfig,
            "rerank_config": QwenCloudRerankConfig,
            "image_config": QwenCloudImageGenerationConfig,
        },
        id="qwencloud",
    ),
    pytest.param(
        {
            "provider": "qwen_ai_platform",
            "display_name": "Qianwen AI Platform",
            "enum": LlmProviders.QWEN_AI_PLATFORM,
            "key_env": "QWEN_AI_PLATFORM_API_KEY",
            "base_env": "QWEN_AI_PLATFORM_API_BASE",
            "default_base": QWEN_AI_PLATFORM_API_BASE,
            "default_rerank_base": QWEN_AI_PLATFORM_RERANK_API_BASE,
            "default_image_base": QWEN_AI_PLATFORM_IMAGE_API_BASE,
            "chat_config": QwenAIPlatformChatConfig,
            "embedding_config": QwenAIPlatformEmbeddingConfig,
            "rerank_config": QwenAIPlatformRerankConfig,
            "image_config": QwenAIPlatformImageGenerationConfig,
        },
        id="qwen_ai_platform",
    ),
]


@pytest.fixture(autouse=True)
def clear_dashscope_family_env(monkeypatch):
    for env_var in DASHSCOPE_FAMILY_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(litellm, "api_key", None)


@pytest.fixture
def no_provider_traffic(respx_mock, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return respx_mock


class TestQwenBrandProviderResolution:
    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_get_llm_provider_resolves_brand_default_base(self, brand):
        model, provider, api_key, api_base = get_llm_provider(f"{brand['provider']}/qwen-max", api_key="sk-explicit")
        assert model == "qwen-max"
        assert provider == brand["provider"]
        assert api_key == "sk-explicit"
        assert api_base == brand["default_base"]

    def test_dashscope_resolution_unchanged(self):
        model, provider, api_key, api_base = get_llm_provider("dashscope/qwen-max", api_key="sk-explicit")
        assert model == "qwen-max"
        assert provider == "dashscope"
        assert api_base == "https://dashscope.aliyuncs.com/compatible-mode/v1"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_brand_env_key_wins_over_dashscope_key(self, monkeypatch, brand):
        monkeypatch.setenv(brand["key_env"], "sk-brand")
        monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dashscope")
        _, _, api_key, _ = get_llm_provider(f"{brand['provider']}/qwen-max")
        assert api_key == "sk-brand"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_dashscope_key_is_fallback(self, monkeypatch, brand):
        monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dashscope")
        _, _, api_key, _ = get_llm_provider(f"{brand['provider']}/qwen-max")
        assert api_key == "sk-dashscope"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_dashscope_api_base_does_not_leak_into_brand(self, monkeypatch, brand):
        monkeypatch.setenv("DASHSCOPE_API_BASE", "https://legacy.example.com/v1")
        _, _, _, api_base = get_llm_provider(f"{brand['provider']}/qwen-max", api_key="sk-explicit")
        assert api_base == brand["default_base"]

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_brand_api_base_env_wins(self, monkeypatch, brand):
        monkeypatch.setenv(brand["base_env"], "https://brand.example.com/v1")
        _, _, _, api_base = get_llm_provider(f"{brand['provider']}/qwen-max", api_key="sk-explicit")
        assert api_base == "https://brand.example.com/v1"


class TestQwenBrandConfigDispatch:
    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_chat_config(self, brand):
        config = ProviderConfigManager.get_provider_chat_config("qwen-max", brand["enum"])
        assert isinstance(config, brand["chat_config"])
        assert isinstance(config, DashScopeChatConfig)

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_embedding_config(self, brand):
        config = ProviderConfigManager.get_provider_embedding_config(model="text-embedding-v3", provider=brand["enum"])
        assert isinstance(config, brand["embedding_config"])
        assert isinstance(config, DashScopeEmbeddingConfig)

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_rerank_config(self, brand):
        config = ProviderConfigManager.get_provider_rerank_config(
            model="gte-rerank-v2",
            provider=brand["enum"],
            api_base=None,
            present_version_params=[],
        )
        assert isinstance(config, brand["rerank_config"])
        assert isinstance(config, DashScopeRerankConfig)

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_image_generation_config(self, brand):
        config = ProviderConfigManager.get_provider_image_generation_config(model="qwen-image", provider=brand["enum"])
        assert isinstance(config, brand["image_config"])
        assert isinstance(config, DashScopeImageGenerationConfig)


class TestQwenBrandDefaultUrls:
    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_chat_complete_url(self, brand):
        url = brand["chat_config"]().get_complete_url(
            api_base=None,
            api_key="sk-test",
            model="qwen-max",
            optional_params={},
            litellm_params={},
        )
        assert url == f"{brand['default_base']}/chat/completions"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_embedding_complete_url(self, brand):
        url = brand["embedding_config"]().get_complete_url(
            api_base=None,
            api_key="sk-test",
            model="text-embedding-v3",
            optional_params={},
            litellm_params={},
        )
        assert url == f"{brand['default_base']}/embeddings"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_embedding_ignores_dashscope_api_base(self, monkeypatch, brand):
        monkeypatch.setenv("DASHSCOPE_API_BASE", "https://legacy.example.com/v1")
        url = brand["embedding_config"]().get_complete_url(
            api_base=None,
            api_key="sk-test",
            model="text-embedding-v3",
            optional_params={},
            litellm_params={},
        )
        assert url == f"{brand['default_base']}/embeddings"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    @pytest.mark.parametrize(
        ("config_key", "route"), [("chat_config", "chat/completions"), ("embedding_config", "embeddings")]
    )
    def test_openai_routes_derive_from_a_domain_root(
        self, brand: BrandCase, config_key: Literal["chat_config", "embedding_config"], route: str
    ) -> None:
        url: Final = brand[config_key]().get_complete_url(
            api_base="https://dashscope-intl.aliyuncs.com",
            api_key="sk-test",
            model="qwen-max",
            optional_params={},
            litellm_params={},
        )
        assert url == f"https://dashscope-intl.aliyuncs.com/compatible-mode/v1/{route}"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_rerank_complete_url(self, brand):
        url = brand["rerank_config"]().get_complete_url(api_base=None, model="gte-rerank-v2")
        assert url == brand["default_rerank_base"]

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_rerank_env_override(self, monkeypatch, brand):
        monkeypatch.setenv(f"{brand['base_env']}_RERANK", "https://rerank.example.com/v1/reranks")
        url = brand["rerank_config"]().get_complete_url(api_base=None, model="gte-rerank-v2")
        assert url == "https://rerank.example.com/v1/reranks"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_rerank_remaps_chat_shaped_default_base(self, brand):
        url = brand["rerank_config"]().get_complete_url(api_base=brand["default_base"], model="gte-rerank-v2")
        assert url == brand["default_rerank_base"]

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_image_generation_complete_url(self, brand):
        url = brand["image_config"]().get_complete_url(
            api_base=None,
            api_key="sk-test",
            model="qwen-image",
            optional_params={},
            litellm_params={},
        )
        assert url == brand["default_image_base"]

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_image_generation_ignores_chat_compatible_api_base(self, brand):
        url = brand["image_config"]().get_complete_url(
            api_base=brand["default_base"],
            api_key="sk-test",
            model="qwen-image",
            optional_params={},
            litellm_params={},
        )
        assert url == brand["default_image_base"]

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_image_generation_uses_its_own_configured_base(
        self, monkeypatch: pytest.MonkeyPatch, brand: BrandCase
    ) -> None:
        monkeypatch.setenv("DASHSCOPE_API_BASE", "https://legacy.example.com/images")
        monkeypatch.setenv(brand["base_env"], "https://gateway.example.com/qwen/images")
        url: Final = brand["image_config"]().get_complete_url(
            api_base=None,
            api_key="sk-test",
            model="qwen-image",
            optional_params={},
            litellm_params={},
        )
        assert url == "https://gateway.example.com/qwen/images"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_validate_environment_requires_key(self, brand):
        with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
            brand["embedding_config"]().validate_environment(
                headers={},
                model="text-embedding-v3",
                messages=[],
                optional_params={},
                litellm_params={},
                api_key=None,
                api_base=None,
            )


class TestQwenBrandUserFacingNames:
    RETIRED_MAINLAND_NAME = "Qwen AI Platform"

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_missing_key_message_names_brand(self, brand):
        message = missing_dashscope_family_key_message(brand["provider"])
        assert brand["display_name"] in message
        assert brand["key_env"] in message
        assert self.RETIRED_MAINLAND_NAME not in message

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_embedding_without_key_names_brand(self, brand, no_provider_traffic):
        with pytest.raises(litellm.APIConnectionError, match=re.escape(brand["display_name"])) as exc_info:
            litellm.embedding(model=f"{brand['provider']}/text-embedding-v4", input=["hello"])
        assert self.RETIRED_MAINLAND_NAME not in str(exc_info.value)
        assert no_provider_traffic.calls.call_count == 0

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_rerank_without_key_names_brand(self, brand, no_provider_traffic):
        with pytest.raises(litellm.APIConnectionError, match=re.escape(brand["display_name"])) as exc_info:
            litellm.rerank(model=f"{brand['provider']}/gte-rerank-v2", query="q", documents=["a", "b"])
        assert self.RETIRED_MAINLAND_NAME not in str(exc_info.value)
        assert no_provider_traffic.calls.call_count == 0

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_image_generation_without_key_names_brand(self, brand, no_provider_traffic):
        with pytest.raises(litellm.APIConnectionError, match=re.escape(brand["display_name"])) as exc_info:
            litellm.image_generation(model=f"{brand['provider']}/qwen-image", prompt="a cup of coffee")
        assert self.RETIRED_MAINLAND_NAME not in str(exc_info.value)
        assert no_provider_traffic.calls.call_count == 0

    @pytest.mark.parametrize("brand", BRAND_CASES)
    @pytest.mark.parametrize(
        "matrix_path",
        [
            Path(litellm.__file__).parent / "provider_endpoints_support_backup.json",
            Path(litellm.__file__).parent.parent / "provider_endpoints_support.json",
        ],
        ids=["backup", "root"],
    )
    def test_supported_endpoints_matrix_display_name(self, brand, matrix_path):
        matrix = json.loads(matrix_path.read_text())
        assert (
            matrix["providers"][brand["provider"]]["display_name"] == f"{brand['display_name']} (`{brand['provider']}`)"
        )


class TestQwenBrandCostParity:
    @pytest.fixture(autouse=True)
    def setup_model_cost_map(self, monkeypatch):
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_get_model_info_reads_the_brand_row(self, brand):
        model_info = litellm.get_model_info(f"{brand['provider']}/qwen-max")
        row = litellm.model_cost[f"{brand['provider']}/qwen-max"]
        assert model_info["litellm_provider"] == brand["provider"]
        assert model_info["input_cost_per_token"] == row["input_cost_per_token"]
        assert model_info["output_cost_per_token"] == row["output_cost_per_token"]

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_flat_pricing_bills_the_brand_row(self, brand):
        usage = Usage(prompt_tokens=1000, completion_tokens=500)
        prompt_cost, completion_cost = dashscope_cost_per_token(
            model="qwen-max", usage=usage, custom_llm_provider=brand["provider"]
        )
        row = litellm.model_cost[f"{brand['provider']}/qwen-max"]
        assert math.isclose(prompt_cost, 1000 * row["input_cost_per_token"], rel_tol=1e-10)
        assert math.isclose(completion_cost, 500 * row["output_cost_per_token"], rel_tol=1e-10)

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_tiered_pricing_bills_the_brand_tier(self, brand):
        tokens = 300000
        usage = Usage(prompt_tokens=tokens, completion_tokens=tokens)
        prompt_cost, completion_cost = dashscope_cost_per_token(
            model="qwen-flash", usage=usage, custom_llm_provider=brand["provider"]
        )
        tiers = litellm.get_model_info(f"{brand['provider']}/qwen-flash")["tiered_pricing"]
        tier = next(t for t in tiers if t["range"][0] < tokens <= t["range"][1])
        assert tier is not tiers[0]
        assert math.isclose(prompt_cost, tokens * tier["input_cost_per_token"], rel_tol=1e-10)
        assert math.isclose(completion_cost, tokens * tier["output_cost_per_token"], rel_tol=1e-10)

    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_public_cost_per_token_routes_to_dashscope_calculator(self, brand):
        brand_costs = litellm.cost_per_token(
            model=f"{brand['provider']}/qwen-max",
            prompt_tokens=1000,
            completion_tokens=500,
            custom_llm_provider=brand["provider"],
        )
        calculator_costs = dashscope_cost_per_token(
            model="qwen-max",
            usage=Usage(prompt_tokens=1000, completion_tokens=500),
            custom_llm_provider=brand["provider"],
        )
        assert brand_costs == calculator_costs


class TestQwenBrandCompletionMock:
    @pytest.mark.respx()
    @pytest.mark.parametrize("brand", BRAND_CASES)
    def test_completion_hits_brand_default_host(self, respx_mock, brand, monkeypatch):
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        respx_mock.post(f"{brand['default_base']}/chat/completions").respond(
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "qwen-turbo",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hey from LiteLLM!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 12,
                    "total_tokens": 21,
                },
            },
            status_code=200,
        )

        response = completion(
            model=f"{brand['provider']}/qwen-turbo",
            messages=[{"role": "user", "content": "say hey from LiteLLM"}],
            api_key="fake-brand-key",
        )

        assert response.choices[0].message.content == "Hey from LiteLLM!"
        request = respx_mock.calls[0].request
        assert request.url == f"{brand['default_base']}/chat/completions"
        assert request.headers["Authorization"] == "Bearer fake-brand-key"
