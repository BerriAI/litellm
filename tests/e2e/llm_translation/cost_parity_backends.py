"""The backends the cost parity suites register, each as an existing translation
test registers it, with the cost-map entry litellm must price it under."""

from __future__ import annotations

from typing import Final

from coverage_registry.schema import LlmRoute
from e2e_config import unique_marker
from e2e_metadata import Provider
from llm_translation.cost_parity import Deployment
from models import CacheControlInjectionPoint, LiteLLMParamsBody, ModelInfoBody

MANTLE_OUTPUT_LIMIT_TOKENS: Final = 1000
REPORTS_REASONING_SPLIT: Final = frozenset(
    {Provider.GEMINI, Provider.VERTEX_AI, Provider.AZURE, Provider.BEDROCK_MANTLE}
)


def _bedrock(model: str) -> LiteLLMParamsBody:
    return LiteLLMParamsBody(
        model=model,
        aws_access_key_id="os.environ/AWS_ACCESS_KEY_ID",
        aws_secret_access_key="os.environ/AWS_SECRET_ACCESS_KEY",
        aws_region_name="os.environ/AWS_REGION",
    )


HAIKU_ID: Final = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
GEMINI_FLASH: Final = Deployment(
    route="gemini",
    provider=Provider.GEMINI,
    backend="gemini/gemini-3.8-flash",
    cost_map_key="gemini/gemini-3.8-flash",
    custom_llm_provider="gemini",
    litellm_params=LiteLLMParamsBody(model="gemini/gemini-3.8-flash", api_key="os.environ/GEMINI_API_KEY"),
)
GEMINI_FLASH_GATEWAY_CONFIG: Final = Deployment(
    route="gemini",
    provider=Provider.GEMINI,
    backend="gemini/gemini-3.8-flash",
    cost_map_key="gemini/gemini-3.8-flash",
    custom_llm_provider="gemini",
    litellm_params=LiteLLMParamsBody(model="gemini/gemini-3.8-flash"),
    preconfigured_name="gemini-3.8-flash",
)
GEMINI_FLASH_SHORT_TOOL_IDS: Final = Deployment(
    route="gemini",
    provider=Provider.GEMINI,
    backend="gemini/gemini-3.8-flash",
    cost_map_key="gemini/gemini-3.8-flash",
    custom_llm_provider="gemini",
    litellm_params=LiteLLMParamsBody(
        model="gemini/gemini-3.8-flash", api_key="os.environ/GEMINI_API_KEY", thought_signature_in_tool_call_id=False
    ),
)
GEMINI_FLASH_LITE: Final = Deployment(
    route="gemini",
    provider=Provider.GEMINI,
    backend="gemini/gemini-3.5-flash-lite",
    cost_map_key="gemini/gemini-3.5-flash-lite",
    custom_llm_provider="gemini",
    litellm_params=LiteLLMParamsBody(model="gemini/gemini-3.5-flash-lite", api_key="os.environ/GEMINI_API_KEY"),
)
VERTEX_FLASH: Final = Deployment(
    route="vertex",
    provider=Provider.VERTEX_AI,
    backend="vertex_ai/gemini-3.8-flash",
    cost_map_key="vertex_ai/gemini-3.8-flash",
    custom_llm_provider="vertex_ai",
    litellm_params=LiteLLMParamsBody(
        model="vertex_ai/gemini-3.8-flash", vertex_project="os.environ/VERTEXAI_PROJECT", vertex_location="global"
    ),
)
AZURE_NANO: Final = Deployment(
    route="azure_openai",
    provider=Provider.AZURE,
    backend="azure/gpt-5.4-nano",
    cost_map_key="azure/gpt-5.4-nano",
    custom_llm_provider="azure",
    litellm_params=LiteLLMParamsBody(
        model="azure/gpt-5.4-nano",
        api_base="os.environ/AZURE_API_BASE",
        api_key="os.environ/AZURE_API_KEY",
        api_version="v1",
    ),
)
FOUNDRY_HAIKU: Final = Deployment(
    route="azure_foundry",
    provider=Provider.AZURE_AI,
    backend="azure_ai/claude-haiku-4-5",
    cost_map_key="azure_ai/claude-haiku-4-5",
    custom_llm_provider="azure_ai",
    litellm_params=LiteLLMParamsBody(
        model="azure_ai/claude-haiku-4-5",
        api_base="os.environ/AZURE_AI_API_BASE",
        api_key="os.environ/AZURE_AI_API_KEY",
    ),
)
BEDROCK_HAIKU: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend=f"bedrock/{HAIKU_ID}",
    cost_map_key=HAIKU_ID,
    custom_llm_provider="bedrock",
    litellm_params=_bedrock(f"bedrock/{HAIKU_ID}"),
)
BEDROCK_HAIKU_BATCH_DEPLOYMENT: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend=f"bedrock/{HAIKU_ID}",
    cost_map_key=HAIKU_ID,
    custom_llm_provider="bedrock",
    litellm_params=_bedrock(f"bedrock/{HAIKU_ID}").model_copy(
        update={
            "s3_bucket_name": "os.environ/AWS_BATCH_S3_BUCKET",
            "s3_access_key_id": "os.environ/AWS_ACCESS_KEY_ID",
            "s3_secret_access_key": "os.environ/AWS_SECRET_ACCESS_KEY",
            "s3_encryption_key_id": f"alias/e2e-unused-{unique_marker()}",
            "aws_batch_role_arn": "os.environ/AWS_BATCH_ROLE_ARN",
        }
    ),
)
BEDROCK_INVOKE_HAIKU: Final = Deployment(
    route="bedrock_invoke",
    provider=Provider.BEDROCK,
    backend=f"bedrock/invoke/{HAIKU_ID}",
    cost_map_key=HAIKU_ID,
    custom_llm_provider="bedrock",
    litellm_params=_bedrock(f"bedrock/invoke/{HAIKU_ID}"),
)
BEDROCK_NOVA_LITE: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/us.amazon.nova-2-lite-v1:0",
    cost_map_key="us.amazon.nova-2-lite-v1:0",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/us.amazon.nova-2-lite-v1:0"),
)
BEDROCK_GPT_6_SOL: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/global.openai.gpt-6-sol",
    cost_map_key="global.openai.gpt-6-sol",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/global.openai.gpt-6-sol"),
)
BEDROCK_SONNET_5_5: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/converse/us.anthropic.claude-sonnet-5-5",
    cost_map_key="us.anthropic.claude-sonnet-5-5",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/converse/us.anthropic.claude-sonnet-5-5"),
)
BEDROCK_SONNET_4_6: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/converse/us.anthropic.claude-sonnet-4-6",
    cost_map_key="us.anthropic.claude-sonnet-4-6",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/converse/us.anthropic.claude-sonnet-4-6"),
)


def _mantle(max_tokens: int | None) -> Deployment:
    return Deployment(
        route="bedrock_mantle",
        provider=Provider.BEDROCK_MANTLE,
        backend="bedrock_mantle/openai.gpt-5.6-terra",
        cost_map_key="bedrock_mantle/openai.gpt-5.6-terra",
        custom_llm_provider="bedrock_mantle",
        litellm_params=LiteLLMParamsBody(
            model="bedrock_mantle/openai.gpt-5.6-terra",
            custom_llm_provider="bedrock_mantle",
            api_key="os.environ/AWS_BEARER_TOKEN_BEDROCK",
            api_base="https://bedrock-mantle.us-east-1.api.aws/openai/v1",
            reasoning_effort="none",
            max_tokens=max_tokens,
        ),
        model_info=ModelInfoBody(mode="chat", supported_endpoints=["/v1/chat/completions", "/v1/responses"]),
    )


MANTLE_TERRA: Final = _mantle(None)
MANTLE_TERRA_DEPLOYMENT_LIMIT: Final = _mantle(MANTLE_OUTPUT_LIMIT_TOKENS)




def _bedrock_in_region(model: str) -> LiteLLMParamsBody:
    return LiteLLMParamsBody(model=model, aws_region_name="us-east-1")


def _foundry(model: str) -> LiteLLMParamsBody:
    return LiteLLMParamsBody(
        model=model, api_base="os.environ/AZURE_AI_API_BASE", api_key="os.environ/AZURE_AI_API_KEY"
    )


GEMINI_FLASH_DROP_PARAMS: Final = Deployment(
    route="gemini",
    provider=Provider.GEMINI,
    backend="gemini/gemini-3.8-flash",
    cost_map_key="gemini/gemini-3.8-flash",
    custom_llm_provider="gemini",
    litellm_params=LiteLLMParamsBody(
        model="gemini/gemini-3.8-flash", api_key="os.environ/GEMINI_API_KEY", drop_params=True
    ),
)
VERTEX_FLASH_DROP_PARAMS: Final = Deployment(
    route="vertex",
    provider=Provider.VERTEX_AI,
    backend="vertex_ai/gemini-3.8-flash",
    cost_map_key="vertex_ai/gemini-3.8-flash",
    custom_llm_provider="vertex_ai",
    litellm_params=LiteLLMParamsBody(
        model="vertex_ai/gemini-3.8-flash",
        vertex_project="os.environ/VERTEXAI_PROJECT",
        vertex_location="global",
        drop_params=True,
    ),
)
FOUNDRY_HAIKU_CACHE_MARKS: Final = Deployment(
    route="azure_foundry",
    provider=Provider.AZURE_AI,
    backend="azure_ai/claude-haiku-4-5",
    cost_map_key="azure_ai/claude-haiku-4-5",
    custom_llm_provider="azure_ai",
    litellm_params=_foundry("azure_ai/claude-haiku-4-5"),
    provider_live=True,
)
FOUNDRY_HAIKU_CACHE_INJECTION: Final = Deployment(
    route="azure_foundry",
    provider=Provider.AZURE_AI,
    backend="azure_ai/claude-haiku-4-5",
    cost_map_key="azure_ai/claude-haiku-4-5",
    custom_llm_provider="azure_ai",
    litellm_params=_foundry("azure_ai/claude-haiku-4-5").model_copy(
        update={
            "cache_control_injection_points": [
                CacheControlInjectionPoint(location="message", role="system"),
                CacheControlInjectionPoint(location="message", index=-1),
            ]
        }
    ),
    provider_live=True,
)
FOUNDRY_FABLE: Final = Deployment(
    route="azure_foundry",
    provider=Provider.AZURE_AI,
    backend="azure_ai/claude-fable-5-1",
    cost_map_key="azure_ai/claude-fable-5-1",
    custom_llm_provider="azure_ai",
    litellm_params=_foundry("azure_ai/claude-fable-5-1"),
    provider_live=True,
)
BEDROCK_FABLE_CONVERSE: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/converse/us.anthropic.claude-fable-5-1",
    cost_map_key="us.anthropic.claude-fable-5-1",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/converse/us.anthropic.claude-fable-5-1"),
    provider_live=True,
)
BEDROCK_OPUS_4_6_INVOKE: Final = Deployment(
    route="bedrock_invoke",
    provider=Provider.BEDROCK,
    backend="bedrock/invoke/us.anthropic.claude-opus-4-6-v1",
    cost_map_key="us.anthropic.claude-opus-4-6-v1",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/invoke/us.anthropic.claude-opus-4-6-v1"),
    provider_live=True,
)
BEDROCK_INVOKE_SONNET_5_IN_REGION: Final = Deployment(
    route="bedrock_invoke",
    provider=Provider.BEDROCK,
    backend="bedrock/invoke/us.anthropic.claude-sonnet-5",
    cost_map_key="us.anthropic.claude-sonnet-5",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock_in_region("bedrock/invoke/us.anthropic.claude-sonnet-5"),
)
BEDROCK_INVOKE_HAIKU_IN_REGION: Final = Deployment(
    route="bedrock_invoke",
    provider=Provider.BEDROCK,
    backend=f"bedrock/invoke/{HAIKU_ID}",
    cost_map_key=HAIKU_ID,
    custom_llm_provider="bedrock",
    litellm_params=_bedrock_in_region(f"bedrock/invoke/{HAIKU_ID}"),
)


def _azure_nano(api_version: str, responses_api_version: str | None) -> Deployment:
    return Deployment(
        route="azure_openai",
        provider=Provider.AZURE,
        backend="azure/gpt-5.4-nano",
        cost_map_key="azure/gpt-5.4-nano",
        custom_llm_provider="azure",
        litellm_params=LiteLLMParamsBody(
            model="azure/gpt-5.4-nano",
            api_base="os.environ/AZURE_API_BASE",
            api_key="os.environ/AZURE_API_KEY",
            api_version=api_version,
            responses_api_version=responses_api_version,
        ),
    )


AZURE_NANO_PREVIEW_API: Final = _azure_nano("preview", None)
AZURE_NANO_DATED_GA_CHAT_API: Final = _azure_nano("2024-10-21", None)
AZURE_NANO_RESPONSES_API_OVERRIDE: Final = _azure_nano("2024-10-01-preview", "v1")
BEDROCK_CONVERSE_HAIKU: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend=f"bedrock/converse/{HAIKU_ID}",
    cost_map_key=HAIKU_ID,
    custom_llm_provider="bedrock",
    litellm_params=_bedrock(f"bedrock/converse/{HAIKU_ID}"),
)
BEDROCK_KIMI_K3: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/us.moonshotai.kimi-k3",
    cost_map_key="us.moonshotai.kimi-k3",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/us.moonshotai.kimi-k3").model_copy(update={"drop_params": True}),
)
SONNET_4_5_ID: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


def _sonnet_4_5(route: LlmRoute, prefix: str) -> Deployment:
    return Deployment(
        route=route,
        provider=Provider.BEDROCK,
        backend=f"bedrock/{prefix}/{SONNET_4_5_ID}",
        cost_map_key=SONNET_4_5_ID,
        custom_llm_provider="bedrock",
        litellm_params=_bedrock(f"bedrock/{prefix}/{SONNET_4_5_ID}").model_copy(
            update={"aws_region_name": "us-east-1"}
        ),
    )


BEDROCK_SONNET_4_5_CONVERSE: Final = _sonnet_4_5("bedrock_converse", "converse")
BEDROCK_SONNET_4_5_INVOKE: Final = _sonnet_4_5("bedrock_invoke", "invoke")
BEDROCK_SONNET_5_5_DEFAULT_ROUTE: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/us.anthropic.claude-sonnet-5-5",
    cost_map_key="us.anthropic.claude-sonnet-5-5",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/us.anthropic.claude-sonnet-5-5"),
)
BEDROCK_HAIKU_5_5: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/us.anthropic.claude-haiku-5-5",
    cost_map_key="us.anthropic.claude-haiku-5-5",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/us.anthropic.claude-haiku-5-5"),
)
BEDROCK_KIMI_K3_PLAIN: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/us.moonshotai.kimi-k3",
    cost_map_key="us.moonshotai.kimi-k3",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/us.moonshotai.kimi-k3"),
)
BEDROCK_OPUS_4_8_GLOBAL: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/global.anthropic.claude-opus-4-8",
    cost_map_key="global.anthropic.claude-opus-4-8",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/global.anthropic.claude-opus-4-8"),
)
MANTLE_GPT_6_2_SOL: Final = Deployment(
    route="bedrock_mantle",
    provider=Provider.BEDROCK_MANTLE,
    backend="bedrock_mantle/openai.gpt-6.2-sol",
    cost_map_key="bedrock_mantle/openai.gpt-6.2-sol",
    custom_llm_provider="bedrock_mantle",
    litellm_params=LiteLLMParamsBody(model="bedrock_mantle/openai.gpt-6.2-sol", aws_region_name="us-east-1"),
)
MANTLE_GPT_6_2_SOL_SKIP: Final = "Stage IAM lacks aws-marketplace:Subscribe for Mantle openai.gpt-6.2-sol"
FABLE_ID: Final = "us.anthropic.claude-fable-5-1"


def _fable_in_us_east_1(route: LlmRoute, prefix: str) -> Deployment:
    return Deployment(
        route=route,
        provider=Provider.BEDROCK,
        backend=f"bedrock/{prefix}/{FABLE_ID}",
        cost_map_key=FABLE_ID,
        custom_llm_provider="bedrock",
        litellm_params=_bedrock(f"bedrock/{prefix}/{FABLE_ID}").model_copy(update={"aws_region_name": "us-east-1"}),
    )


BEDROCK_FABLE_INVOKE_US_EAST_1: Final = _fable_in_us_east_1("bedrock_invoke", "invoke")
BEDROCK_FABLE_CONVERSE_US_EAST_1: Final = _fable_in_us_east_1("bedrock_converse", "converse")
FOUNDRY_FABLE_PLAIN: Final = Deployment(
    route="azure_foundry",
    provider=Provider.AZURE_AI,
    backend="azure_ai/claude-fable-5-1",
    cost_map_key="azure_ai/claude-fable-5-1",
    custom_llm_provider="azure_ai",
    litellm_params=_foundry("azure_ai/claude-fable-5-1"),
)
FOUNDRY_OPUS_4_7: Final = Deployment(
    route="azure_foundry",
    provider=Provider.AZURE_AI,
    backend="azure_ai/claude-opus-4-7",
    cost_map_key="azure_ai/claude-opus-4-7",
    custom_llm_provider="azure_ai",
    litellm_params=_foundry("azure_ai/claude-opus-4-7"),
)
FOUNDRY_OPUS_4_8: Final = Deployment(
    route="azure_foundry",
    provider=Provider.AZURE_AI,
    backend="azure_ai/claude-opus-4-8",
    cost_map_key="azure_ai/claude-opus-4-8",
    custom_llm_provider="azure_ai",
    litellm_params=_foundry("azure_ai/claude-opus-4-8"),
)
BEDROCK_GPT_6_1_SOL: Final = Deployment(
    route="bedrock_converse",
    provider=Provider.BEDROCK,
    backend="bedrock/global.openai.gpt-6.1-sol",
    cost_map_key="global.openai.gpt-6.1-sol",
    custom_llm_provider="bedrock",
    litellm_params=_bedrock("bedrock/global.openai.gpt-6.1-sol"),
)
