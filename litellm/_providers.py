"""The one place that loads provider code. `PROVIDER_ATTRIBUTES` says which module holds each provider name, and the
module is imported the first time the name is read, as in `_providers.anthropic_chat_completions`.

A provider whose code is not installed raises `ProviderNotInstalledError` when it is first read."""

import importlib
import importlib.util
import sys
import threading
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm._lazy_imports import BoundAttributes

if TYPE_CHECKING:
    from litellm.llms.anthropic.chat import AnthropicChatCompletion as AnthropicChatCompletion
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo as AnthropicModelInfo
    from litellm.llms.anthropic.common_utils import (
        anthropic_server_tool_call_params as anthropic_server_tool_call_params,
    )
    from litellm.llms.anthropic.common_utils import anthropic_server_tool_calls as anthropic_server_tool_calls
    from litellm.llms.anthropic.common_utils import is_claude_tool_target as is_claude_tool_target
    from litellm.llms.anthropic.common_utils import merge_anthropic_beta_headers as merge_anthropic_beta_headers
    from litellm.llms.anthropic.common_utils import supports_anthropic_cache_control as supports_anthropic_cache_control
    from litellm.llms.anthropic.common_utils import validated_object_mapping as validated_object_mapping
    from litellm.llms.anthropic.messages.native.utils import anthropic_stop_reason as anthropic_stop_reason
    from litellm.llms.anthropic.messages.native.utils import openai_chat_refusal_text as openai_chat_refusal_text
    from litellm.llms.azure.audio_transcriptions import AzureAudioTranscription as AzureAudioTranscription
    from litellm.llms.azure.azure import AzureChatCompletion as AzureChatCompletion
    from litellm.llms.azure.azure import check_dynamic_azure_params as check_dynamic_azure_params
    from litellm.llms.azure.chat.o_series_handler import AzureOpenAIO1ChatCompletion as AzureOpenAIO1ChatCompletion
    from litellm.llms.azure.common_utils import default_azure_api_version as default_azure_api_version
    from litellm.llms.azure.common_utils import (
        has_explicit_azure_entra_credentials as has_explicit_azure_entra_credentials,
    )
    from litellm.llms.azure.common_utils import resolve_azure_api_key as resolve_azure_api_key
    from litellm.llms.azure.common_utils import uses_azure_entra_id_auth as uses_azure_entra_id_auth
    from litellm.llms.azure.completion.handler import AzureTextCompletion as AzureTextCompletion
    from litellm.llms.azure_ai.anthropic.handler import AzureAnthropicChatCompletion as AzureAnthropicChatCompletion
    from litellm.llms.azure_ai.anthropic.transformation import (
        azure_anthropic_messages_url as azure_anthropic_messages_url,
    )
    from litellm.llms.azure_ai.chat.transformation import AzureAIGPT5Config as AzureAIGPT5Config
    from litellm.llms.azure_ai.chat.transformation import AzureAIStudioConfig as AzureAIStudioConfig
    from litellm.llms.azure_ai.common_utils import (
        AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY as AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY,
    )
    from litellm.llms.azure_ai.common_utils import (
        azure_ai_supports_native_responses as azure_ai_supports_native_responses,
    )
    from litellm.llms.azure_ai.common_utils import (
        foundry_chat_rejects_function_tools_while_reasoning as foundry_chat_rejects_function_tools_while_reasoning,
    )
    from litellm.llms.azure_ai.common_utils import is_foundry_project_agent as is_foundry_project_agent
    from litellm.llms.azure_ai.embed import AzureAIEmbedding as AzureAIEmbedding
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM as BaseAWSLLM
    from litellm.llms.bedrock.base_aws_llm import SignsRequestsWithAWS as SignsRequestsWithAWS
    from litellm.llms.bedrock.base_aws_llm import run_aws_signing as run_aws_signing
    from litellm.llms.bedrock.base_aws_llm import run_off_loop_if_aws as run_off_loop_if_aws
    from litellm.llms.bedrock.batches.transformation import (
        titan_embedding_usage_from_batch_output as titan_embedding_usage_from_batch_output,
    )
    from litellm.llms.bedrock.chat import BedrockConverseLLM as BedrockConverseLLM
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig as AmazonConverseConfig
    from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeConfig as AmazonAnthropicClaudeConfig,
    )
    from litellm.llms.bedrock.chat.native_output_fallback import NativeOutputAttemptResult as NativeOutputAttemptResult
    from litellm.llms.bedrock.chat.native_output_fallback import (
        call_with_native_output_fallback as call_with_native_output_fallback,
    )
    from litellm.llms.bedrock.chat.unresolved_arn_thinking_hint import (
        call_with_unresolved_arn_thinking_hint as call_with_unresolved_arn_thinking_hint,
    )
    from litellm.llms.bedrock.common_utils import BedrockError as BedrockError
    from litellm.llms.bedrock.common_utils import BedrockModelInfo as BedrockModelInfo
    from litellm.llms.bedrock.common_utils import NativeOutputFallback as NativeOutputFallback
    from litellm.llms.bedrock.common_utils import (
        bedrock_declared_cache_point_support as bedrock_declared_cache_point_support,
    )
    from litellm.llms.bedrock.common_utils import (
        bedrock_model_reaches_converse_by_default as bedrock_model_reaches_converse_by_default,
    )
    from litellm.llms.bedrock.common_utils import bedrock_price_region as bedrock_price_region
    from litellm.llms.bedrock.common_utils import bedrock_route_for_request as bedrock_route_for_request
    from litellm.llms.bedrock.common_utils import bedrock_served_endpoint as bedrock_served_endpoint
    from litellm.llms.bedrock.common_utils import bedrock_strict_tools_fallback as bedrock_strict_tools_fallback
    from litellm.llms.bedrock.common_utils import deployment_model_info as deployment_model_info
    from litellm.llms.bedrock.common_utils import for_bedrock_json_tool_retry as for_bedrock_json_tool_retry
    from litellm.llms.bedrock.common_utils import is_bedrock_service_tier_rejection as is_bedrock_service_tier_rejection
    from litellm.llms.bedrock.common_utils import without_bedrock_route_prefix as without_bedrock_route_prefix
    from litellm.llms.bedrock.embed.embedding import BedrockEmbedding as BedrockEmbedding
    from litellm.llms.bedrock.image_edit.handler import BedrockImageEdit as BedrockImageEdit
    from litellm.llms.bedrock.image_generation.image_handler import BedrockImageGeneration as BedrockImageGeneration
    from litellm.llms.bedrock_mantle.chat.claude_transformation import (
        bedrock_mantle_chat_config as bedrock_mantle_chat_config,
    )
    from litellm.llms.bigmodel.common_utils import raise_bigmodel_business_error as raise_bigmodel_business_error
    from litellm.llms.bytez.chat.transformation import BytezChatConfig as BytezChatConfig
    from litellm.llms.clarifai.chat.transformation import ClarifaiConfig as ClarifaiConfig
    from litellm.llms.codestral.completion.handler import CodestralTextCompletion as CodestralTextCompletion
    from litellm.llms.cohere.common_utils import CohereModelInfo as CohereModelInfo
    from litellm.llms.cohere.embed import handler as cohere_embed
    from litellm.llms.databricks.common_utils import DatabricksBase as DatabricksBase
    from litellm.llms.databricks.embed.handler import DatabricksEmbeddingHandler as DatabricksEmbeddingHandler
    from litellm.llms.deprecated_providers import aleph_alpha as aleph_alpha
    from litellm.llms.fireworks_ai.common_utils import get_fireworks_served_model as get_fireworks_served_model
    from litellm.llms.gdc.chat.transformation import GDCGeminiConfig as GDCGeminiConfig
    from litellm.llms.gemini.common_utils import get_api_key_from_env as get_api_key_from_env
    from litellm.llms.github_copilot.usage import chat_usage_with_copilot_cache as chat_usage_with_copilot_cache
    from litellm.llms.groq.chat.handler import GroqChatCompletion as GroqChatCompletion
    from litellm.llms.heroku.chat.transformation import HerokuChatConfig as HerokuChatConfig
    from litellm.llms.huggingface.embedding.handler import HuggingFaceEmbedding as HuggingFaceEmbedding
    from litellm.llms.lemonade.chat.transformation import LemonadeChatConfig as LemonadeChatConfig
    from litellm.llms.minimax.common_utils import minimax_safety_error as minimax_safety_error
    from litellm.llms.nlp_cloud.chat.handler import completion as nlp_cloud_chat_completion
    from litellm.llms.nvidia_riva.audio_transcription.handler import (
        NvidiaRivaAudioTranscription as NvidiaRivaAudioTranscription,
    )
    from litellm.llms.nvidia_riva.audio_transcription.transformation import (
        NvidiaRivaAudioTranscriptionConfig as NvidiaRivaAudioTranscriptionConfig,
    )
    from litellm.llms.ollama.common_utils import OllamaResponseIdNormalizer as OllamaResponseIdNormalizer
    from litellm.llms.ollama.completion import handler as ollama
    from litellm.llms.oobabooga.chat import oobabooga as oobabooga
    from litellm.llms.openai.chat.gpt_reasoning_transformation import (
        DeferredReasoningDropWarnings as DeferredReasoningDropWarnings,
    )
    from litellm.llms.openai.chat.gpt_reasoning_transformation import OpenAIGPT5Config as OpenAIGPT5Config
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig as OpenAIGPTConfig
    from litellm.llms.openai.common_utils import OpenAIRejectedResendError as OpenAIRejectedResendError
    from litellm.llms.openai.common_utils import get_openai_credentials as get_openai_credentials
    from litellm.llms.openai.completion.handler import OpenAITextCompletion as OpenAITextCompletion
    from litellm.llms.openai.data_residency import infer_openai_data_residency as infer_openai_data_residency
    from litellm.llms.openai.image_variations.handler import (
        OpenAIImageVariationsHandler as OpenAIImageVariationsHandler,
    )
    from litellm.llms.openai.openai import OpenAIChatCompletion as OpenAIChatCompletion
    from litellm.llms.openai.transcriptions.handler import OpenAIAudioTranscription as OpenAIAudioTranscription
    from litellm.llms.openai.workload_identity import build_openai_client as build_openai_client
    from litellm.llms.openai_like.chat.handler import OpenAILikeChatHandler as OpenAILikeChatHandler
    from litellm.llms.openai_like.common_utils import missing_json_provider_key_error as missing_json_provider_key_error
    from litellm.llms.openai_like.common_utils import with_canonical_authorization as with_canonical_authorization
    from litellm.llms.openai_like.embedding.handler import OpenAILikeEmbeddingHandler as OpenAILikeEmbeddingHandler
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry as JSONProviderRegistry
    from litellm.llms.opencode.common_utils import is_opencode_api_base as is_opencode_api_base
    from litellm.llms.openrouter.chat.transformation import (
        openrouter_model_supports_cache_control as openrouter_model_supports_cache_control,
    )
    from litellm.llms.ovhcloud.chat.transformation import OVHCloudChatConfig as OVHCloudChatConfig
    from litellm.llms.petals.completion import handler as petals_handler
    from litellm.llms.predibase.chat.handler import PredibaseChatCompletion as PredibaseChatCompletion
    from litellm.llms.replicate.chat.handler import completion as replicate_chat_completion
    from litellm.llms.sagemaker.chat.handler import SagemakerChatHandler as SagemakerChatHandler
    from litellm.llms.sagemaker.completion.handler import SagemakerLLM as SagemakerLLM
    from litellm.llms.sap.chat.handler import GenAIHubOrchestration as GenAIHubOrchestration
    from litellm.llms.snowflake.chat.transformation import is_snowflake_claude_model as is_snowflake_claude_model
    from litellm.llms.vertex_ai import vertex_ai_non_gemini as vertex_ai_non_gemini
    from litellm.llms.vertex_ai.batches.transformation import (
        is_native_vertex_batch_output_row as is_native_vertex_batch_output_row,
    )
    from litellm.llms.vertex_ai.batches.transformation import (
        native_vertex_batch_row_model as native_vertex_batch_row_model,
    )
    from litellm.llms.vertex_ai.batches.transformation import (
        native_vertex_batch_row_stats as native_vertex_batch_row_stats,
    )
    from litellm.llms.vertex_ai.common_utils import VertexAIModelRoute as VertexAIModelRoute
    from litellm.llms.vertex_ai.common_utils import get_vertex_ai_model_route as get_vertex_ai_model_route
    from litellm.llms.vertex_ai.common_utils import (
        redact_vertex_ai_metadata_from_litellm_params as redact_vertex_ai_metadata_from_litellm_params,
    )
    from litellm.llms.vertex_ai.common_utils import (
        redact_vertex_ai_metadata_from_logged_object as redact_vertex_ai_metadata_from_logged_object,
    )
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig as VertexGeminiConfig,
    )
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexLLM as VertexLLM
    from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler import (
        GoogleBatchEmbeddings as GoogleBatchEmbeddings,
    )
    from litellm.llms.vertex_ai.image_generation.image_generation_handler import (
        VertexImageGeneration as VertexImageGeneration,
    )
    from litellm.llms.vertex_ai.multimodal_embeddings.embedding_handler import (
        VertexMultimodalEmbedding as VertexMultimodalEmbedding,
    )
    from litellm.llms.vertex_ai.request_labels import is_vertex_labels_header as is_vertex_labels_header
    from litellm.llms.vertex_ai.responses.transformation import is_vertex_muse_model as is_vertex_muse_model
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import VertexAIPartnerModels as VertexAIPartnerModels
    from litellm.llms.vertex_ai.vertex_embeddings.embedding_handler import VertexEmbedding as VertexEmbedding
    from litellm.llms.vertex_ai.vertex_gemma_models.main import VertexAIGemmaModels as VertexAIGemmaModels
    from litellm.llms.vertex_ai.vertex_model_garden.main import VertexAIModelGardenModels as VertexAIModelGardenModels
    from litellm.llms.vllm.completion import handler as vllm_handler
    from litellm.llms.watsonx.chat.handler import WatsonXChatHandler as WatsonXChatHandler
    from litellm.llms.watsonx.common_utils import IBMWatsonXMixin as IBMWatsonXMixin
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig as LiteLLMCompletionResponsesConfig,
    )

    anthropic_chat_completions: AnthropicChatCompletion
    azure_ai_embedding: AzureAIEmbedding
    azure_anthropic_chat_completions: AzureAnthropicChatCompletion
    azure_audio_transcriptions: AzureAudioTranscription
    azure_chat_completions: AzureChatCompletion
    azure_o1_chat_completions: AzureOpenAIO1ChatCompletion
    azure_text_completions: AzureTextCompletion
    bedrock_converse_chat_completion: BedrockConverseLLM
    bedrock_embedding: BedrockEmbedding
    bedrock_image_edit: BedrockImageEdit
    bedrock_image_generation: BedrockImageGeneration
    bytez_transformation: BytezChatConfig
    codestral_text_completions: CodestralTextCompletion
    databricks_embedding: DatabricksEmbeddingHandler
    gdc_transformation: GDCGeminiConfig
    google_batch_embeddings: GoogleBatchEmbeddings
    groq_chat_completions: GroqChatCompletion
    heroku_transformation: HerokuChatConfig
    huggingface_embed: HuggingFaceEmbedding
    lemonade_transformation: LemonadeChatConfig
    nvidia_riva_audio_transcriptions: NvidiaRivaAudioTranscription
    openai_audio_transcriptions: OpenAIAudioTranscription
    openai_chat_completions: OpenAIChatCompletion
    openai_image_variations: OpenAIImageVariationsHandler
    openai_like_chat_completion: OpenAILikeChatHandler
    openai_like_embedding: OpenAILikeEmbeddingHandler
    openai_text_completions: OpenAITextCompletion
    ovhcloud_transformation: OVHCloudChatConfig
    predibase_chat_completions: PredibaseChatCompletion
    sagemaker_chat_completion: SagemakerChatHandler
    sagemaker_llm: SagemakerLLM
    sap_gen_ai_hub_chat_completions: GenAIHubOrchestration
    sap_gen_ai_hub_emb: GenAIHubOrchestration
    vertex_chat_completion: VertexLLM
    vertex_embedding: VertexEmbedding
    vertex_gemma_chat_completion: VertexAIGemmaModels
    vertex_image_generation: VertexImageGeneration
    vertex_model_garden_chat_completion: VertexAIModelGardenModels
    vertex_multimodal_embedding: VertexMultimodalEmbedding
    vertex_partner_models_chat_completion: VertexAIPartnerModels
    watsonx_chat_completion: WatsonXChatHandler

PROVIDER_ATTRIBUTES: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {
        "BaseLLMHTTPHandler": ("litellm.llms.custom_httpx.llm_http_handler", "BaseLLMHTTPHandler"),
        "get_fireworks_served_model": ("litellm.llms.fireworks_ai.common_utils", "get_fireworks_served_model"),
        "AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY": (
            "litellm.llms.azure_ai.common_utils",
            "AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY",
        ),
        "AmazonAnthropicClaudeConfig": (
            "litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation",
            "AmazonAnthropicClaudeConfig",
        ),
        "AmazonConverseConfig": ("litellm.llms.bedrock.chat.converse_transformation", "AmazonConverseConfig"),
        "AnthropicChatCompletion": ("litellm.llms.anthropic.chat", "AnthropicChatCompletion"),
        "AnthropicModelInfo": ("litellm.llms.anthropic.common_utils", "AnthropicModelInfo"),
        "AzureAIEmbedding": ("litellm.llms.azure_ai.embed", "AzureAIEmbedding"),
        "AzureAIGPT5Config": ("litellm.llms.azure_ai.chat.transformation", "AzureAIGPT5Config"),
        "AzureAIStudioConfig": ("litellm.llms.azure_ai.chat.transformation", "AzureAIStudioConfig"),
        "AzureAnthropicChatCompletion": ("litellm.llms.azure_ai.anthropic.handler", "AzureAnthropicChatCompletion"),
        "AzureAudioTranscription": ("litellm.llms.azure.audio_transcriptions", "AzureAudioTranscription"),
        "AzureChatCompletion": ("litellm.llms.azure.azure", "AzureChatCompletion"),
        "AzureOpenAIO1ChatCompletion": ("litellm.llms.azure.chat.o_series_handler", "AzureOpenAIO1ChatCompletion"),
        "AzureTextCompletion": ("litellm.llms.azure.completion.handler", "AzureTextCompletion"),
        "BaseAWSLLM": ("litellm.llms.bedrock.base_aws_llm", "BaseAWSLLM"),
        "BedrockConverseLLM": ("litellm.llms.bedrock.chat", "BedrockConverseLLM"),
        "BedrockEmbedding": ("litellm.llms.bedrock.embed.embedding", "BedrockEmbedding"),
        "BedrockError": ("litellm.llms.bedrock.common_utils", "BedrockError"),
        "BedrockImageEdit": ("litellm.llms.bedrock.image_edit.handler", "BedrockImageEdit"),
        "BedrockImageGeneration": ("litellm.llms.bedrock.image_generation.image_handler", "BedrockImageGeneration"),
        "BedrockModelInfo": ("litellm.llms.bedrock.common_utils", "BedrockModelInfo"),
        "BytezChatConfig": ("litellm.llms.bytez.chat.transformation", "BytezChatConfig"),
        "ClarifaiConfig": ("litellm.llms.clarifai.chat.transformation", "ClarifaiConfig"),
        "CodestralTextCompletion": ("litellm.llms.codestral.completion.handler", "CodestralTextCompletion"),
        "CohereModelInfo": ("litellm.llms.cohere.common_utils", "CohereModelInfo"),
        "DatabricksBase": ("litellm.llms.databricks.common_utils", "DatabricksBase"),
        "DatabricksEmbeddingHandler": ("litellm.llms.databricks.embed.handler", "DatabricksEmbeddingHandler"),
        "DeferredReasoningDropWarnings": (
            "litellm.llms.openai.chat.gpt_reasoning_transformation",
            "DeferredReasoningDropWarnings",
        ),
        "GDCGeminiConfig": ("litellm.llms.gdc.chat.transformation", "GDCGeminiConfig"),
        "GenAIHubOrchestration": ("litellm.llms.sap.chat.handler", "GenAIHubOrchestration"),
        "GoogleBatchEmbeddings": (
            "litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler",
            "GoogleBatchEmbeddings",
        ),
        "GroqChatCompletion": ("litellm.llms.groq.chat.handler", "GroqChatCompletion"),
        "HerokuChatConfig": ("litellm.llms.heroku.chat.transformation", "HerokuChatConfig"),
        "HuggingFaceEmbedding": ("litellm.llms.huggingface.embedding.handler", "HuggingFaceEmbedding"),
        "IBMWatsonXMixin": ("litellm.llms.watsonx.common_utils", "IBMWatsonXMixin"),
        "JSONProviderRegistry": ("litellm.llms.openai_like.json_loader", "JSONProviderRegistry"),
        "LemonadeChatConfig": ("litellm.llms.lemonade.chat.transformation", "LemonadeChatConfig"),
        "NativeOutputAttemptResult": ("litellm.llms.bedrock.chat.native_output_fallback", "NativeOutputAttemptResult"),
        "NativeOutputFallback": ("litellm.llms.bedrock.common_utils", "NativeOutputFallback"),
        "NvidiaRivaAudioTranscription": (
            "litellm.llms.nvidia_riva.audio_transcription.handler",
            "NvidiaRivaAudioTranscription",
        ),
        "NvidiaRivaAudioTranscriptionConfig": (
            "litellm.llms.nvidia_riva.audio_transcription.transformation",
            "NvidiaRivaAudioTranscriptionConfig",
        ),
        "OVHCloudChatConfig": ("litellm.llms.ovhcloud.chat.transformation", "OVHCloudChatConfig"),
        "LiteLLMCompletionResponsesConfig": (
            "litellm.responses.litellm_completion_transformation.transformation",
            "LiteLLMCompletionResponsesConfig",
        ),
        "OllamaResponseIdNormalizer": ("litellm.llms.ollama.common_utils", "OllamaResponseIdNormalizer"),
        "OpenAIAudioTranscription": ("litellm.llms.openai.transcriptions.handler", "OpenAIAudioTranscription"),
        "OpenAIChatCompletion": ("litellm.llms.openai.openai", "OpenAIChatCompletion"),
        "OpenAIGPT5Config": ("litellm.llms.openai.chat.gpt_reasoning_transformation", "OpenAIGPT5Config"),
        "OpenAIGPTConfig": ("litellm.llms.openai.chat.gpt_transformation", "OpenAIGPTConfig"),
        "OpenAIImageVariationsHandler": (
            "litellm.llms.openai.image_variations.handler",
            "OpenAIImageVariationsHandler",
        ),
        "OpenAILikeChatHandler": ("litellm.llms.openai_like.chat.handler", "OpenAILikeChatHandler"),
        "OpenAILikeEmbeddingHandler": ("litellm.llms.openai_like.embedding.handler", "OpenAILikeEmbeddingHandler"),
        "OpenAIRejectedResendError": ("litellm.llms.openai.common_utils", "OpenAIRejectedResendError"),
        "OpenAITextCompletion": ("litellm.llms.openai.completion.handler", "OpenAITextCompletion"),
        "PredibaseChatCompletion": ("litellm.llms.predibase.chat.handler", "PredibaseChatCompletion"),
        "SagemakerChatHandler": ("litellm.llms.sagemaker.chat.handler", "SagemakerChatHandler"),
        "SagemakerLLM": ("litellm.llms.sagemaker.completion.handler", "SagemakerLLM"),
        "SignsRequestsWithAWS": ("litellm.llms.bedrock.base_aws_llm", "SignsRequestsWithAWS"),
        "VertexAIGemmaModels": ("litellm.llms.vertex_ai.vertex_gemma_models.main", "VertexAIGemmaModels"),
        "VertexAIModelGardenModels": ("litellm.llms.vertex_ai.vertex_model_garden.main", "VertexAIModelGardenModels"),
        "VertexAIModelRoute": ("litellm.llms.vertex_ai.common_utils", "VertexAIModelRoute"),
        "VertexAIPartnerModels": ("litellm.llms.vertex_ai.vertex_ai_partner_models.main", "VertexAIPartnerModels"),
        "VertexEmbedding": ("litellm.llms.vertex_ai.vertex_embeddings.embedding_handler", "VertexEmbedding"),
        "VertexGeminiConfig": (
            "litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini",
            "VertexGeminiConfig",
        ),
        "VertexImageGeneration": (
            "litellm.llms.vertex_ai.image_generation.image_generation_handler",
            "VertexImageGeneration",
        ),
        "VertexLLM": ("litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini", "VertexLLM"),
        "VertexMultimodalEmbedding": (
            "litellm.llms.vertex_ai.multimodal_embeddings.embedding_handler",
            "VertexMultimodalEmbedding",
        ),
        "WatsonXChatHandler": ("litellm.llms.watsonx.chat.handler", "WatsonXChatHandler"),
        "aleph_alpha": ("litellm.llms.deprecated_providers", "aleph_alpha"),
        "anthropic_server_tool_call_params": (
            "litellm.llms.anthropic.common_utils",
            "anthropic_server_tool_call_params",
        ),
        "anthropic_server_tool_calls": ("litellm.llms.anthropic.common_utils", "anthropic_server_tool_calls"),
        "anthropic_stop_reason": ("litellm.llms.anthropic.messages.native.utils", "anthropic_stop_reason"),
        "azure_ai_supports_native_responses": (
            "litellm.llms.azure_ai.common_utils",
            "azure_ai_supports_native_responses",
        ),
        "azure_anthropic_messages_url": (
            "litellm.llms.azure_ai.anthropic.transformation",
            "azure_anthropic_messages_url",
        ),
        "bedrock_declared_cache_point_support": (
            "litellm.llms.bedrock.common_utils",
            "bedrock_declared_cache_point_support",
        ),
        "bedrock_mantle_chat_config": (
            "litellm.llms.bedrock_mantle.chat.claude_transformation",
            "bedrock_mantle_chat_config",
        ),
        "bedrock_model_reaches_converse_by_default": (
            "litellm.llms.bedrock.common_utils",
            "bedrock_model_reaches_converse_by_default",
        ),
        "bedrock_price_region": ("litellm.llms.bedrock.common_utils", "bedrock_price_region"),
        "bedrock_route_for_request": ("litellm.llms.bedrock.common_utils", "bedrock_route_for_request"),
        "bedrock_served_endpoint": ("litellm.llms.bedrock.common_utils", "bedrock_served_endpoint"),
        "bedrock_strict_tools_fallback": ("litellm.llms.bedrock.common_utils", "bedrock_strict_tools_fallback"),
        "build_openai_client": ("litellm.llms.openai.workload_identity", "build_openai_client"),
        "call_with_native_output_fallback": (
            "litellm.llms.bedrock.chat.native_output_fallback",
            "call_with_native_output_fallback",
        ),
        "call_with_unresolved_arn_thinking_hint": (
            "litellm.llms.bedrock.chat.unresolved_arn_thinking_hint",
            "call_with_unresolved_arn_thinking_hint",
        ),
        "chat_usage_with_copilot_cache": ("litellm.llms.github_copilot.usage", "chat_usage_with_copilot_cache"),
        "check_dynamic_azure_params": ("litellm.llms.azure.azure", "check_dynamic_azure_params"),
        "cohere_embed": ("litellm.llms.cohere.embed", "handler"),
        "default_azure_api_version": ("litellm.llms.azure.common_utils", "default_azure_api_version"),
        "deployment_model_info": ("litellm.llms.bedrock.common_utils", "deployment_model_info"),
        "for_bedrock_json_tool_retry": ("litellm.llms.bedrock.common_utils", "for_bedrock_json_tool_retry"),
        "foundry_chat_rejects_function_tools_while_reasoning": (
            "litellm.llms.azure_ai.common_utils",
            "foundry_chat_rejects_function_tools_while_reasoning",
        ),
        "get_api_key_from_env": ("litellm.llms.gemini.common_utils", "get_api_key_from_env"),
        "get_openai_credentials": ("litellm.llms.openai.common_utils", "get_openai_credentials"),
        "get_vertex_ai_model_route": ("litellm.llms.vertex_ai.common_utils", "get_vertex_ai_model_route"),
        "has_explicit_azure_entra_credentials": (
            "litellm.llms.azure.common_utils",
            "has_explicit_azure_entra_credentials",
        ),
        "infer_openai_data_residency": ("litellm.llms.openai.data_residency", "infer_openai_data_residency"),
        "is_bedrock_service_tier_rejection": ("litellm.llms.bedrock.common_utils", "is_bedrock_service_tier_rejection"),
        "is_claude_tool_target": ("litellm.llms.anthropic.common_utils", "is_claude_tool_target"),
        "is_foundry_project_agent": ("litellm.llms.azure_ai.common_utils", "is_foundry_project_agent"),
        "is_native_vertex_batch_output_row": (
            "litellm.llms.vertex_ai.batches.transformation",
            "is_native_vertex_batch_output_row",
        ),
        "is_opencode_api_base": ("litellm.llms.opencode.common_utils", "is_opencode_api_base"),
        "is_snowflake_claude_model": ("litellm.llms.snowflake.chat.transformation", "is_snowflake_claude_model"),
        "is_vertex_labels_header": ("litellm.llms.vertex_ai.request_labels", "is_vertex_labels_header"),
        "is_vertex_muse_model": ("litellm.llms.vertex_ai.responses.transformation", "is_vertex_muse_model"),
        "merge_anthropic_beta_headers": ("litellm.llms.anthropic.common_utils", "merge_anthropic_beta_headers"),
        "minimax_safety_error": ("litellm.llms.minimax.common_utils", "minimax_safety_error"),
        "missing_json_provider_key_error": ("litellm.llms.openai_like.common_utils", "missing_json_provider_key_error"),
        "native_vertex_batch_row_model": (
            "litellm.llms.vertex_ai.batches.transformation",
            "native_vertex_batch_row_model",
        ),
        "native_vertex_batch_row_stats": (
            "litellm.llms.vertex_ai.batches.transformation",
            "native_vertex_batch_row_stats",
        ),
        "nlp_cloud_chat_completion": ("litellm.llms.nlp_cloud.chat.handler", "completion"),
        "ollama": ("litellm.llms.ollama.completion", "handler"),
        "oobabooga": ("litellm.llms.oobabooga.chat", "oobabooga"),
        "openai_chat_refusal_text": ("litellm.llms.anthropic.messages.native.utils", "openai_chat_refusal_text"),
        "openrouter_model_supports_cache_control": (
            "litellm.llms.openrouter.chat.transformation",
            "openrouter_model_supports_cache_control",
        ),
        "petals_handler": ("litellm.llms.petals.completion", "handler"),
        "raise_bigmodel_business_error": ("litellm.llms.bigmodel.common_utils", "raise_bigmodel_business_error"),
        "redact_vertex_ai_metadata_from_litellm_params": (
            "litellm.llms.vertex_ai.common_utils",
            "redact_vertex_ai_metadata_from_litellm_params",
        ),
        "redact_vertex_ai_metadata_from_logged_object": (
            "litellm.llms.vertex_ai.common_utils",
            "redact_vertex_ai_metadata_from_logged_object",
        ),
        "replicate_chat_completion": ("litellm.llms.replicate.chat.handler", "completion"),
        "resolve_azure_api_key": ("litellm.llms.azure.common_utils", "resolve_azure_api_key"),
        "run_aws_signing": ("litellm.llms.bedrock.base_aws_llm", "run_aws_signing"),
        "run_off_loop_if_aws": ("litellm.llms.bedrock.base_aws_llm", "run_off_loop_if_aws"),
        "supports_anthropic_cache_control": ("litellm.llms.anthropic.common_utils", "supports_anthropic_cache_control"),
        "titan_embedding_usage_from_batch_output": (
            "litellm.llms.bedrock.batches.transformation",
            "titan_embedding_usage_from_batch_output",
        ),
        "uses_azure_entra_id_auth": ("litellm.llms.azure.common_utils", "uses_azure_entra_id_auth"),
        "validated_object_mapping": ("litellm.llms.anthropic.common_utils", "validated_object_mapping"),
        "vertex_ai_non_gemini": ("litellm.llms.vertex_ai", "vertex_ai_non_gemini"),
        "vllm_handler": ("litellm.llms.vllm.completion", "handler"),
        "with_canonical_authorization": ("litellm.llms.openai_like.common_utils", "with_canonical_authorization"),
        "without_bedrock_route_prefix": ("litellm.llms.bedrock.common_utils", "without_bedrock_route_prefix"),
    }
)

PROVIDER_INSTANCES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "base_llm_http_handler": "BaseLLMHTTPHandler",
        "anthropic_chat_completions": "AnthropicChatCompletion",
        "azure_ai_embedding": "AzureAIEmbedding",
        "azure_anthropic_chat_completions": "AzureAnthropicChatCompletion",
        "azure_audio_transcriptions": "AzureAudioTranscription",
        "azure_chat_completions": "AzureChatCompletion",
        "azure_o1_chat_completions": "AzureOpenAIO1ChatCompletion",
        "azure_text_completions": "AzureTextCompletion",
        "bedrock_converse_chat_completion": "BedrockConverseLLM",
        "bedrock_embedding": "BedrockEmbedding",
        "bedrock_image_edit": "BedrockImageEdit",
        "bedrock_image_generation": "BedrockImageGeneration",
        "bytez_transformation": "BytezChatConfig",
        "codestral_text_completions": "CodestralTextCompletion",
        "databricks_embedding": "DatabricksEmbeddingHandler",
        "gdc_transformation": "GDCGeminiConfig",
        "google_batch_embeddings": "GoogleBatchEmbeddings",
        "groq_chat_completions": "GroqChatCompletion",
        "heroku_transformation": "HerokuChatConfig",
        "huggingface_embed": "HuggingFaceEmbedding",
        "lemonade_transformation": "LemonadeChatConfig",
        "nvidia_riva_audio_transcriptions": "NvidiaRivaAudioTranscription",
        "openai_audio_transcriptions": "OpenAIAudioTranscription",
        "openai_chat_completions": "OpenAIChatCompletion",
        "openai_image_variations": "OpenAIImageVariationsHandler",
        "openai_like_chat_completion": "OpenAILikeChatHandler",
        "openai_like_embedding": "OpenAILikeEmbeddingHandler",
        "openai_text_completions": "OpenAITextCompletion",
        "ovhcloud_transformation": "OVHCloudChatConfig",
        "predibase_chat_completions": "PredibaseChatCompletion",
        "sagemaker_chat_completion": "SagemakerChatHandler",
        "sagemaker_llm": "SagemakerLLM",
        "sap_gen_ai_hub_chat_completions": "GenAIHubOrchestration",
        "sap_gen_ai_hub_emb": "GenAIHubOrchestration",
        "vertex_chat_completion": "VertexLLM",
        "vertex_embedding": "VertexEmbedding",
        "vertex_gemma_chat_completion": "VertexAIGemmaModels",
        "vertex_image_generation": "VertexImageGeneration",
        "vertex_model_garden_chat_completion": "VertexAIModelGardenModels",
        "vertex_multimodal_embedding": "VertexMultimodalEmbedding",
        "vertex_partner_models_chat_completion": "VertexAIPartnerModels",
        "watsonx_chat_completion": "WatsonXChatHandler",
    }
)

_PROVIDERS_PACKAGE: Final = "litellm.llms."
_CORE_DISTRIBUTION: Final = "litellm-core"


class ProviderNotInstalledError(ModuleNotFoundError):
    """The code of the provider a call resolved to is not part of this installation."""

    def __init__(self, provider: str, missing_module: str) -> None:
        self.provider: Final = provider
        super().__init__(
            f"The {provider!r} provider is not installed (no module {missing_module!r})."
            + f" Install it with `pip install '{_CORE_DISTRIBUTION}[{provider}]'`, or install `litellm` for every provider",
            name=missing_module,
        )


def provider_of(module_path: str) -> str | None:
    if not module_path.startswith(_PROVIDERS_PACKAGE):
        return None
    return module_path.removeprefix(_PROVIDERS_PACKAGE).partition(".")[0]


def import_provider_module(module_path: str) -> object:
    """Import `module_path`, naming the provider to install when its code is absent."""
    try:
        return importlib.import_module(module_path)
    except ModuleNotFoundError as error:
        provider: Final = provider_of(error.name or "")
        if provider is None or isinstance(error, ProviderNotInstalledError):
            raise
        if importlib.util.find_spec(f"{_PROVIDERS_PACKAGE}{provider}") is not None:
            raise
        raise ProviderNotInstalledError(provider, error.name or module_path) from error


_instances_lock: Final = threading.RLock()


def _load(name: str) -> object:
    class_name: Final = PROVIDER_INSTANCES.get(name)
    if class_name is not None:
        with _instances_lock:
            created: Final[Mapping[str, object]] = MappingProxyType(globals())
            if name in created:
                return created[name]
            provider_class: Final = __getattr__(class_name)
            assert isinstance(provider_class, type)
            instance_class: Final[type[object]] = provider_class
            return _keep(name, instance_class())
    location: Final = PROVIDER_ATTRIBUTES.get(name)
    if location is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attribute = location
    module: Final = import_provider_module(module_path)
    if not hasattr(module, attribute):
        return _keep(name, import_provider_module(f"{module_path}.{attribute}"))
    return _keep(name, getattr(module, attribute))


def _keep(name: str, value: object) -> object:
    setattr(sys.modules[__name__], name, value)
    return value


def __getattr__(name: str) -> object:
    return _load(name)


class BoundProviders(BoundAttributes):
    """The providers as one module reads them. A name set on that module, as a test patching
    `litellm.main.openai_chat_completions` does, wins over the shared provider."""

    __slots__ = ()

    def __init__(self, module_name: str) -> None:
        super().__init__(module_name, __name__)


def provider_attribute(name: str) -> object:
    """A module's `__getattr__` that keeps the provider names it reads through here importable from it."""
    if name in PROVIDER_ATTRIBUTES or name in PROVIDER_INSTANCES:
        return _load(name)
    raise AttributeError(name)


def provider_names() -> frozenset[str]:
    return frozenset(PROVIDER_ATTRIBUTES) | frozenset(PROVIDER_INSTANCES)
