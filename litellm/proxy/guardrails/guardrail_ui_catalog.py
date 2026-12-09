from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, TypedDict

from typing_extensions import ReadOnly

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.guardrails import (
    GuardrailUICatalogEntry,
    GuardrailUICategory,
    SupportedGuardrailIntegrations,
)


class _CatalogMetadataOverride(TypedDict, total=False):
    display_name: ReadOnly[str]
    description: ReadOnly[str]
    category: ReadOnly[GuardrailUICategory]
    default_mode: ReadOnly[str | tuple[str, ...]]
    default_on: ReadOnly[bool]
    logo_key: ReadOnly[str]
    tags: ReadOnly[tuple[str, ...]]


INTENTIONAL_UI_EXCLUSIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        SupportedGuardrailIntegrations.CUSTOM_CODE.value: (
            "Configured through the dedicated Add Custom Code Guardrail modal "
            "rather than the generic guardrail form or Guardrail Garden."
        ),
        SupportedGuardrailIntegrations.LAKERA.value: (
            "Legacy Lakera v1 integration; the dashboard uses lakera_v2 (Lakera AI) instead."
        ),
    }
)

CUSTOM_UI_FORM_PROVIDERS: Final[frozenset[str]] = frozenset(
    {
        SupportedGuardrailIntegrations.LLM_AS_A_JUDGE.value,
    }
)

_CATALOG_METADATA_OVERRIDES: Final[Mapping[str, _CatalogMetadataOverride]] = MappingProxyType(
    {
        SupportedGuardrailIntegrations.LITELLM_CONTENT_FILTER.value: {
            "display_name": "LiteLLM Content Filter",
            "description": "Built-in pattern, keyword, and content category filtering.",
            "category": "litellm",
            "logo_key": "LiteLLM Content Filter",
            "tags": ("Content Filter", "LiteLLM"),
        },
        SupportedGuardrailIntegrations.DECISION_MODEL.value: {
            "display_name": "Decision Model",
            "description": "Pre-trained classifier guardrails for prompt injection, PII, toxicity, and safety.",
            "category": "decision_model",
            "logo_key": "Decision Model",
            "tags": ("Decision Model", "LiteLLM"),
        },
        SupportedGuardrailIntegrations.BEDROCK.value: {
            "display_name": "Amazon Bedrock",
            "description": "AWS-managed content filtering, denied topics, PII redaction, and contextual grounding.",
            "logo_key": "Amazon Bedrock",
            "tags": ("Content Safety", "PII", "AWS"),
        },
        SupportedGuardrailIntegrations.PRESIDIO.value: {
            "display_name": "Presidio PII",
            "description": "Detect, mask, or block sensitive PII entities using Microsoft Presidio.",
            "logo_key": "Presidio PII",
            "tags": ("PII", "Redaction"),
        },
        SupportedGuardrailIntegrations.LAKERA_V2.value: {
            "display_name": "Lakera AI",
            "description": "Real-time prompt injection, jailbreak, and content moderation via Lakera Guard v2.",
            "logo_key": "Lakera AI",
            "tags": ("Prompt Injection", "Moderation"),
        },
        SupportedGuardrailIntegrations.AZURE_PROMPT_SHIELD.value: {
            "display_name": "Azure Content Safety Prompt Shield",
            "description": "Detect direct and indirect prompt injection attacks with Azure AI Content Safety.",
            "logo_key": "Azure Content Safety Prompt Shield",
            "tags": ("Prompt Injection", "Azure"),
        },
        SupportedGuardrailIntegrations.AZURE_TEXT_MODERATIONS.value: {
            "display_name": "Azure Content Safety Text Moderation",
            "description": "Moderate hate, self-harm, sexual, and violence categories with Azure AI Content Safety.",
            "logo_key": "Azure Content Safety Text Moderation",
            "tags": ("Moderation", "Azure"),
        },
        SupportedGuardrailIntegrations.COMPRESR.value: {
            "display_name": "Compresr (context compression)",
            "description": "Compress long prompt contexts to reduce token usage and latency.",
            "tags": ("Context Compression", "Optimization"),
        },
        SupportedGuardrailIntegrations.CROWDSTRIKE_AIDR.value: {
            "display_name": "CrowdStrike AIDR Guardrail",
            "description": "AI detection and response for prompt injection, sensitive data, and policy violations.",
            "logo_key": "CrowdStrike AIDR Guardrail",
            "tags": ("AI Security", "Threat Detection"),
        },
        SupportedGuardrailIntegrations.DYNAMOAI.value: {
            "display_name": "DynamoAI Guardrails",
            "description": "Enterprise compliance, privacy, and safety policy enforcement via DynamoAI.",
            "tags": ("Compliance", "Safety"),
        },
        SupportedGuardrailIntegrations.GENERIC_GUARDRAIL_API.value: {
            "display_name": "Generic Guardrail API",
            "description": "Connect any custom HTTP guardrail service using LiteLLM's standard guardrail API contract.",
            "logo_key": "LiteLLM Content Filter",
            "tags": ("Custom API", "LiteLLM"),
        },
        SupportedGuardrailIntegrations.GRAYSWAN.value: {
            "display_name": "Gray Swan Guardrail",
            "description": "Adversarial safety and policy monitoring powered by Gray Swan Cygnal.",
            "tags": ("Prompt Injection", "Safety"),
        },
        SupportedGuardrailIntegrations.HEADROOM.value: {
            "display_name": "Headroom",
            "description": "Optimize and compress LLM request context to cut token cost while preserving quality.",
            "tags": ("Context Compression", "Optimization"),
        },
        SupportedGuardrailIntegrations.HIDDENLAYER.value: {
            "display_name": "Hiddenlayer Guardrail",
            "description": "AI threat detection and prompt/response inspection powered by HiddenLayer AIDR.",
            "tags": ("AI Security", "Threat Detection"),
        },
        SupportedGuardrailIntegrations.HIDE_SECRETS.value: {
            "display_name": "Hide Secrets",
            "description": (
                "Automatically detect and mask API keys, tokens, and secrets before prompts leave the proxy."
            ),
            "logo_key": "Hide Secrets",
            "tags": ("Secrets", "DLP", "LiteLLM"),
        },
        SupportedGuardrailIntegrations.IBM_GUARDRAILS.value: {
            "display_name": "IBM Guardrails Detector",
            "description": "Content and safety detection using IBM FMS Guardrails Detectors.",
            "tags": ("Detection", "Enterprise"),
        },
        SupportedGuardrailIntegrations.LLM_AS_A_JUDGE.value: {
            "display_name": "LiteLLM LLM as a Judge",
            "description": "Score and enforce custom natural-language evaluation criteria using a judge LLM.",
            "default_mode": ("pre_call", "post_call"),
            "logo_key": "LiteLLM LLM as a Judge",
            "tags": ("Evaluation", "LiteLLM"),
        },
        SupportedGuardrailIntegrations.MCP_END_USER_PERMISSION.value: {
            "display_name": "MCP End User Permission",
            "description": "Enforce end-user permission checks before invoking MCP tools.",
            "default_on": True,
            "logo_key": "LiteLLM Content Filter",
            "tags": ("MCP", "Access Control"),
        },
        SupportedGuardrailIntegrations.MCP_JWT_SIGNER.value: {
            "display_name": "MCP JWT Signer",
            "description": "Sign and attach verified JWT identity headers to outbound MCP server requests.",
            "default_on": True,
            "logo_key": "LiteLLM Content Filter",
            "tags": ("MCP", "Authentication"),
        },
        SupportedGuardrailIntegrations.MCP_SECURITY.value: {
            "display_name": "MCP Security",
            "description": "Block or alert on requests referencing unregistered MCP servers.",
            "logo_key": "LiteLLM Content Filter",
            "tags": ("MCP", "Security"),
        },
        SupportedGuardrailIntegrations.MICROSOFT_PURVIEW.value: {
            "display_name": "Microsoft Purview DLP",
            "description": "Enterprise data loss prevention and compliance auditing via Microsoft Purview.",
            "logo_key": "Microsoft Purview DLP",
            "tags": ("DLP", "Compliance", "Microsoft"),
        },
        SupportedGuardrailIntegrations.NOMA_V2.value: {
            "display_name": "Noma Security v2",
            "description": "Next-generation AI runtime security, prompt protection, and MCP inspection via Noma v2.",
            "logo_key": "Noma Security",
            "tags": ("AI Security", "MCP"),
        },
        SupportedGuardrailIntegrations.ONYX.value: {
            "display_name": "Onyx Guardrail",
            "description": "Input and output safety screening powered by Onyx Security.",
            "tags": ("AI Security", "Moderation"),
        },
        SupportedGuardrailIntegrations.OVALIX.value: {
            "display_name": "Ovalix Guardrail",
            "description": "Real-time prompt and response threat screening with Ovalix.",
            "tags": ("AI Security", "Moderation"),
        },
        SupportedGuardrailIntegrations.QOSTODIAN_NEXUS.value: {
            "display_name": "Qostodian Nexus",
            "description": "Sensitive data classification and DLP protection powered by Qohash Qostodian Nexus.",
            "logo_key": "Qostodian Nexus",
            "tags": ("DLP", "PII"),
        },
        SupportedGuardrailIntegrations.QUALIFIRE.value: {
            "display_name": "Qualifire",
            "description": "Hallucination, grounding, prompt injection, and policy checks via Qualifire.",
            "tags": ("Safety", "Hallucination"),
        },
        SupportedGuardrailIntegrations.RUBRIK.value: {
            "display_name": "Rubrik Guardrail",
            "description": "Prompt and response moderation powered by Rubrik Security Cloud.",
            "tags": ("AI Security", "Moderation"),
        },
        SupportedGuardrailIntegrations.SEMANTIC_GUARD.value: {
            "display_name": "Semantic Guard",
            "description": "Block or monitor prompts matching configurable embedding-based semantic routes.",
            "logo_key": "LiteLLM Content Filter",
            "tags": ("Semantic Routing", "LiteLLM"),
        },
        SupportedGuardrailIntegrations.SINGULR.value: {
            "display_name": "Singulr",
            "description": "Enterprise AI governance, DLP, and policy enforcement via Singulr.",
            "tags": ("Governance", "DLP"),
        },
        SupportedGuardrailIntegrations.TOOL_PERMISSION.value: {
            "display_name": "LiteLLM Tool Permission Guardrail",
            "description": "Allow or deny specific tool calls and arguments with regex-based rules.",
            "logo_key": "LiteLLM Content Filter",
            "tags": ("Tools", "Access Control", "LiteLLM"),
        },
        SupportedGuardrailIntegrations.TOOL_POLICY.value: {
            "display_name": "Tool Policy",
            "description": "Enforce per-tool input and output trust-chain policies across agent conversations.",
            "logo_key": "LiteLLM Content Filter",
            "tags": ("Tools", "Access Control", "LiteLLM"),
        },
        SupportedGuardrailIntegrations.TYPESAFE.value: {
            "display_name": "TypeSafe (Jev) Compaction",
            "description": "Compact and sanitize long tool-call and conversation histories with TypeSafe.",
            "tags": ("Context Compression", "Optimization"),
        },
        SupportedGuardrailIntegrations.VIGIL_GUARD.value: {
            "display_name": "Vigil Guard",
            "description": "Prompt injection, jailbreak, and policy detection via Vigil Guard.",
            "tags": ("Prompt Injection", "Safety"),
        },
    }
)


def _fallback_display_name(provider_id: str) -> str:
    return " ".join(part.capitalize() for part in provider_id.replace("/", " ").replace("-", " ").split("_") if part)


def _resolve_display_name(
    provider_id: str,
    guardrail_class: type[CustomGuardrail] | None,
    override: _CatalogMetadataOverride,
) -> str:
    if "display_name" in override:
        return override["display_name"]
    if guardrail_class is not None:
        config_model: Final = (  # pyright: ignore[reportUnknownVariableType]  # unparameterized base model
            guardrail_class.get_config_model()  # pyright: ignore[reportUnknownMemberType]  # base method
        )
        if config_model is not None:
            friendly_name: Final = config_model.ui_friendly_name()
            if friendly_name:
                return friendly_name
    return _fallback_display_name(provider_id)


def _resolve_default_mode(
    supported_modes: Sequence[str],
    override: _CatalogMetadataOverride,
) -> str | tuple[str, ...]:
    if "default_mode" in override:
        return override["default_mode"]
    if "pre_call" in supported_modes:
        return "pre_call"
    if supported_modes:
        return supported_modes[0]
    return "pre_call"


def _build_catalog_entry(
    provider_id: str,
    guardrail_class: type[CustomGuardrail] | None,
    supported_modes_by_provider: Mapping[str, Sequence[str]],
) -> GuardrailUICatalogEntry:
    override: Final = _CATALOG_METADATA_OVERRIDES.get(provider_id, {})
    exclusion_reason: Final = INTENTIONAL_UI_EXCLUSIONS.get(provider_id)
    display_name: Final = _resolve_display_name(provider_id, guardrail_class, override)
    supported_modes: Final = tuple(supported_modes_by_provider.get(provider_id, ()))
    description: Final = override.get(
        "description",
        f"Configure the {display_name} guardrail integration.",
    )
    return GuardrailUICatalogEntry(
        provider_id=provider_id,
        display_name=display_name,
        description=description,
        category=override.get("category", "partner"),
        show_in_garden=exclusion_reason is None,
        show_in_dropdown=exclusion_reason is None,
        default_mode=_resolve_default_mode(supported_modes, override),
        default_on=override.get("default_on", False),
        supported_modes=supported_modes,
        logo_key=override.get("logo_key", display_name),
        tags=tuple(override.get("tags", ("Guardrail",))),
        exclusion_reason=exclusion_reason,
    )


def build_guardrail_ui_catalog(
    guardrail_class_registry: Mapping[str, type[CustomGuardrail]],
    supported_modes_by_provider: Mapping[str, Sequence[str]],
) -> tuple[GuardrailUICatalogEntry, ...]:
    provider_ids: Final[tuple[str, ...]] = tuple(
        sorted(set(guardrail_class_registry.keys()) | {SupportedGuardrailIntegrations.HIDE_SECRETS.value})
    )
    return tuple(
        _build_catalog_entry(provider_id, guardrail_class_registry.get(provider_id), supported_modes_by_provider)
        for provider_id in provider_ids
    )
