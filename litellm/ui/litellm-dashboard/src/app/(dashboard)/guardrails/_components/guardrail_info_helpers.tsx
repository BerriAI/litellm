import type { ParseKeys, TFunction } from "i18next";
import i18n from "@/i18n/i18n";
import airiaLogo from "../../../../../public/assets/logos/airia.svg";
import aimSecurityLogo from "../../../../../public/assets/logos/aim_security.jpeg";
import aktoLogo from "../../../../../public/assets/logos/akto.svg";
import aliceLogo from "../../../../../public/assets/logos/alice.svg";
import llmShieldProxyLogo from "../../../../../public/assets/logos/llm_shield_proxy.svg";
import conductLogo from "../../../../../public/assets/logos/conduct.png";
import aporiaLogo from "../../../../../public/assets/logos/aporia.png";
import bedrockLogo from "../../../../../public/assets/logos/bedrock.svg";
import catoNetworksLogo from "../../../../../public/assets/logos/cato_networks.svg";
import collieaiLogo from "../../../../../public/assets/logos/collieai.svg";
import ciscoLogo from "../../../../../public/assets/logos/cisco.png";
import compresrLogo from "../../../../../public/assets/logos/compresr.png";
import crowdstrikeLogo from "../../../../../public/assets/logos/crowdstrike.png";
import deepkeepLogo from "../../../../../public/assets/logos/deepkeep.svg";
import dynamoaiLogo from "../../../../../public/assets/logos/dynamoai.png";
import enkryptAiLogo from "../../../../../public/assets/logos/enkrypt_ai.avif";
import googleLogo from "../../../../../public/assets/logos/google.svg";
import grayswanLogo from "../../../../../public/assets/logos/grayswan.png";
import guardrailsAiLogo from "../../../../../public/assets/logos/guardrails_ai.jpeg";
import hiddenlayerLogo from "../../../../../public/assets/logos/hiddenlayer.png";
import ibmLogo from "../../../../../public/assets/logos/ibm.png";
import javelinLogo from "../../../../../public/assets/logos/javelin.png";
import lakeraAiLogo from "../../../../../public/assets/logos/lakeraai.jpeg";
import lassoLogo from "../../../../../public/assets/logos/lasso.png";
import litellmLogo from "../../../../../public/assets/logos/litellm_monogram.svg";
import microsoftAzureLogo from "../../../../../public/assets/logos/microsoft_azure.svg";
import nomaSecurityLogo from "../../../../../public/assets/logos/noma_security.png";
import openaiSmallLogo from "../../../../../public/assets/logos/openai_small.svg";
import paloAltoNetworksLogo from "../../../../../public/assets/logos/palo_alto_networks.jpeg";
import pangeaLogo from "../../../../../public/assets/logos/pangea.png";
import pillarLogo from "../../../../../public/assets/logos/pillar.jpeg";
import promptSecurityLogo from "../../../../../public/assets/logos/prompt_security.png";
import promptguardLogo from "../../../../../public/assets/logos/promptguard.svg";
import qohashLogo from "../../../../../public/assets/logos/qohash.jpg";
import recoLogo from "../../../../../public/assets/logos/reco.png";
import repelloAiLogo from "../../../../../public/assets/logos/repelloai.png";
import rubrikLogo from "../../../../../public/assets/logos/rubrik.png";
import straikerLogo from "../../../../../public/assets/logos/straiker.svg";
import wingbackLogo from "../../../../../public/assets/logos/wingback.png";
import xecguardLogo from "../../../../../public/assets/logos/xecguard.svg";
import zscalerLogo from "../../../../../public/assets/logos/zscaler.svg";

// Legacy enum - keeping for backward compatibility
export enum GuardrailProviders {
  PresidioPII = "Presidio PII",
  Bedrock = "Bedrock Guardrail",
  Lakera = "Lakera",
}

// Dynamic guardrail providers object - populated from API response
export let DynamicGuardrailProviders: Record<string, string> = {};

const LEGACY_PROVIDER_ID_TO_KEY: Record<string, string> = {
  presidio: "PresidioPII",
  bedrock: "Bedrock",
  lakera_v2: "Lakera",
  llm_as_a_judge: "LlmAsAJudge",
};

export const providerIdToProviderKey = (providerId: string): string => {
  if (Object.prototype.hasOwnProperty.call(LEGACY_PROVIDER_ID_TO_KEY, providerId)) {
    return LEGACY_PROVIDER_ID_TO_KEY[providerId];
  }
  return providerId
    .split("_")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join("");
};

const getValidUiFriendlyName = (value: unknown): string | null => {
  if (!value || typeof value !== "object" || !("ui_friendly_name" in value)) {
    return null;
  }
  const friendlyName = (value as { ui_friendly_name?: unknown }).ui_friendly_name;
  return typeof friendlyName === "string" && friendlyName.trim().length > 0 ? friendlyName : null;
};

// Function to populate dynamic providers from API response
export const populateGuardrailProviders = (providerParamsResponse: Record<string, unknown>) => {
  const providers: Record<string, string> = {};

  // Legacy hardcoded providers for backward compatibility
  providers.PresidioPII = "Presidio PII";
  providers.Bedrock = "Bedrock Guardrail";
  providers.Lakera = "Lakera";
  providers.LlmAsAJudge = "LiteLLM LLM as a Judge";

  // Add dynamic providers from API response
  Object.entries(providerParamsResponse).forEach(([key, value]) => {
    const friendlyName = getValidUiFriendlyName(value);
    if (friendlyName) {
      const providerKey = providerIdToProviderKey(key);
      providers[providerKey] = friendlyName;
    }
  });

  DynamicGuardrailProviders = providers;
  return providers;
};

// Function to get current guardrail providers (dynamic or fallback to legacy)
export const getGuardrailProviders = () => {
  return Object.keys(DynamicGuardrailProviders).length > 0 ? DynamicGuardrailProviders : GuardrailProviders;
};

export const guardrail_provider_map: Record<string, string> = {
  PresidioPII: "presidio",
  Bedrock: "bedrock",
  Lakera: "lakera_v2",
  LitellmContentFilter: "litellm_content_filter",
  ToolPermission: "tool_permission",
  BlockCodeExecution: "block_code_execution",
  Promptguard: "promptguard",
  LlmAsAJudge: "llm_as_a_judge",
  Xecguard: "xecguard",
  Deepkeep: "deepkeep",
  QostodianNexus: "qostodian_nexus",
  Repelloai: "repelloai",
  Alice: "alice",
  LlmShieldProxy: "llm_shield_proxy",
  "LLM Shield Proxy": "llm_shield_proxy",
  Conduct: "conduct",
  DecisionModel: "decision_model",
  Collieai: "collieai",
};

// Search aliases matched alongside the provider label in the add-guardrail provider combobox
export const guardrail_provider_search_aliases: Record<string, string[]> = {
  decision_model: ["jev", "typesafe", "prompt injection", "jailbreak", "decision"],
};

// Function to populate provider map from API response - updates the original map
export const populateGuardrailProviderMap = (providerParamsResponse: Record<string, unknown>) => {
  // Add dynamic providers from API response directly to the main map
  Object.entries(providerParamsResponse).forEach(([key, value]) => {
    const friendlyName = getValidUiFriendlyName(value);
    if (friendlyName) {
      const providerKey = providerIdToProviderKey(key);
      guardrail_provider_map[providerKey] = key; // Add directly to the main map
    }
  });
};

// Normalizes a form "mode" value (string, string[], or empty) into a string array
export const toModeArray = (raw: unknown): string[] => {
  if (Array.isArray(raw)) return raw.filter((m): m is string => typeof m === "string");
  if (typeof raw === "string") return [raw];
  return [];
};

export type LoggingOnlyScope = "input" | "output";
export type LoggingOnlyScopeChoice = "default" | LoggingOnlyScope;
export type LoggingOnlyScopeOption = { label: string; value: LoggingOnlyScopeChoice };

export const normalizeLoggingOnlyScopeChoice = (
  choice: LoggingOnlyScopeChoice,
  directionalScopeSupported: boolean,
): LoggingOnlyScopeChoice => (directionalScopeSupported || choice === "default" ? choice : "default");

const LOGGING_ONLY_SCOPE_OPTIONS: { labelKey: ParseKeys; value: LoggingOnlyScopeChoice }[] = [
  { labelKey: "guardrails.modeOptions.loggingOnlyScope.default", value: "default" },
  { labelKey: "guardrails.modeOptions.loggingOnlyScope.input", value: "input" },
  { labelKey: "guardrails.modeOptions.loggingOnlyScope.output", value: "output" },
];

export const loggingOnlyScopeToChoice = (v: string | null | undefined): LoggingOnlyScopeChoice =>
  v === "input" || v === "output" ? v : "default";

export const choiceToLoggingOnlyScope = (choice: LoggingOnlyScopeChoice | undefined): LoggingOnlyScope | null =>
  choice === "input" || choice === "output" ? choice : null;

export const loggingOnlyContinueFromParams = (
  litellmParams:
    | {
        logging_only_scope?: string | null;
        logging_only_continue_on_input_failure?: boolean | null;
      }
    | null
    | undefined,
): boolean =>
  litellmParams?.logging_only_continue_on_input_failure === true &&
  (litellmParams?.logging_only_scope === null || litellmParams?.logging_only_scope === undefined);

export const effectiveLoggingOnlyContinue = (
  choice: LoggingOnlyScopeChoice | undefined,
  toggle: boolean | undefined,
): boolean => choice === "default" && toggle === true;

export const getLoggingOnlyScopeUpdate = (
  litellmParams:
    | {
        logging_only_scope?: string | null;
        logging_only_continue_on_input_failure?: boolean | null;
      }
    | null
    | undefined,
  choice: LoggingOnlyScopeChoice | undefined,
  continueToggle: boolean | undefined,
): { logging_only_scope?: LoggingOnlyScope | null; logging_only_continue_on_input_failure?: boolean } => {
  if (
    choice === undefined ||
    (choice === loggingOnlyScopeToChoice(litellmParams?.logging_only_scope) &&
      effectiveLoggingOnlyContinue(choice, continueToggle) === loggingOnlyContinueFromParams(litellmParams))
  )
    return {};
  return {
    logging_only_scope: choiceToLoggingOnlyScope(choice),
    logging_only_continue_on_input_failure: effectiveLoggingOnlyContinue(choice, continueToggle),
  };
};

export const formatLoggingOnlyScope = (v: string | null | undefined, t: TFunction = i18n.t.bind(i18n)): string => {
  if (v === "input") return t("guardrails.modeOptions.loggingOnlyScope.input");
  if (v === "output") return t("guardrails.modeOptions.loggingOnlyScope.output");
  return t("guardrails.modeOptions.loggingOnlyScope.default");
};

export const modeIncludesLoggingOnly = (raw: unknown): boolean => {
  if (toModeArray(raw).includes("logging_only")) return true;
  if (raw === null || typeof raw !== "object") return false;

  const { tags, default: fallback } = raw as { tags?: Record<string, unknown>; default?: unknown };
  const taggedModes =
    tags && typeof tags === "object"
      ? Object.values(tags).some((mode) => toModeArray(mode).includes("logging_only"))
      : false;
  return toModeArray(fallback).includes("logging_only") || taggedModes;
};

export const getLoggingOnlyScopeOptions = (
  directionalScopeSupported: boolean,
  t: TFunction = i18n.t.bind(i18n),
): LoggingOnlyScopeOption[] =>
  LOGGING_ONLY_SCOPE_OPTIONS.filter((option) => directionalScopeSupported || option.value === "default").map(
    ({ labelKey, value }) => ({ label: t(labelKey), value }),
  );

export const supportsDirectionalLoggingOnlyScope = (
  settings: { providers_without_directional_logging_only_scope?: string[] } | null,
  selectedProvider: string | null,
): boolean => {
  const providerKey = selectedProvider
    ? (
        guardrail_provider_map[selectedProvider] ??
        Object.values(guardrail_provider_map).find((value) => value.toLowerCase() === selectedProvider.toLowerCase())
      )?.toLowerCase()
    : null;
  return !providerKey || !settings?.providers_without_directional_logging_only_scope?.includes(providerKey);
};

export const formatGuardrailMode = (raw: unknown): string => {
  const flat: string[] = toModeArray(raw);
  if (flat.length > 0) return flat.join(", ");
  if (raw === null || typeof raw !== "object") return "";

  const { tags, default: fallback } = raw as { tags?: Record<string, unknown>; default?: unknown };
  const tagged: string[] = tags && typeof tags === "object" ? Object.values(tags).flatMap(toModeArray) : [];
  const modes: string[] = Array.from(new Set([...toModeArray(fallback), ...tagged]));
  return modes.length > 0 ? i18n.t("guardrails.modeDisplay.tagBased", { modes: modes.join(", ") }) : "";
};

// Resolves the supported modes for the selected provider, falling back to the global list
export const getSupportedModesForProvider = (
  settings: { supported_modes?: string[]; supported_modes_by_provider?: Record<string, string[]> } | null,
  selectedProvider: string | null,
): string[] | undefined => {
  const providerKey = selectedProvider ? guardrail_provider_map[selectedProvider]?.toLowerCase() : null;
  const perProvider =
    providerKey && settings?.supported_modes_by_provider
      ? settings.supported_modes_by_provider[providerKey]
      : undefined;
  return perProvider ?? settings?.supported_modes;
};

// Decides if we should render the PII config settings for a given provider
// For now we only support PII config settings for Presidio PII
export const shouldRenderPIIConfigSettings = (provider: string | null) => {
  if (!provider) {
    return false;
  }
  // Check both dynamic and legacy providers
  const currentProviders = getGuardrailProviders();
  const providerEnum = currentProviders[provider as keyof typeof currentProviders];
  return providerEnum === "Presidio PII";
};

// Decides if we should render the Azure Text Moderation config settings for a given provider
export const shouldRenderAzureTextModerationConfigSettings = (provider: string | null) => {
  if (!provider) {
    return false;
  }
  // Check both dynamic and legacy providers
  const currentProviders = getGuardrailProviders();
  const providerEnum = currentProviders[provider as keyof typeof currentProviders];
  return providerEnum === "Azure Content Safety Text Moderation";
};

// Decides if we should render the Content Filter config settings for a given provider
export const shouldRenderContentFilterConfigSettings = (provider: string | null) => {
  if (!provider) {
    return false;
  }
  // Check both dynamic and legacy providers
  const currentProviders = getGuardrailProviders();
  const providerEnum = currentProviders[provider as keyof typeof currentProviders];
  return providerEnum === "LiteLLM Content Filter";
};

export const shouldRenderLLMJudgeFields = (provider: string | null) => {
  if (!provider) return false;
  return guardrail_provider_map[provider] === "llm_as_a_judge";
};

export const shouldRenderDecisionModelFields = (provider: string | null) => {
  if (!provider) return false;
  return guardrail_provider_map[provider] === "decision_model";
};

export const guardrailLogoMap = {
  "Zscaler AI Guard": zscalerLogo.src,
  "Presidio PII": microsoftAzureLogo.src,
  "Bedrock Guardrail": bedrockLogo.src,
  Lakera: lakeraAiLogo.src,
  "Azure Content Safety Prompt Shield": microsoftAzureLogo.src,
  "Azure Content Safety Text Moderation": microsoftAzureLogo.src,
  "Aporia AI": aporiaLogo.src,
  "PANW Prisma AIRS": paloAltoNetworksLogo.src,
  "Cisco AI Defense": ciscoLogo.src,
  "Noma Security": nomaSecurityLogo.src,
  "Javelin Guardrails": javelinLogo.src,
  "Pillar Guardrail": pillarLogo.src,
  "Google Cloud Model Armor": googleLogo.src,
  "Guardrails AI": guardrailsAiLogo.src,
  "Lasso Guardrail": lassoLogo.src,
  "Pangea Guardrail": pangeaLogo.src,
  "AIM Guardrail": aimSecurityLogo.src,
  "Cato Networks Guardrail": catoNetworksLogo.src,
  "OpenAI Moderation": openaiSmallLogo.src,
  EnkryptAI: enkryptAiLogo.src,
  "Prompt Security": promptSecurityLogo.src,
  PromptGuard: promptguardLogo.src,
  XecGuard: xecguardLogo.src,
  "LiteLLM Content Filter": litellmLogo.src,
  "LiteLLM LLM as a Judge": litellmLogo.src,
  "Hide Secrets": litellmLogo.src,
  Akto: aktoLogo.src,
  "DeepKeep AI Firewall": deepkeepLogo.src,
  "Qostodian Nexus": qohashLogo.src,
  "RepelloAI Argus": repelloAiLogo.src,
  Straiker: straikerLogo.src,
  Alice: aliceLogo.src,
  "Microsoft Agent 365": microsoftAzureLogo.src,
  "LLM Shield Proxy": llmShieldProxyLogo.src,
  "Conduct Guard": conductLogo.src,
  Wingback: wingbackLogo.src,
  "Airia Guardrail": airiaLogo.src,
  CollieAi: collieaiLogo.src,
  Reco: recoLogo.src,
  "CrowdStrike AIDR Guardrail": crowdstrikeLogo.src,
  "Decision Model": litellmLogo.src,
  "Compresr (context compression)": compresrLogo.src,
  "DynamoAI Guardrails": dynamoaiLogo.src,
  "Gray Swan Guardrail": grayswanLogo.src,
  "Hiddenlayer Guardrail": hiddenlayerLogo.src,
  "IBM Guardrails Detector": ibmLogo.src,
  "Microsoft Purview DLP": microsoftAzureLogo.src,
  "Noma Security v2": nomaSecurityLogo.src,
  "Rubrik Guardrail": rubrikLogo.src,
} satisfies Record<string, string>;

export const getGuardrailLogo = (displayName: string): string | undefined =>
  Object.prototype.hasOwnProperty.call(guardrailLogoMap, displayName)
    ? guardrailLogoMap[displayName as keyof typeof guardrailLogoMap]
    : undefined;

export const getGuardrailLogoAndName = (guardrailValue: string): { logo: string; displayName: string } => {
  if (!guardrailValue) {
    return { logo: "", displayName: "-" };
  }

  // Find the enum key by matching guardrail_provider_map values
  const enumKey = Object.keys(guardrail_provider_map).find(
    (key) => guardrail_provider_map[key].toLowerCase() === guardrailValue.toLowerCase(),
  );

  if (!enumKey) {
    return { logo: "", displayName: guardrailValue };
  }

  // Get the display name from current GuardrailProviders and logo from map
  const currentProviders = getGuardrailProviders();
  const displayName = currentProviders[enumKey as keyof typeof currentProviders];
  const logo = getGuardrailLogo(displayName ?? "") ?? "";

  return { logo, displayName: displayName || guardrailValue };
};

/** Tri-state UI value for `litellm_params.skip_system_message_in_guardrail` (inherit = use global). */
export type SkipSystemMessageChoice = "inherit" | "yes" | "no";

export function skipSystemMessageToChoice(v: boolean | null | undefined): SkipSystemMessageChoice {
  if (v === true) return "yes";
  if (v === false) return "no";
  return "inherit";
}

/** Create flow: omit key when inheriting global default. */
export function choiceToSkipSystemForCreate(choice: SkipSystemMessageChoice | undefined): boolean | undefined {
  if (choice === "yes") return true;
  if (choice === "no") return false;
  return undefined;
}

/** Tri-state UI value for `litellm_params.skip_tool_message_in_guardrail` (inherit = use global). */
export type SkipToolMessageChoice = "inherit" | "yes" | "no";

export function skipToolMessageToChoice(v: boolean | null | undefined): SkipToolMessageChoice {
  if (v === true) return "yes";
  if (v === false) return "no";
  return "inherit";
}

/** Create flow: omit key when inheriting global default. */
export function choiceToSkipToolForCreate(choice: SkipToolMessageChoice | undefined): boolean | undefined {
  if (choice === "yes") return true;
  if (choice === "no") return false;
  return undefined;
}

export const GUARDRAIL_STREAM_SCOPES = ["both", "streaming", "non_streaming"] as const;
export type GuardrailStreamScope = (typeof GUARDRAIL_STREAM_SCOPES)[number];

export const STREAM_SCOPE_OPTIONS: { value: GuardrailStreamScope; labelKey: ParseKeys }[] = [
  { value: "both", labelKey: "guardrails.modeOptions.streamScope.both" },
  { value: "streaming", labelKey: "guardrails.modeOptions.streamScope.streaming" },
  { value: "non_streaming", labelKey: "guardrails.modeOptions.streamScope.nonStreaming" },
];

export const isGuardrailStreamScope = (value: unknown): value is GuardrailStreamScope =>
  value === "both" || value === "streaming" || value === "non_streaming";

export const streamScopeForMode = (raw: unknown, mode: string): GuardrailStreamScope => {
  if (isGuardrailStreamScope(raw)) return raw;
  if (raw !== null && typeof raw === "object" && !Array.isArray(raw)) {
    const value = (raw as Record<string, unknown>)[mode];
    if (isGuardrailStreamScope(value)) return value;
  }
  return "both";
};

export const streamScopeByModeFromConfig = (raw: unknown, modes: string[]): Record<string, GuardrailStreamScope> =>
  Object.fromEntries(modes.map((mode) => [mode, streamScopeForMode(raw, mode)]));

export const streamScopePayload = (
  modes: string[],
  scopes: Record<string, GuardrailStreamScope>,
): GuardrailStreamScope | Record<string, GuardrailStreamScope> | undefined => {
  const perMode: Record<string, GuardrailStreamScope> = Object.fromEntries(
    modes.map((mode) => [mode, scopes[mode] ?? "both"]),
  );
  const values = Object.values(perMode);
  if (values.length === 0 || values.every((scope) => scope === "both")) return undefined;
  const unique = new Set(values);
  if (unique.size === 1) return values[0];
  return Object.fromEntries(Object.entries(perMode).filter((entry) => entry[1] !== "both"));
};

export const formatGuardrailStreamScope = (raw: unknown, t: TFunction = i18n.t.bind(i18n)): string => {
  if (isGuardrailStreamScope(raw)) {
    const option = STREAM_SCOPE_OPTIONS.find((candidate) => candidate.value === raw);
    return option ? t(option.labelKey) : raw;
  }
  if (raw !== null && typeof raw === "object" && !Array.isArray(raw)) {
    const entries = Object.entries(raw as Record<string, unknown>).filter(
      (entry): entry is [string, GuardrailStreamScope] => isGuardrailStreamScope(entry[1]),
    );
    if (entries.length === 0) return "";
    return entries.map(([mode, scope]) => `${mode}: ${formatGuardrailStreamScope(scope, t)}`).join(", ");
  }
  return "";
};

export const streamScopeForUpdate = (
  modes: string[],
  nextByMode: Record<string, GuardrailStreamScope>,
  previousRaw: unknown,
  previousModes: string[] = modes,
): GuardrailStreamScope | Record<string, GuardrailStreamScope> | undefined => {
  const previousMap: Record<string, unknown> =
    previousRaw !== null && typeof previousRaw === "object" && !Array.isArray(previousRaw)
      ? (previousRaw as Record<string, unknown>)
      : {};
  const preserved: Record<string, GuardrailStreamScope> = Object.fromEntries(
    Object.entries(previousMap).filter(
      (entry): entry is [string, GuardrailStreamScope] => !modes.includes(entry[0]) && isGuardrailStreamScope(entry[1]),
    ),
  );
  const nextModes = [...modes, ...Object.keys(preserved)];
  const nextStreamScope = streamScopePayload(nextModes, {
    ...preserved,
    ...Object.fromEntries(modes.map((mode) => [mode, nextByMode[mode] ?? "both"])),
  });
  const previousCompareModes = Object.keys(previousMap).length > 0 ? Object.keys(previousMap) : previousModes;
  const previousStreamScope = streamScopePayload(
    previousCompareModes,
    streamScopeByModeFromConfig(previousRaw, previousCompareModes),
  );
  if (JSON.stringify(nextStreamScope ?? "both") === JSON.stringify(previousStreamScope ?? "both")) {
    return undefined;
  }
  return nextStreamScope ?? "both";
};
