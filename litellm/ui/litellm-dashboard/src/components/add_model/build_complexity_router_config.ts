import type { TFunction } from "i18next";
import i18n from "@/i18n/i18n";
import {
  isForecastClassifier,
  withoutForecastPromptOverrides,
  type CapabilitySettings,
  type FuseSettings,
} from "./forecast_classifier_config";
import type { ModelGroup } from "../llm_calls/fetch_models";
import { isHeuristicChain, type LocalHeuristic } from "./classifier_types";
import { KeywordTierRule } from "./KeywordTierRules";
import {
  type JevClassifierConfig,
  jevClassifierConfigSchema,
  normalizeJevClassifierConfig,
} from "./jev_classifier_config";
import {
  type CustomTierSet,
  type TierRow,
  CUSTOM_TIER_OMITTED_KEYS,
  activeTierName,
  sameTierIdentity,
  tierDefinitionsFromRows,
  tierRowById,
  tierRowByName,
} from "./tier_rows";
import { emptyKeywordTierRuleIndexes, serializeKeywordTierRules } from "./complexity_router_keywords";
import { type CustomDimension, type CustomDimensionRow } from "./custom_dimensions";
import { scorerKnobPayload } from "./heuristic_scoring_knobs";
import {
  TierModelParams,
  TierModelParamsByTier,
  normalizeTierModels,
  serializeTierModelConfigs,
} from "./complexity_router_tiers";
import {
  AdaptiveEligible,
  AdaptiveRouterWeights,
  ClassificationMode,
  ClassifierCallerSystemPrompt,
  ClassifierFallback,
  ClassifierLLMConfig,
  ClassifierType,
  ComplexityTierLabels,
  DEFAULT_CLASSIFICATION_MODE,
  ComplexityRouterConfigValue,
  ComplexityTiers,
  DimensionWeights,
  TIER_KEYS,
  effectiveClassifierType,
  TIER_DESCRIPTIONS,
  TierBoundaries,
  TokenThresholds,
  effectiveTierLabel,
  usesLlmClassifier,
  usesClassifierContext,
  usesCallerSystemPrompt,
} from "./ComplexityRouterConfig";

export type ClassifierVisionConfig = { enabled?: boolean; max_images?: number };
export type ClassifierLLMConfigWire = ClassifierLLMConfig & { vision?: ClassifierVisionConfig };
export interface ReminderMarkerPair {
  open: string;
  close: string;
}

/**
 * Drop an empty system_prompt so the payload carries an override only when there is one. The
 * backend rejects a blank string rather than reading it as "use the default", and sending `""`
 * would turn an untouched editor into a validation error.
 *
 * A custom prompt is the classifier's whole system role, so the backend also rejects a rubric preset
 * sent alongside one. Each branch rebuilds the object rather than spreading it, so a preset left on
 * the form state from before the prompt was written cannot reach the wire and fail the save.
 *
 * An untouched picker sends no rubric at all rather than a copy of the default it displays. The
 * backend reads absence as "use the default preset", so omitting it keeps a router the operator never
 * configured on whatever that default becomes, and keeps routers built here behaving the same as ones
 * written by hand in config.
 */
export const normalizeClassifierLlmConfig = ({
  model,
  timeout_ms,
  circuit_breaker_enabled,
  circuit_breaker_cooldown_seconds,
  max_output_tokens,
  reasoning_effort,
  classification_rubric,
  system_prompt,
  vision,
}: ClassifierLLMConfigWire): ClassifierLLMConfigWire =>
  system_prompt?.trim()
    ? {
        model,
        timeout_ms,
        ...(circuit_breaker_enabled !== undefined && { circuit_breaker_enabled }),
        ...(circuit_breaker_cooldown_seconds !== undefined && { circuit_breaker_cooldown_seconds }),
        ...(max_output_tokens !== undefined && { max_output_tokens }),
        ...(reasoning_effort && { reasoning_effort }),
        ...(vision && { vision }),
        system_prompt,
      }
    : {
        model,
        timeout_ms,
        ...(circuit_breaker_enabled !== undefined && { circuit_breaker_enabled }),
        ...(circuit_breaker_cooldown_seconds !== undefined && { circuit_breaker_cooldown_seconds }),
        ...(max_output_tokens !== undefined && { max_output_tokens }),
        ...(reasoning_effort && { reasoning_effort }),
        ...(classification_rubric && { classification_rubric }),
        ...(vision && { vision }),
      };

export interface StoredComplexityRouterConfig {
  tiers?: Record<string, unknown>;
  enable_non_reasoning_tier?: boolean;
  tier_model_configs?: unknown;
  default_model?: string | null;
  plan_mode_min_tier?: unknown;
  classification_prompt?: unknown;
  classification_examples?: unknown;
  heuristic_first_max_tier?: unknown;
  heuristic_first_max_context_tokens?: unknown;
  hybrid_boundary_margin?: unknown;
  tier_labels?: unknown;
  classifier_type?: ClassifierType | "oss_classifier";
  local_heuristic?: unknown;
  heuristic_v2_success_threshold?: unknown;
  capability_classifier_config?: unknown;
  llm_v2_config?: unknown;
  classifier_llm_config?: ClassifierLLMConfig;
  jev_classifier_config?: unknown;
  opensource_classifier_config?: unknown;
  classifier_context_window_size?: unknown;
  classifier_context_budget_chars?: unknown;
  classifier_context_per_turn_chars?: unknown;
  classifier_context_include_assistant_turns?: unknown;
  classifier_caller_system_prompt?: unknown;
  classifier_fallback?: unknown;
  classification_mode?: unknown;
  tier_boundaries?: unknown;
  token_thresholds?: unknown;
  dimension_weights?: unknown;
  custom_dimensions?: unknown;
  reasoning_override_min_score?: unknown;
  session_affinity?: unknown;
  session_affinity_ttl_seconds?: unknown;
  modality_routing?: unknown;
  modality_pin_override?: unknown;
  deployment_affinity?: unknown;
  adaptive?: boolean;
  adaptive_weights?: AdaptiveRouterWeights;
  tier_distance_penalty?: number;
  adaptive_eligible?: AdaptiveEligible;
  return_raw_model_name?: boolean;
  enable_context_window_escalation?: unknown;
  context_window_escalation_buffer?: unknown;
  cache_aware_routing?: unknown;
  cache_aware_routing_output_tokens?: unknown;
  cache_aware_routing_timeout_ms?: unknown;
  stall_escalation_enabled?: unknown;
  stall_escalation_window?: unknown;
  stall_escalation_repeat_threshold?: unknown;
  code_keywords?: unknown;
  reasoning_keywords?: unknown;
  technical_keywords?: unknown;
  simple_keywords?: unknown;
  plan_mode_patterns?: unknown;
  route_housekeeping_to_cheapest_tier?: unknown;
  housekeeping_patterns?: unknown;
  reminder_markers?: unknown;
  max_tokens_from_tier_model?: unknown;
  classifier_plugin_timeout_ms?: unknown;
}

export interface BuildComplexityRouterConfigParams {
  tiers: ComplexityTiers;
  enableNonReasoningTier?: boolean;
  customTierSet?: CustomTierSet;
  defaultModel: string | undefined;
  planModeMinTier: string | undefined;
  tierLabels: ComplexityTierLabels | undefined;
  classifierType: ClassifierType;
  localHeuristic?: LocalHeuristic;
  heuristicV2SuccessThreshold?: number;
  capabilityClassifierConfig?: CapabilitySettings;
  llmV2Config?: FuseSettings;
  classifierLlmConfig: ClassifierLLMConfigWire | undefined;
  jevClassifierConfig?: JevClassifierConfig;
  classifierContextWindowSize: number | undefined;
  classifierContextBudgetChars: number | undefined;
  classifierContextPerTurnChars?: number;
  classifierContextIncludeAssistantTurns: boolean | undefined;
  classifierCallerSystemPrompt?: ClassifierCallerSystemPrompt;
  classifierFallback: ClassifierFallback | undefined;
  classificationPrompt: string | undefined;
  classificationExamples: string | undefined;
  heuristicFirstMaxTier: string | undefined;
  heuristicFirstMaxContextTokens?: number;
  hybridBoundaryMargin?: number;
  classificationMode: ClassificationMode | undefined;
  sessionAffinity: boolean;
  modalityRouting?: boolean;
  modalityPinOverride?: boolean;
  deploymentAffinity: boolean;
  customTechnicalKeywords: string[];
  keywordTierRules: KeywordTierRule[];
  semanticMatchingEnabled: boolean;
  embeddingModel: string | undefined;
  matchThreshold: number;
  escalationKeywords: string[];
  stallEscalationEnabled?: boolean;
  stallEscalationWindow?: number;
  stallEscalationRepeatThreshold?: number;
  adaptive: boolean;
  adaptiveWeights: AdaptiveRouterWeights;
  tierDistancePenalty: number;
  adaptiveEligible: AdaptiveEligible;
  returnRawModelName: boolean;
  tierBoundaries?: TierBoundaries;
  tokenThresholds?: TokenThresholds;
  dimensionWeights?: DimensionWeights;
  customDimensions?: CustomDimensionRow[];
  reasoningOverrideMinScore?: number;
  tierModelParams?: TierModelParamsByTier;
  enableContextWindowEscalation?: boolean;
  contextWindowEscalationBuffer?: number;
  cacheAwareRouting?: boolean;
  cacheAwareRoutingOutputTokens?: number;
  cacheAwareRoutingTimeoutMs?: number;
  sessionAffinityTtlSeconds?: number;
  codeKeywords?: string[];
  reasoningKeywords?: string[];
  technicalKeywords?: string[];
  simpleKeywords?: string[];
  planModePatterns?: string[];
  routeHousekeepingToCheapestTier?: boolean;
  housekeepingPatterns?: string[];
  reminderMarkers?: ReminderMarkerPair[];
  maxTokensFromTierModel?: ComplexityRouterConfigValue["max_tokens_from_tier_model"];
  classifierPluginTimeoutMs?: number;
}

/**
 * The message to surface when the dry-run rejects a save, or null to let it through.
 *
 * Gated on `valid` alone. The verdict's `valid` is derived from `error` server side today, but the
 * two arrive as independent fields, so reading `error` as the gate would let a rejection whose
 * message is missing or blank through to the write and back as a raw 400. A transport failure fails
 * open as `{valid: true}`, which this passes, leaving the write gate authoritative.
 */
export const dryRunRejection = (
  verdict: { valid: boolean; error?: string | null },
  t: TFunction = i18n.t.bind(i18n),
): string | null =>
  verdict.valid ? null : verdict.error?.trim() || t("addModel.buildComplexityRouterConfig.proxyRejected");

export interface TierDefinitionPayload {
  name: string;
  description?: string;
}

export interface ComplexityRouterConfigPayload {
  tiers: Record<string, string | string[]>;
  enable_non_reasoning_tier?: boolean;
  tier_definitions?: TierDefinitionPayload[];
  fallback_tier?: string;
  default_model?: string;
  plan_mode_min_tier?: string;
  tier_labels?: ComplexityTierLabels;
  classifier_type: ClassifierType | "oss_classifier";
  local_heuristic?: LocalHeuristic;
  heuristic_v2_success_threshold?: number;
  capability_classifier_config?: CapabilitySettings;
  llm_v2_config?: FuseSettings;
  classifier_llm_config?: ClassifierLLMConfig;
  jev_classifier_config?: JevClassifierConfig;
  opensource_classifier_config?: JevClassifierConfig;
  classifier_context_window_size?: number;
  classifier_context_budget_chars?: number;
  classifier_context_per_turn_chars?: number;
  classifier_context_include_assistant_turns?: boolean;
  classifier_caller_system_prompt?: ClassifierCallerSystemPrompt;
  classifier_fallback?: ClassifierFallback;
  classification_prompt?: string;
  classification_examples?: string;
  heuristic_first_max_tier?: string;
  heuristic_first_max_context_tokens?: number;
  hybrid_boundary_margin?: number;
  classification_mode: ClassificationMode;
  session_affinity: boolean;
  session_affinity_ttl_seconds?: number;
  deployment_affinity: boolean;
  modality_routing: boolean;
  modality_pin_override: boolean;
  custom_technical_keywords?: string[];
  keyword_tier_rules?: { keywords: string[]; tier: KeywordTierRule["tier"] }[];
  semantic_keyword_matching?: boolean;
  embedding_model?: string;
  match_threshold?: number;
  escalation_keywords?: string[];
  stall_escalation_enabled?: boolean;
  stall_escalation_window?: number;
  stall_escalation_repeat_threshold?: number;
  adaptive?: boolean;
  adaptive_weights?: AdaptiveRouterWeights;
  tier_distance_penalty?: number;
  adaptive_eligible?: AdaptiveEligible;
  return_raw_model_name?: boolean;
  tier_boundaries?: TierBoundaries;
  token_thresholds?: TokenThresholds;
  dimension_weights?: DimensionWeights;
  custom_dimensions?: CustomDimension[];
  reasoning_override_min_score?: number;
  enable_context_window_escalation?: boolean;
  context_window_escalation_buffer?: number;
  cache_aware_routing?: boolean;
  cache_aware_routing_output_tokens?: number;
  cache_aware_routing_timeout_ms?: number;
  tier_model_configs?: Record<string, { model_name: string; litellm_params: TierModelParams }[]>;
  code_keywords?: string[];
  reasoning_keywords?: string[];
  technical_keywords?: string[];
  simple_keywords?: string[];
  plan_mode_patterns?: string[];
  route_housekeeping_to_cheapest_tier?: boolean;
  housekeeping_patterns?: string[];
  reminder_markers?: ReminderMarkerPair[];
  max_tokens_from_tier_model?: ComplexityRouterConfigValue["max_tokens_from_tier_model"];
  classifier_plugin_timeout_ms?: number;
}

export const serializeTierLabels = (tierLabels: ComplexityTierLabels | undefined): ComplexityTierLabels | undefined => {
  const renamed = TIER_KEYS.map((tier) => [tier, tierLabels?.[tier]?.trim() ?? ""] as const).filter(
    ([tier, label]) => label !== "" && label !== TIER_DESCRIPTIONS[tier].label,
  );
  if (renamed.length === 0) return undefined;
  return Object.fromEntries(renamed);
};

export const hydrateTierLabels = (stored: unknown): ComplexityTierLabels | undefined => {
  if (typeof stored !== "object" || stored === null || Array.isArray(stored)) return undefined;
  const entries = TIER_KEYS.map((tier) => [tier, (stored as Record<string, unknown>)[tier]] as const).filter(
    (entry): entry is readonly [keyof ComplexityTiers, string] =>
      typeof entry[1] === "string" && entry[1].trim() !== "",
  );
  if (entries.length === 0) return undefined;
  return Object.fromEntries(entries);
};

export const getTierLabelsError = (
  tierLabels: ComplexityTierLabels | undefined,
  t: TFunction = i18n.t.bind(i18n),
): string | null => {
  const shadowing = TIER_KEYS.filter((tier) => {
    const label = tierLabels?.[tier]?.trim().toUpperCase() ?? "";
    return label !== "" && label !== tier && (TIER_KEYS as string[]).includes(label);
  });
  if (shadowing.length > 0) {
    return t("addModel.buildComplexityRouterConfig.displayNameShadowsTier", { tiers: shadowing.join(", ") });
  }
  const labels = TIER_KEYS.map((tier) => effectiveTierLabel(tier, tierLabels).toLowerCase());
  const duplicates = Array.from(new Set(labels.filter((label, index) => labels.indexOf(label) !== index)));
  if (duplicates.length > 0) {
    return t("addModel.buildComplexityRouterConfig.displayNamesUnique", { names: duplicates.join(", ") });
  }
  return null;
};

// Requires every active tier non-empty, so the create form can never reach the
// resolveComplexityDefaultModel === undefined case. The edit modal allows a partially filled
// built-in set, which is why it keeps its own !defaultModel guard after deriving.
export const getMissingTiersError = (rows: readonly TierRow[], t: TFunction = i18n.t.bind(i18n)): string | null => {
  const missing = rows.filter((row) => row.models.length === 0).map(activeTierName);
  if (missing.length === 0) return null;
  return t("addModel.buildComplexityRouterConfig.missingTierModels", { tiers: missing.join(", ") });
};

export const getPlanModeTierError = (
  planModeMinTier: string | undefined,
  rows: readonly TierRow[],
  t: TFunction = i18n.t.bind(i18n),
): string | null => {
  if (!planModeMinTier) return null;
  const floor = tierRowById(rows, planModeMinTier);
  if (floor && floor.models.length > 0) return null;
  return t("addModel.buildComplexityRouterConfig.planModeTierEmpty", {
    tier: floor ? activeTierName(floor) : planModeMinTier,
  });
};

// The orphan check compares exactly, not casefold: _validate_keyword_rule_tiers is exact
// membership, so a rule left pointing at a differently cased name would clear a gate the
// backend then rejects.
export const getKeywordTierRulesError = (
  keywordTierRules: KeywordTierRule[],
  rows: readonly TierRow[],
  t: TFunction = i18n.t.bind(i18n),
): string | null => {
  const emptyRows = emptyKeywordTierRuleIndexes(keywordTierRules);
  if (emptyRows.length > 0)
    return t("addModel.buildComplexityRouterConfig.keywordRulesEmpty", {
      rules: emptyRows.map((index) => index + 1).join(", "),
    });
  const names = rows.map(activeTierName);
  const orphaned = keywordTierRules.flatMap((rule, index) => (names.includes(rule.tier) ? [] : [index + 1]));
  if (orphaned.length === 0) return null;
  return t("addModel.buildComplexityRouterConfig.keywordRulesOrphaned", { rules: orphaned.join(", ") });
};

export const getHeuristicFirstContextLimitError = (limit: number | undefined): string | null => {
  if (limit === undefined) return null;
  return Number.isSafeInteger(limit) && limit > 0
    ? null
    : i18n.t("addModel.buildComplexityRouterConfig.contextLimitPositiveInteger");
};

export const getHeuristicFirstConfigError = (config: ComplexityRouterConfigValue): string | null =>
  effectiveClassifierType(config) === "heuristic_first"
    ? getHeuristicFirstContextLimitError(config.heuristic_first_max_context_tokens)
    : null;

export const getHeuristicV2SuccessThresholdError = (
  threshold: number | undefined,
  t: TFunction = i18n.t.bind(i18n),
): string | null => {
  if (threshold === undefined) return null;
  const validProbability = Number.isFinite(threshold) && threshold >= 0 && threshold <= 1;
  return validProbability ? null : t("addModel.buildComplexityRouterConfig.successThresholdRange");
};

export const getReminderMarkersError = (
  pairs: ReminderMarkerPair[] | undefined,
  t: TFunction = i18n.t.bind(i18n),
): string | null => {
  for (const [index, pair] of (pairs ?? []).entries()) {
    const open = pair.open.trim().toLowerCase();
    const close = pair.close.trim().toLowerCase();
    if (!open || !close) return t("addModel.buildComplexityRouterConfig.tagPairIncomplete", { number: index + 1 });
    if (open === close) return t("addModel.buildComplexityRouterConfig.tagPairIdentical", { number: index + 1 });
  }
  return null;
};

export const getClassifierPluginTimeoutError = (
  classifierType: ClassifierType,
  timeoutMs: number | undefined,
  t: TFunction = i18n.t.bind(i18n),
): string | null => {
  if (classifierType !== "custom" || timeoutMs === undefined) return null;
  return Number.isInteger(timeoutMs) && timeoutMs > 0
    ? null
    : t("addModel.buildComplexityRouterConfig.pluginTimeoutInvalid");
};

export const getClassifierModelError = (
  config: Pick<
    ComplexityRouterConfigValue,
    "custom_tier_set" | "classifier_type" | "classifier_llm_config" | "jev_classifier_config"
  >,
  t: TFunction = i18n.t.bind(i18n),
): string | null => {
  if (effectiveClassifierType(config) === "jev") {
    const parsed = jevClassifierConfigSchema.safeParse(config.jev_classifier_config ?? {});
    return parsed.success ? null : t("addModel.buildComplexityRouterConfig.jevConfigInvalid");
  }
  if (!usesLlmClassifier(effectiveClassifierType(config)) || config.classifier_llm_config?.model) return null;
  return config.custom_tier_set
    ? t("addModel.buildComplexityRouterConfig.selectClassifierForCustomTiers")
    : t("addModel.buildComplexityRouterConfig.selectClassifierOrHeuristic");
};

export const getClassifierReasoningEffortError = (
  config: Pick<ComplexityRouterConfigValue, "custom_tier_set" | "classifier_type" | "classifier_llm_config">,
  modelInfo: readonly ModelGroup[],
  t: TFunction = i18n.t.bind(i18n),
): string | null => {
  if (!usesLlmClassifier(effectiveClassifierType(config))) return null;
  const classifierConfig = config.classifier_llm_config;
  if (!classifierConfig?.model || !classifierConfig.reasoning_effort) return null;
  const supported = modelInfo.find(
    (model) => model.model_group === classifierConfig.model,
  )?.supported_reasoning_efforts;
  if (!Array.isArray(supported) || supported.includes(classifierConfig.reasoning_effort)) return null;
  return t("addModel.buildComplexityRouterConfig.reasoningEffortUnsupported", {
    effort: classifierConfig.reasoning_effort,
    model: classifierConfig.model,
  });
};

export const getSemanticConfigError = (
  {
    semanticMatchingEnabled,
    embeddingModel,
    keywordTierRules,
  }: Pick<BuildComplexityRouterConfigParams, "semanticMatchingEnabled" | "embeddingModel" | "keywordTierRules">,
  t: TFunction = i18n.t.bind(i18n),
): string | null => {
  if (!semanticMatchingEnabled) return null;
  if (!embeddingModel) return t("addModel.buildComplexityRouterConfig.selectEmbeddingModel");
  if (keywordTierRules.length === 0) return t("addModel.buildComplexityRouterConfig.addKeywordRuleForSemantic");
  return null;
};

interface CustomTierWireFieldInputs {
  classifierType?: ClassifierType;
  classifierLlmConfig: ClassifierLLMConfigWire | undefined;
  planModeMinTierId: string | undefined;
  classificationPrompt: string | undefined;
  classificationExamples: string | undefined;
}

export const customTierWireFields = (
  customTierSet: CustomTierSet,
  {
    classifierType,
    classifierLlmConfig,
    planModeMinTierId,
    classificationPrompt,
    classificationExamples,
  }: CustomTierWireFieldInputs,
): Partial<ComplexityRouterConfigPayload> => {
  const rows = customTierSet.tiers;
  const fallback = tierRowById(rows, customTierSet.fallback_tier_id);
  const floor = tierRowById(rows, planModeMinTierId);
  return {
    tiers: Object.fromEntries(rows.map((row) => [activeTierName(row), row.models])),
    tier_definitions: tierDefinitionsFromRows(rows),
    ...(fallback && { fallback_tier: activeTierName(fallback) }),
    classifier_type: classifierType === "jev" ? "oss_classifier" : "llm",
    // Rebuilt from the fields an edited tier set allows. The backend rejects system_prompt and
    // classification_rubric beside tier_definitions, and both live inside this object rather than at
    // the top level the omit list covers. The opening instructions ride classification_prompt below.
    ...(classifierType !== "jev" &&
      classifierLlmConfig && {
        classifier_llm_config: {
          model: classifierLlmConfig.model,
          timeout_ms: classifierLlmConfig.timeout_ms,
          ...(classifierLlmConfig.max_output_tokens !== undefined && {
            max_output_tokens: classifierLlmConfig.max_output_tokens,
          }),
          ...(classifierLlmConfig.circuit_breaker_enabled !== undefined && {
            circuit_breaker_enabled: classifierLlmConfig.circuit_breaker_enabled,
          }),
          ...(classifierLlmConfig.circuit_breaker_cooldown_seconds !== undefined && {
            circuit_breaker_cooldown_seconds: classifierLlmConfig.circuit_breaker_cooldown_seconds,
          }),
          ...(classifierLlmConfig.reasoning_effort && { reasoning_effort: classifierLlmConfig.reasoning_effort }),
          ...(classifierLlmConfig.vision && { vision: classifierLlmConfig.vision }),
        },
      }),
    session_affinity: false,
    ...(classifierType !== "jev" &&
      classificationPrompt?.trim() && { classification_prompt: classificationPrompt.trim() }),
    ...(classifierType !== "jev" &&
      classificationExamples?.trim() && { classification_examples: classificationExamples.trim() }),
    ...(floor && { plan_mode_min_tier: activeTierName(floor) }),
  };
};

/** The built-in tier pools and the opt-in flag, read back from a stored config. `tiers` is
 * rewritten wholesale on save, so a stored tier this misses is deleted by any unrelated edit. */
export const hydrateBuiltInTiers = (
  storedTiers: Partial<Record<keyof ComplexityTiers, unknown>> | undefined,
  storedFlag: boolean | undefined,
): { tiers: ComplexityTiers; enable_non_reasoning_tier: boolean } => {
  const nonReasoning: string[] = normalizeTierModels(storedTiers?.NON_REASONING);
  const enable_non_reasoning_tier: boolean = storedFlag === true || nonReasoning.length > 0;
  return {
    enable_non_reasoning_tier,
    tiers: {
      SIMPLE: normalizeTierModels(storedTiers?.SIMPLE),
      MEDIUM: normalizeTierModels(storedTiers?.MEDIUM),
      COMPLEX: normalizeTierModels(storedTiers?.COMPLEX),
      REASONING: normalizeTierModels(storedTiers?.REASONING),
      ...(enable_non_reasoning_tier && { NON_REASONING: nonReasoning }),
    },
  };
};

// plan_mode_min_tier rides the strip list because the base payload carries it as a row id;
// customTierWireFields re-emits it as the row's name, and an unresolvable floor stays off.
const CUSTOM_TIER_STRIPPED_KEYS: readonly string[] = [...CUSTOM_TIER_OMITTED_KEYS, "plan_mode_min_tier"];

export const hydrateCustomTierSet = (parsedConfig: {
  tier_definitions?: unknown;
  fallback_tier?: unknown;
  tiers?: unknown;
}): CustomTierSet | undefined => {
  if (!Array.isArray(parsedConfig.tier_definitions) || parsedConfig.tier_definitions.length === 0) return undefined;
  const storedTiers =
    typeof parsedConfig.tiers === "object" && parsedConfig.tiers !== null && !Array.isArray(parsedConfig.tiers)
      ? Object.entries(parsedConfig.tiers as Record<string, unknown>)
      : [];
  const rows = parsedConfig.tier_definitions.flatMap((entry, index): TierRow[] => {
    if (typeof entry !== "object" || entry === null) return [];
    const { name, description } = entry as { name?: unknown; description?: unknown };
    if (typeof name !== "string" || !name.trim()) return [];
    return [
      {
        id: TIER_KEYS.find((tier) => sameTierIdentity(tier, name)) ?? `stored-${index}`,
        name: name.trim(),
        definition: typeof description === "string" ? description.trim() : "",
        models: normalizeTierModels(storedTiers.find(([tier]) => sameTierIdentity(tier, name))?.[1]),
      },
    ];
  });
  if (rows.length === 0) return undefined;
  const storedFallback = typeof parsedConfig.fallback_tier === "string" ? parsedConfig.fallback_tier : "";
  return { tiers: rows, fallback_tier_id: tierRowByName(rows, storedFallback)?.id ?? "" };
};

// Ids are session-ephemeral, so a stored floor hydrates by name; unresolvable means off, the same
// rule the editor and the wire apply.
export const hydratePlanModeMinTier = (
  stored: unknown,
  customTierSet: CustomTierSet | undefined,
): string | undefined => {
  if (typeof stored !== "string" || !stored.trim()) return undefined;
  if (!customTierSet) return stored;
  return tierRowByName(customTierSet.tiers, stored)?.id;
};

const localClassifierWireFields = (
  effectiveType: ClassifierType,
  {
    heuristicFirstMaxTier,
    heuristicFirstMaxContextTokens,
    hybridBoundaryMargin,
  }: Pick<
    BuildComplexityRouterConfigParams,
    "heuristicFirstMaxTier" | "heuristicFirstMaxContextTokens" | "hybridBoundaryMargin"
  >,
): Partial<ComplexityRouterConfigPayload> => ({
  ...(effectiveType === "heuristic_first" &&
    heuristicFirstMaxTier?.trim() && {
      heuristic_first_max_tier: heuristicFirstMaxTier,
    }),
  ...(effectiveType === "heuristic_first" &&
    heuristicFirstMaxContextTokens !== undefined && {
      heuristic_first_max_context_tokens: heuristicFirstMaxContextTokens,
    }),
  ...(effectiveType === "hybrid" &&
    hybridBoundaryMargin !== undefined && { hybrid_boundary_margin: hybridBoundaryMargin }),
});

const classifierWireFields = (
  effectiveType: ClassifierType,
  {
    classifierLlmConfig,
    classifierFallback,
    heuristicFirstMaxTier,
    heuristicFirstMaxContextTokens,
    hybridBoundaryMargin,
    classifierContextWindowSize,
    classifierContextBudgetChars,
    classifierContextPerTurnChars,
    classifierContextIncludeAssistantTurns,
    classifierCallerSystemPrompt,
  }: Pick<
    BuildComplexityRouterConfigParams,
    | "classifierLlmConfig"
    | "classifierFallback"
    | "heuristicFirstMaxTier"
    | "heuristicFirstMaxContextTokens"
    | "hybridBoundaryMargin"
    | "classifierContextWindowSize"
    | "classifierContextBudgetChars"
    | "classifierContextPerTurnChars"
    | "classifierContextIncludeAssistantTurns"
    | "classifierCallerSystemPrompt"
  >,
): Partial<ComplexityRouterConfigPayload> => {
  const supportsFallback = usesClassifierContext(effectiveType) && !isForecastClassifier(effectiveType);
  return {
    ...(usesLlmClassifier(effectiveType) &&
      classifierLlmConfig && {
        classifier_llm_config: isForecastClassifier(effectiveType)
          ? withoutForecastPromptOverrides(classifierLlmConfig)
          : normalizeClassifierLlmConfig(classifierLlmConfig),
      }),
    ...(supportsFallback && classifierFallback !== undefined && { classifier_fallback: classifierFallback }),
    ...localClassifierWireFields(effectiveType, {
      heuristicFirstMaxTier,
      heuristicFirstMaxContextTokens,
      hybridBoundaryMargin,
    }),
    ...(usesClassifierContext(effectiveType) &&
      classifierContextWindowSize !== undefined && {
        classifier_context_window_size: classifierContextWindowSize,
      }),
    ...(usesClassifierContext(effectiveType) &&
      classifierContextBudgetChars !== undefined && {
        classifier_context_budget_chars: classifierContextBudgetChars,
      }),
    ...(usesClassifierContext(effectiveType) &&
      classifierContextPerTurnChars !== undefined && {
        classifier_context_per_turn_chars: classifierContextPerTurnChars,
      }),
    ...(usesClassifierContext(effectiveType) &&
      classifierContextIncludeAssistantTurns !== undefined && {
        classifier_context_include_assistant_turns: classifierContextIncludeAssistantTurns,
      }),
    ...(usesCallerSystemPrompt(effectiveType) &&
      classifierCallerSystemPrompt !== undefined && {
        classifier_caller_system_prompt: classifierCallerSystemPrompt,
      }),
  };
};

export const buildComplexityRouterConfig = ({
  tiers,
  enableNonReasoningTier,
  customTierSet,
  defaultModel,
  planModeMinTier,
  tierLabels,
  classifierType,
  localHeuristic,
  heuristicV2SuccessThreshold,
  capabilityClassifierConfig,
  llmV2Config,
  classifierLlmConfig,
  jevClassifierConfig,
  classifierContextWindowSize,
  classifierContextBudgetChars,
  classifierContextPerTurnChars,
  classifierContextIncludeAssistantTurns,
  classifierCallerSystemPrompt,
  classifierFallback,
  classificationPrompt,
  classificationExamples,
  heuristicFirstMaxTier,
  heuristicFirstMaxContextTokens,
  hybridBoundaryMargin,
  classificationMode,
  sessionAffinity,
  modalityRouting,
  modalityPinOverride,
  deploymentAffinity,
  customTechnicalKeywords,
  keywordTierRules,
  semanticMatchingEnabled,
  embeddingModel,
  matchThreshold,
  escalationKeywords,
  stallEscalationEnabled,
  stallEscalationWindow,
  stallEscalationRepeatThreshold,
  adaptive,
  adaptiveWeights,
  tierDistancePenalty,
  adaptiveEligible,
  returnRawModelName,
  tierBoundaries,
  tokenThresholds,
  dimensionWeights,
  customDimensions,
  reasoningOverrideMinScore,
  tierModelParams,
  enableContextWindowEscalation,
  contextWindowEscalationBuffer,
  cacheAwareRouting,
  cacheAwareRoutingOutputTokens,
  cacheAwareRoutingTimeoutMs,
  sessionAffinityTtlSeconds,
  codeKeywords,
  reasoningKeywords,
  technicalKeywords,
  simpleKeywords,
  planModePatterns,
  routeHousekeepingToCheapestTier,
  housekeepingPatterns,
  reminderMarkers,
  maxTokensFromTierModel,
  classifierPluginTimeoutMs,
}: BuildComplexityRouterConfigParams): ComplexityRouterConfigPayload => {
  const serializedTierModelConfigs = customTierSet
    ? serializeTierModelConfigs(
        Object.fromEntries(customTierSet.tiers.map((row) => [activeTierName(row), row.models])),
        Object.fromEntries(customTierSet.tiers.map((row) => [activeTierName(row), tierModelParams?.[row.id] ?? {}])),
      )
    : serializeTierModelConfigs(tiers, tierModelParams);
  const cleanedEscalationKeywords = escalationKeywords.map((keyword) => keyword.trim()).filter(Boolean);
  const cleanedKeywordTierRules = serializeKeywordTierRules(keywordTierRules);
  const cleanedTierLabels = serializeTierLabels(tierLabels);
  const scorerInputs = {
    classifierType,
    localHeuristic,
    classifierFallback,
    tierBoundaries,
    tokenThresholds,
    dimensionWeights,
    customDimensions,
    reasoningOverrideMinScore,
  };
  const scorerKnobs = scorerKnobPayload(scorerInputs);
  const classifierInputs = {
    classifierLlmConfig,
    classifierFallback,
    heuristicFirstMaxTier,
    heuristicFirstMaxContextTokens,
    hybridBoundaryMargin,
    classifierContextWindowSize,
    classifierContextBudgetChars,
    classifierContextPerTurnChars,
    classifierContextIncludeAssistantTurns,
    classifierCallerSystemPrompt,
  };
  const effectiveType = effectiveClassifierType({ custom_tier_set: customTierSet, classifier_type: classifierType });
  const forecast = isForecastClassifier(effectiveType);
  const preserveContextWindowBuffer = !forecast || enableContextWindowEscalation === true;
  const cleanList = (items: string[] | undefined): string[] | undefined => {
    const cleaned = (items ?? []).map((item) => item.trim()).filter(Boolean);
    return cleaned.length > 0 ? cleaned : undefined;
  };
  const cleanedReminderMarkers = reminderMarkers?.map(({ open, close }) => ({
    open: open.trim().toLowerCase(),
    close: close.trim().toLowerCase(),
  }));
  const cleanedListValues = {
    code_keywords: cleanList(codeKeywords),
    reasoning_keywords: cleanList(reasoningKeywords),
    technical_keywords: cleanList(technicalKeywords),
    simple_keywords: cleanList(simpleKeywords),
    plan_mode_patterns: cleanList(planModePatterns),
    housekeeping_patterns: cleanList(housekeepingPatterns),
  };
  const cleanedLists = Object.fromEntries(Object.entries(cleanedListValues).filter(([, list]) => list !== undefined));
  const hasValidCustomClassifierTimeout =
    classifierType === "custom" &&
    classifierPluginTimeoutMs !== undefined &&
    Number.isInteger(classifierPluginTimeoutMs) &&
    classifierPluginTimeoutMs > 0;

  const supportsOpeningPrompt = !customTierSet && !forecast && usesLlmClassifier(effectiveType);
  const populatedTiers =
    forecast || cacheAwareRouting
      ? Object.fromEntries(Object.entries(tiers).filter(([, models]) => models.length > 0))
      : tiers;
  const payload: ComplexityRouterConfigPayload = {
    tiers:
      cacheAwareRouting && !customTierSet
        ? Object.fromEntries(
            Object.entries(populatedTiers).map(([tier, models]) => [tier, models.length === 1 ? models[0] : models]),
          )
        : populatedTiers,
    // The backend rejects the flag beside a custom tier set.
    ...(!customTierSet && enableNonReasoningTier && { enable_non_reasoning_tier: true }),
    ...(serializedTierModelConfigs && { tier_model_configs: serializedTierModelConfigs }),
    ...(defaultModel?.trim() && { default_model: defaultModel }),
    ...(planModeMinTier?.trim() && { plan_mode_min_tier: planModeMinTier }),
    ...(cleanedTierLabels && { tier_labels: cleanedTierLabels }),
    classifier_type: classifierType === "jev" ? "oss_classifier" : classifierType,
    ...(isHeuristicChain(effectiveType) && localHeuristic !== undefined && { local_heuristic: localHeuristic }),
    ...(effectiveType === "jev" && { opensource_classifier_config: normalizeJevClassifierConfig(jevClassifierConfig) }),
    ...(heuristicV2SuccessThreshold !== undefined && {
      heuristic_v2_success_threshold: heuristicV2SuccessThreshold,
    }),
    ...classifierWireFields(effectiveType, classifierInputs),
    ...(effectiveType === "capability" &&
      capabilityClassifierConfig && { capability_classifier_config: capabilityClassifierConfig }),
    ...(effectiveType === "llm_v2" && { llm_v2_config: llmV2Config }),
    ...(forecast && { adaptive: false }),
    // A built-in router's opening instructions. Suppressed beside a legacy whole-prompt override,
    // which the backend rejects as a second override of the same prompt.
    ...(supportsOpeningPrompt &&
      !classifierLlmConfig?.system_prompt?.trim() && {
        ...(classificationPrompt?.trim() && { classification_prompt: classificationPrompt.trim() }),
        ...(classificationExamples?.trim() && { classification_examples: classificationExamples.trim() }),
      }),
    classification_mode: classificationMode ?? DEFAULT_CLASSIFICATION_MODE,
    session_affinity: sessionAffinity,
    deployment_affinity: deploymentAffinity,
    modality_routing: modalityRouting ?? false,
    modality_pin_override: modalityPinOverride ?? false,
    ...(customTechnicalKeywords.length > 0 && { custom_technical_keywords: customTechnicalKeywords }),
    ...(cleanedKeywordTierRules.length > 0 && { keyword_tier_rules: cleanedKeywordTierRules }),
    escalation_keywords: forecast ? [] : cleanedEscalationKeywords,
    // Only written when on: the backend rejects it alongside session_affinity, user_turn mode and
    // a custom tier set, so an off router must not carry the key into any of those saves.
    ...(stallEscalationEnabled && {
      stall_escalation_enabled: true,
      ...(stallEscalationWindow !== undefined && { stall_escalation_window: stallEscalationWindow }),
      ...(stallEscalationRepeatThreshold !== undefined && {
        stall_escalation_repeat_threshold: stallEscalationRepeatThreshold,
      }),
    }),
    ...(semanticMatchingEnabled && {
      semantic_keyword_matching: true,
      embedding_model: embeddingModel,
      match_threshold: matchThreshold,
    }),
    ...(adaptive &&
      !forecast && {
        adaptive: true,
        adaptive_weights: adaptiveWeights,
        ...(adaptiveEligible === "all" && { tier_distance_penalty: tierDistancePenalty }),
        adaptive_eligible: adaptiveEligible,
      }),
    ...(returnRawModelName && { return_raw_model_name: true }),
    ...(cacheAwareRouting !== undefined && { cache_aware_routing: cacheAwareRouting }),
    ...(cacheAwareRoutingOutputTokens !== undefined && {
      cache_aware_routing_output_tokens: cacheAwareRoutingOutputTokens,
    }),
    ...(cacheAwareRoutingTimeoutMs !== undefined && { cache_aware_routing_timeout_ms: cacheAwareRoutingTimeoutMs }),
    ...((forecast || enableContextWindowEscalation !== undefined) && {
      enable_context_window_escalation: enableContextWindowEscalation ?? false,
    }),
    ...(preserveContextWindowBuffer &&
      contextWindowEscalationBuffer !== undefined && {
        context_window_escalation_buffer: contextWindowEscalationBuffer,
      }),
    ...(sessionAffinityTtlSeconds !== undefined && {
      session_affinity_ttl_seconds: sessionAffinityTtlSeconds,
    }),
    ...cleanedLists,
    ...(routeHousekeepingToCheapestTier === false && { route_housekeeping_to_cheapest_tier: false }),
    ...(cleanedReminderMarkers && cleanedReminderMarkers.length > 0 && { reminder_markers: cleanedReminderMarkers }),
    ...((maxTokensFromTierModel === false || maxTokensFromTierModel === "clamp") && {
      max_tokens_from_tier_model: maxTokensFromTierModel,
    }),
    ...(hasValidCustomClassifierTimeout && { classifier_plugin_timeout_ms: classifierPluginTimeoutMs }),
    ...scorerKnobs,
  };
  if (!customTierSet) return payload;
  const kept = Object.fromEntries(
    Object.entries(payload).filter(([key]) => !CUSTOM_TIER_STRIPPED_KEYS.includes(key)),
  ) as ComplexityRouterConfigPayload;
  const customTierInputs: CustomTierWireFieldInputs = {
    classifierType: effectiveType,
    classifierLlmConfig,
    planModeMinTierId: planModeMinTier,
    classificationPrompt,
    classificationExamples,
  };
  return { ...kept, ...customTierWireFields(customTierSet, customTierInputs) };
};
