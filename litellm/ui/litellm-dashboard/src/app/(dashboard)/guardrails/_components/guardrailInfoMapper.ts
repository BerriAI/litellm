import { asText, readRecord, type GuardrailCriterion, type GuardrailFormValues } from "./GuardrailFormField";
import {
  getLoggingOnlyScopeUpdate,
  guardrail_provider_map,
  loggingOnlyContinueFromParams,
  loggingOnlyScopeToChoice,
  skipSystemMessageToChoice,
  skipToolMessageToChoice,
  streamScopeByModeFromConfig,
  streamScopeForUpdate,
  toModeArray,
  type GuardrailStreamScope,
  type SkipSystemMessageChoice,
} from "./guardrail_info_helpers";
import { formatContentFilterDataForAPI } from "./content_filter/ContentFilterManager";
import type { ToolPermissionConfig } from "./tool_permission/ToolPermissionRulesEditor";
import { toStoredCriteria, type GuardrailProviderParamsMap } from "./guardrailFormValidation";

interface ContentFilterSnapshot {
  patterns: any[];
  blockedWords: any[];
  categories: any[];
  competitorIntentEnabled?: boolean;
  competitorIntentConfig?: any;
}

const TOP_LEVEL_FIRST: ReadonlySet<string> = new Set([
  "zscaler_ai_guard",
  "azure/text_moderations",
  "deepkeep",
  "collieai",
  "conduct",
  "pangea",
  "pillar.on_flagged_action",
  "generic_guardrail_api.additional_provider_specific_params",
  "generic_guardrail_api.unreachable_fallback",
  "generic_guardrail_api.fail_on_error",
  "generic_guardrail_api.num_retries",
  "generic_guardrail_api.forward_messages_as_sent",
]);

const NESTED_NULL_HIDES_TOP_LEVEL: ReadonlySet<string> = new Set([
  "crowdstrike_aidr",
  "netzilo_aidr",
  "realmlabs",
  "ibm_guardrails",
  "typesafe",
]);

const NESTED_FIRST_PROVIDER_FIELDS: ReadonlyMap<string, readonly string[]> = new Map([
  ["openai_moderation", ["streaming_end_of_stream_only", "streaming_sampling_rate"]],
]);

const SAVED_ELSEWHERE: ReadonlySet<string> = new Set(["patterns", "blocked_words", "categories"]);

const isObjectInTextBox = ({
  type,
  dict_key_options: keyOptions,
}: {
  type?: string | null;
  dict_key_options?: string[];
}) => type === "array" || (type === "dict" && !keyOptions);

const nestedFirstProviderFields = (storedParams: Record<string, unknown> | undefined): readonly string[] =>
  NESTED_FIRST_PROVIDER_FIELDS.get(asText(storedParams?.guardrail)) ?? [];

const runningParams = (storedParams: Record<string, unknown>): Record<string, unknown> => {
  const guardrail = asText(storedParams.guardrail);
  const nestedParams = Object.entries(storedParams.optional_params ?? {}).map(([name, nested]) => {
    const topLevel = storedParams[name];
    const topLevelFirst = TOP_LEVEL_FIRST.has(guardrail) || TOP_LEVEL_FIRST.has(`${guardrail}.${name}`);
    const fallback = NESTED_NULL_HIDES_TOP_LEVEL.has(guardrail) ? null : topLevel;
    return [name, (topLevelFirst ? topLevel ?? nested : nested ?? fallback) ?? null];
  });
  return { ...storedParams, ...Object.fromEntries(nestedParams) };
};

const isLlmJudge = (storedParams: Record<string, unknown> | undefined): boolean =>
  storedParams?.guardrail === "llm_as_a_judge";

const storedCriteria = (storedParams: Record<string, unknown> | undefined): GuardrailCriterion[] =>
  Array.isArray(storedParams?.criteria) ? storedParams.criteria : [];

const storedThreshold = (storedParams: Record<string, unknown> | undefined): unknown => {
  const threshold = storedParams?.overall_threshold;
  return typeof threshold === "string" && threshold.trim() !== "" && !Number.isNaN(Number(threshold))
    ? Number(threshold)
    : threshold;
};

export const llmJudgeFormValues = (storedParams: Record<string, unknown> | undefined): GuardrailFormValues =>
  isLlmJudge(storedParams)
    ? {
        judge_model: storedParams?.judge_model,
        overall_threshold: storedThreshold(storedParams),
        on_failure: storedParams?.on_failure,
        criteria: storedCriteria(storedParams),
      }
    : {};

export const llmJudgeUpdate = (
  values: GuardrailFormValues,
  storedParams: Record<string, unknown> | undefined,
): Record<string, unknown> => {
  if (!isLlmJudge(storedParams)) return {};
  const saved: Record<string, unknown> = {
    judge_model: storedParams?.judge_model,
    overall_threshold: storedThreshold(storedParams) ?? 80,
    on_failure: storedParams?.on_failure ?? "block",
    criteria: toStoredCriteria(storedCriteria(storedParams)),
  };
  const edited = {
    judge_model: values.judge_model,
    overall_threshold: values.overall_threshold ?? 80,
    on_failure: values.on_failure ?? "block",
    criteria: toStoredCriteria(values.criteria ?? []),
  };
  return Object.fromEntries(
    Object.entries(edited).filter(([name, value]) => JSON.stringify(value) !== JSON.stringify(saved[name])),
  );
};

const blankToNull = (value: unknown): unknown => (value === undefined || value === "" ? null : value);

export const guardrailInfoToFormValues = (guardrailData: any): GuardrailFormValues => {
  const storedParams = guardrailData.litellm_params;
  const values: GuardrailFormValues = {
    guardrail_name: guardrailData.guardrail_name,
    default_on: storedParams?.default_on,
    logging_only_scope_choice: loggingOnlyScopeToChoice(storedParams?.logging_only_scope),
    logging_only_continue_on_input_failure: loggingOnlyContinueFromParams(storedParams),
    skip_system_message_choice: skipSystemMessageToChoice(storedParams?.skip_system_message_in_guardrail),
    skip_tool_message_choice: skipToolMessageToChoice(storedParams?.skip_tool_message_in_guardrail),
    stream_scope_by_mode: streamScopeByModeFromConfig(storedParams?.stream_scope, toModeArray(storedParams?.mode)),
    guardrail_info: guardrailData.guardrail_info ? JSON.stringify(guardrailData.guardrail_info, null, 2) : "",
    ...llmJudgeFormValues(storedParams),
  };
  if (!storedParams?.optional_params) {
    return values;
  }
  const running = runningParams(storedParams);
  const providerValues = nestedFirstProviderFields(storedParams).map((name) => [name, running[name]]);
  return { ...values, ...Object.fromEntries(providerValues), optional_params: running };
};

interface GuardrailParamsHolder {
  litellm_params?: Record<string, unknown>;
}

const syncedOptionalNames = (
  guardrailData: GuardrailParamsHolder,
  providerParams: GuardrailProviderParamsMap | null,
): readonly string[] => {
  const fields =
    providerParams?.[asText(guardrailData.litellm_params?.guardrail).toLowerCase()]?.optional_params?.fields;
  return Object.entries(fields ?? {})
    .filter(([name, field]) => !SAVED_ELSEWHERE.has(name) && !isObjectInTextBox(field))
    .map(([name]) => name);
};

interface BuildGuardrailUpdateParams {
  values: GuardrailFormValues;
  guardrailData: any;
  selectedPiiEntities: string[];
  selectedPiiActions: Record<string, string>;
  hasUnsavedContentFilterChanges: boolean;
  contentFilterData: ContentFilterSnapshot;
  toolPermissionConfig: ToolPermissionConfig;
  toolPermissionDirty: boolean;
  guardrailProviderSpecificParams: GuardrailProviderParamsMap | null;
}

export const buildGuardrailUpdatePayload = ({
  values,
  guardrailData,
  selectedPiiEntities,
  selectedPiiActions,
  hasUnsavedContentFilterChanges,
  contentFilterData,
  toolPermissionConfig,
  toolPermissionDirty,
  guardrailProviderSpecificParams,
}: BuildGuardrailUpdateParams): Record<string, any> | null => {
  const { logging_only_scope_choice: scopeChoice, logging_only_continue_on_input_failure: continueFlag } = values;
  const updateData: any = {
    litellm_params: getLoggingOnlyScopeUpdate(guardrailData.litellm_params, scopeChoice, continueFlag),
  };

  if (values.guardrail_name !== guardrailData.guardrail_name) {
    updateData.guardrail_name = values.guardrail_name;
  }

  if (values.default_on !== guardrailData.litellm_params?.default_on) {
    updateData.litellm_params.default_on = values.default_on;
  }

  const modes = toModeArray(guardrailData.litellm_params?.mode);
  const nextStreamScope = streamScopeForUpdate(
    modes,
    (values.stream_scope_by_mode as Record<string, GuardrailStreamScope> | undefined) ?? {},
    guardrailData.litellm_params?.stream_scope,
  );
  if (nextStreamScope !== undefined) {
    updateData.litellm_params.stream_scope = nextStreamScope;
  }

  const prevSkipChoice = skipSystemMessageToChoice(guardrailData.litellm_params?.skip_system_message_in_guardrail);
  const nextSkipChoice = values.skip_system_message_choice as SkipSystemMessageChoice | undefined;
  if (nextSkipChoice !== undefined && nextSkipChoice !== prevSkipChoice) {
    if (nextSkipChoice === "inherit") {
      updateData.litellm_params.skip_system_message_in_guardrail = null;
    } else if (nextSkipChoice === "yes") {
      updateData.litellm_params.skip_system_message_in_guardrail = true;
    } else {
      updateData.litellm_params.skip_system_message_in_guardrail = false;
    }
  }

  const prevSkipToolChoice = skipToolMessageToChoice(guardrailData.litellm_params?.skip_tool_message_in_guardrail);
  const nextSkipToolChoice = values.skip_tool_message_choice as SkipSystemMessageChoice | undefined;
  if (nextSkipToolChoice !== undefined && nextSkipToolChoice !== prevSkipToolChoice) {
    if (nextSkipToolChoice === "inherit") {
      updateData.litellm_params.skip_tool_message_in_guardrail = null;
    } else if (nextSkipToolChoice === "yes") {
      updateData.litellm_params.skip_tool_message_in_guardrail = true;
    } else {
      updateData.litellm_params.skip_tool_message_in_guardrail = false;
    }
  }

  const originalGuardrailInfo = guardrailData.guardrail_info;
  const newGuardrailInfo = values.guardrail_info ? JSON.parse(asText(values.guardrail_info)) : undefined;
  if (JSON.stringify(originalGuardrailInfo) !== JSON.stringify(newGuardrailInfo)) {
    updateData.guardrail_info = newGuardrailInfo;
  }

  const originalPiiConfig = guardrailData.litellm_params?.pii_entities_config || {};
  const newPiiEntitiesConfig: { [key: string]: string } = {};

  selectedPiiEntities.forEach((entity) => {
    newPiiEntitiesConfig[entity] = selectedPiiActions[entity] || "MASK";
  });

  if (JSON.stringify(originalPiiConfig) !== JSON.stringify(newPiiEntitiesConfig)) {
    updateData.litellm_params.pii_entities_config = newPiiEntitiesConfig;
  }

  if (guardrailData.litellm_params?.guardrail === "litellm_content_filter" && hasUnsavedContentFilterChanges) {
    const formattedData = formatContentFilterDataForAPI(
      contentFilterData.patterns || [],
      contentFilterData.blockedWords || [],
      contentFilterData.categories || [],
      contentFilterData.competitorIntentEnabled,
      contentFilterData.competitorIntentConfig,
    );

    updateData.litellm_params.patterns = formattedData.patterns;
    updateData.litellm_params.blocked_words = formattedData.blocked_words;
    updateData.litellm_params.categories = formattedData.categories;
    updateData.litellm_params.competitor_intent_config = formattedData.competitor_intent_config ?? null;
  }

  if (guardrailData.litellm_params?.guardrail === "tool_permission") {
    const originalRules = guardrailData.litellm_params?.rules || [];
    const currentRules = toolPermissionConfig.rules || [];
    const rulesChanged = JSON.stringify(originalRules) !== JSON.stringify(currentRules);

    const originalDefault = (guardrailData.litellm_params?.default_action || "deny").toLowerCase();
    const currentDefault = (toolPermissionConfig.default_action || "deny").toLowerCase();
    const defaultChanged = originalDefault !== currentDefault;

    const originalOnDisallowed = (guardrailData.litellm_params?.on_disallowed_action || "block").toLowerCase();
    const currentOnDisallowed = (toolPermissionConfig.on_disallowed_action || "block").toLowerCase();
    const onDisallowedChanged = originalOnDisallowed !== currentOnDisallowed;

    const originalMessage = guardrailData.litellm_params?.violation_message_template || "";
    const currentMessage = toolPermissionConfig.violation_message_template || "";
    const messageChanged = originalMessage !== currentMessage;

    if (toolPermissionDirty || rulesChanged || defaultChanged || onDisallowedChanged || messageChanged) {
      updateData.litellm_params.rules = currentRules;
      updateData.litellm_params.default_action = currentDefault;
      updateData.litellm_params.on_disallowed_action = currentOnDisallowed;
      updateData.litellm_params.violation_message_template = currentMessage || null;
    }
  }

  Object.assign(updateData.litellm_params, llmJudgeUpdate(values, guardrailData.litellm_params));

  const currentProvider = Object.keys(guardrail_provider_map).find(
    (key) => guardrail_provider_map[key] === guardrailData.litellm_params?.guardrail,
  );

  const isToolPermissionGuardrail = guardrailData.litellm_params?.guardrail === "tool_permission";
  if (guardrailProviderSpecificParams && currentProvider && !isToolPermissionGuardrail) {
    const providerKey = guardrail_provider_map[currentProvider]?.toLowerCase();
    const providerSpecificParams = guardrailProviderSpecificParams[providerKey] || {};

    const allowedParams = new Set<string>();

    Object.keys(providerSpecificParams).forEach((paramName) => {
      if (paramName !== "optional_params") {
        allowedParams.add(paramName);
      }
    });

    if (providerSpecificParams.optional_params && providerSpecificParams.optional_params.fields) {
      Object.keys(providerSpecificParams.optional_params.fields).forEach((paramName) => {
        allowedParams.add(paramName);
      });
    }

    const optionalFields = providerSpecificParams.optional_params?.fields ?? {};
    const nestedFirstNames = nestedFirstProviderFields(guardrailData.litellm_params);
    const providerValue = (paramName: string): unknown => {
      const value = blankToNull(values[paramName]);
      const isTypedNumber = typeof value === "string" && providerSpecificParams[paramName]?.type === "number";
      return isTypedNumber && nestedFirstNames.includes(paramName) ? Number(value) : value;
    };
    const formValue = (paramName: string): unknown =>
      providerValue(paramName) ??
      (paramName in optionalFields ? readRecord(values.optional_params, paramName) : undefined);
    const syncedNames = [...syncedOptionalNames(guardrailData, guardrailProviderSpecificParams), ...nestedFirstNames];

    allowedParams.forEach((paramName) => {
      if (SAVED_ELSEWHERE.has(paramName)) {
        return;
      }
      const paramValue = formValue(paramName);
      const originalValue = guardrailData.litellm_params?.[paramName];
      const hasChanged = JSON.stringify(paramValue) !== JSON.stringify(originalValue);

      if (hasChanged) {
        if (paramValue !== undefined && paramValue !== null && paramValue !== "") {
          updateData.litellm_params[paramName] = paramValue;
        } else if (originalValue !== undefined && originalValue !== null && originalValue !== "") {
          updateData.litellm_params[paramName] = null;
        }
      }
    });

    const storedNested = Object.entries(guardrailData.litellm_params?.optional_params ?? {});
    const nextNested = storedNested
      .map(([name, stored]) => [name, syncedNames.includes(name) ? blankToNull(formValue(name)) : stored, stored])
      .filter(([, next, stored]) => next !== null || blankToNull(stored) === null)
      .map(([name, next, stored]) => [name, next ?? stored]);

    if (JSON.stringify(nextNested) !== JSON.stringify(storedNested)) {
      updateData.litellm_params.optional_params = Object.fromEntries(nextNested);
    }
  }

  if (Object.keys(updateData.litellm_params).length === 0) {
    delete updateData.litellm_params;
  }

  if (Object.keys(updateData).length === 0) {
    return null;
  }

  return updateData;
};

interface OpenedGuardrailForm {
  values: GuardrailFormValues;
  guardrailData: GuardrailParamsHolder;
  guardrailProviderSpecificParams: GuardrailProviderParamsMap | null;
}

export const withLatestOptionalParams = <T extends GuardrailParamsHolder>(
  { values, guardrailData, guardrailProviderSpecificParams }: OpenedGuardrailForm,
  updateData: T,
  latestGuardrail: GuardrailParamsHolder,
): T => {
  const saved = updateData.litellm_params?.optional_params;
  const latest = latestGuardrail.litellm_params?.optional_params;
  const shown = guardrailInfoToFormValues(guardrailData);
  const providerFields =
    guardrailProviderSpecificParams?.[asText(guardrailData.litellm_params?.guardrail).toLowerCase()];
  const differs = (a: unknown, b: unknown): boolean =>
    JSON.stringify(blankToNull(a)) !== JSON.stringify(blankToNull(b));
  const edited = (value: unknown, stored: unknown, field?: { default_value?: unknown }): boolean =>
    differs(value, stored) && (stored !== undefined || differs(value, field?.default_value));
  const editedNames = [
    ...syncedOptionalNames(guardrailData, guardrailProviderSpecificParams).filter((name) =>
      edited(
        readRecord(values.optional_params, name),
        readRecord(shown.optional_params, name),
        providerFields?.optional_params?.fields?.[name],
      ),
    ),
    ...nestedFirstProviderFields(guardrailData.litellm_params).filter((name) =>
      edited(values[name], shown[name], providerFields?.[name]),
    ),
  ];
  const changedElsewhere = (name: string): boolean =>
    differs(readRecord(latest, name), readRecord(guardrailData.litellm_params?.optional_params, name));
  const nextValue = (name: string): unknown => {
    if (editedNames.includes(name)) {
      return readRecord(saved, name) ?? readRecord(updateData.litellm_params, name) ?? undefined;
    }
    return readRecord(changedElsewhere(name) ? latest : saved, name);
  };
  const merged = Object.keys({ ...(latest ?? {}), ...(saved ?? {}) })
    .map((name) => [name, nextValue(name)])
    .filter(([, value]) => value !== undefined);
  return {
    ...updateData,
    litellm_params: { ...updateData.litellm_params, optional_params: Object.fromEntries(merged) },
  };
};
