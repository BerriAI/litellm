import { z } from "zod";
import type { ParseKeys } from "i18next";
import i18n from "@/i18n/i18n";

const issue = (key: ParseKeys) => ({ error: () => i18n.t(key) });

const confidenceIssue = issue("addModel.emissaryConfigFields.errors.confidenceRange");
const timeoutIssue = issue("addModel.emissaryConfigFields.errors.timeoutMin");
const cooldownIssue = issue("addModel.emissaryConfigFields.errors.cooldownPositive");

const mappingFields = {
  label: z.string().trim().min(1),
  model_group: z
    .string()
    .trim()
    .min(1, issue("addModel.emissaryConfigFields.errors.modelGroupRequired"))
    .refine(
      (group) => !group.startsWith("auto_router/"),
      issue("addModel.emissaryConfigFields.errors.concreteModelGroup"),
    ),
  effort_routing: z.boolean().default(false),
};

// Mirrors EmissaryRouterConfig (litellm/router_strategy/emissary_router/config.py).
const configFields = {
  router_model: z.string().trim().min(1, issue("addModel.emissaryConfigFields.errors.routerModelRequired")),
  models: z
    .array(z.object(mappingFields).strict())
    .min(1, issue("addModel.emissaryConfigFields.errors.modelsRequired")),
  default: z.string().trim(),
  confidence: z.number(confidenceIssue).min(0, confidenceIssue).max(1, confidenceIssue).nullish(),
  is_zdr: z.boolean().default(true),
  timeout_ms: z.number(timeoutIssue).int(timeoutIssue).min(1, timeoutIssue).default(3000),
  circuit_breaker_enabled: z.boolean().default(true),
  circuit_breaker_cooldown_seconds: z.number(cooldownIssue).gt(0, cooldownIssue).default(30),
};

const unique = (values: readonly string[]): boolean => new Set(values).size === values.length;

export const emissaryConfigSchema = z
  .object(configFields)
  .strict()
  .superRefine((value, ctx) => {
    const labels = value.models.map((mapping) => mapping.label);
    if (!unique(labels)) {
      ctx.addIssue({ code: "custom", message: i18n.t("addModel.emissaryConfigFields.errors.labelsUnique") });
    }
    if (!unique(value.models.map((mapping) => mapping.model_group))) {
      ctx.addIssue({ code: "custom", message: i18n.t("addModel.emissaryConfigFields.errors.modelGroupsUnique") });
    }
    if (!labels.includes(value.default)) {
      ctx.addIssue({
        code: "custom",
        message: i18n.t("addModel.emissaryConfigFields.errors.defaultRouted"),
        path: ["default"],
      });
    }
  });

export type EmissaryConfig = z.infer<typeof emissaryConfigSchema>;

export const emptyEmissaryConfig = (): EmissaryConfig => ({
  router_model: "",
  models: [],
  default: "",
  is_zdr: true,
  timeout_ms: 3000,
  circuit_breaker_enabled: true,
  circuit_breaker_cooldown_seconds: 30,
});

// Emissary's router-models payload is typed loosely by the proxy: an entry, preset or label
// that does not parse is skipped rather than failing the whole list.
const lenientArray = <T extends z.ZodType>(item: T) =>
  z
    .array(z.unknown())
    .catch([])
    .transform((entries) =>
      entries.flatMap((entry) => {
        const parsed = item.safeParse(entry);
        return parsed.success ? [parsed.data] : [];
      }),
    );

const presetFields = {
  name: z.string().min(1),
  default: z.string(),
  models: z.array(z.string()),
  effort_routing: z.array(z.string()).catch([]),
  confidence: z.number().min(0).max(1).nullish().catch(undefined),
};

const labelFields = { name: z.string().min(1), efforts: z.array(z.string()).catch([]) };

const routerModelFields = {
  id: z.string().min(1),
  display_name: z.string().optional().catch(undefined),
  status: z.string().optional().catch(undefined),
  stage: z.string().optional().catch(undefined),
  recommended: z
    .object({
      confidence: z.number().min(0).max(1).optional().catch(undefined),
      presets: lenientArray(z.object(presetFields)),
    })
    .catch({ presets: [] }),
  models: lenientArray(z.object(labelFields)).refine((labels) => labels.length > 0),
};

const routerModelSchema = z.object(routerModelFields);

export type EmissaryRouterModel = z.output<typeof routerModelSchema>;

const routerModelList = lenientArray(routerModelSchema);

export const parseEmissaryRouterModels = (entries: readonly unknown[]): EmissaryRouterModel[] =>
  routerModelList.parse(entries);

type Suggestions = Readonly<Record<string, string>>;

/** Routes the preset's labels with its default, confidence and effort flags. Groups the admin already picked are kept. */
export function applyEmissaryPreset(
  config: EmissaryConfig,
  routerModel: EmissaryRouterModel,
  presetName: string,
  suggestions: Suggestions = {},
): EmissaryConfig {
  const preset = routerModel.recommended.presets.find((entry) => entry.name === presetName);
  if (!preset) return config;
  const groups = new Map(config.models.map((mapping) => [mapping.label, mapping.model_group]));
  const withEfforts = new Set(
    routerModel.models.filter((model) => model.efforts.length > 0).map((model) => model.name),
  );
  return {
    ...config,
    router_model: routerModel.id,
    models: preset.models.map((label) => ({
      label,
      model_group: groups.get(label) || suggestions[label] || "",
      effort_routing: withEfforts.has(label) && preset.effort_routing.includes(label),
    })),
    default: preset.default,
    confidence: preset.confidence ?? routerModel.recommended.confidence ?? config.confidence,
  };
}

/** Switches to a router model: its first preset when it has one, else every label with a suggested group. */
export function chooseEmissaryRouterModel(
  config: EmissaryConfig,
  routerModel: EmissaryRouterModel,
  suggestions: Suggestions = {},
): EmissaryConfig {
  const labels = routerModel.models.map((model) => model.name);
  const kept = config.models.filter((mapping) => labels.includes(mapping.label));
  const base = {
    ...config,
    router_model: routerModel.id,
    models: kept,
    confidence: routerModel.recommended.confidence ?? config.confidence,
  };
  const [preset] = routerModel.recommended.presets;
  if (preset) return applyEmissaryPreset(base, routerModel, preset.name, suggestions);
  const routed = new Set(kept.map((mapping) => mapping.label));
  const suggested = labels.filter((label) => !routed.has(label) && suggestions[label]);
  return {
    ...base,
    models: [...kept, ...suggested.map((label) => ({ label, model_group: suggestions[label], effort_routing: false }))],
  };
}

/** Maps one label to a model group, or stops routing it when the group is null. */
export function routeEmissaryLabel(config: EmissaryConfig, label: string, group: string | null): EmissaryConfig {
  if (group === null) return { ...config, models: config.models.filter((mapping) => mapping.label !== label) };
  const routed = config.models.some((mapping) => mapping.label === label);
  return {
    ...config,
    models: routed
      ? config.models.map((mapping) => (mapping.label === label ? { ...mapping, model_group: group } : mapping))
      : [...config.models, { label, model_group: group, effort_routing: false }],
  };
}

export const emissaryModelGroups = (groups: readonly string[], routerName: string): string[] =>
  groups.filter((group) => group !== routerName.trim() && !group.startsWith("auto_router/"));

export interface EmissaryConnection {
  apiKey?: string;
  apiBase?: string;
}

const filled = (value: string | null | undefined): string | undefined => value?.trim() || undefined;

/**
 * The proxy sends its own EMISSARY_API_KEY only to the env or default base, so a base the
 * admin typed (one that differs from the stored base, when editing) needs a key typed with it.
 * A stored base cannot be cleared: the PATCH merge keeps it, so a blank field would list router
 * models against one base and save against another.
 */
export const emissaryConnectionError = (connection: EmissaryConnection, storedApiBase?: string | null) => {
  const apiBase = filled(connection.apiBase);
  const stored = filled(storedApiBase);
  if (stored && !apiBase) return i18n.t("addModel.emissaryRouterForm.storedApiBaseRequired");
  const customBase = apiBase !== undefined && apiBase !== stored;
  return customBase && !filled(connection.apiKey) ? i18n.t("addModel.emissaryRouterForm.keyRequiredForBase") : null;
};

/** A saved router with no new key lists through its stored connection, which never reaches the browser. */
export const emissaryRouterModelsRequest = (
  connection: EmissaryConnection,
  saved?: { modelId: string },
): { api_key?: string; api_base?: string; model_id?: string } => {
  const apiKey = filled(connection.apiKey);
  const apiBase = filled(connection.apiBase);
  if (saved && !apiKey) return { model_id: saved.modelId };
  return { ...(apiKey ? { api_key: apiKey } : {}), ...(apiBase ? { api_base: apiBase } : {}) };
};

export function emissarySaveError(name: string, config: EmissaryConfig): string | null {
  if (!name.trim()) return i18n.t("addModel.emissaryRouterForm.nameRequired");
  const validated = emissaryConfigSchema.safeParse(config);
  if (!validated.success) return validated.error.issues[0].message;
  if (validated.data.models.some((mapping) => mapping.model_group === name.trim()))
    return i18n.t("addModel.emissaryRouterForm.selfSelection");
  return null;
}

/** A blank key or base is left out, so an edit keeps the stored one. */
export const emissaryRouterPayload = (name: string, config: EmissaryConfig, connection: EmissaryConnection) => {
  const apiKey = filled(connection.apiKey);
  const apiBase = filled(connection.apiBase);
  return {
    model_name: name.trim(),
    litellm_params: {
      model: "auto_router/emissary" as const,
      ...(apiKey ? { api_key: apiKey } : {}),
      ...(apiBase ? { api_base: apiBase } : {}),
      emissary_router_config: emissaryConfigSchema.parse(config),
    },
  };
};
