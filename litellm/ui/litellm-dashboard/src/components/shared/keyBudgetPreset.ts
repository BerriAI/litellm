export interface KeyBudgetPreset {
  readonly budgetId: string;
  readonly maxBudget: number | null;
  readonly rpmLimit: number | null;
  readonly tpmLimit: number | null;
  readonly budgetDuration: string | null;
}

interface PresetSource {
  readonly budget_id?: string | null;
  readonly litellm_budget_table?: Readonly<Record<string, unknown>> | null;
}

interface PresetLimits {
  readonly max_budget: number | null;
  readonly budget_duration?: string | null;
  readonly rpm_limit?: number | null;
  readonly tpm_limit?: number | null;
}

const numberOrNull = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

const stringOrNull = (value: unknown): string | null => (typeof value === "string" && value !== "" ? value : null);

export const keyBudgetPreset = (key: PresetSource): KeyBudgetPreset | null => {
  if (!key.budget_id) return null;
  const table = key.litellm_budget_table ?? {};
  return {
    budgetId: key.budget_id,
    maxBudget: numberOrNull(table.max_budget),
    rpmLimit: numberOrNull(table.rpm_limit),
    tpmLimit: numberOrNull(table.tpm_limit),
    budgetDuration: stringOrNull(table.budget_duration),
  };
};

export const withBudgetPreset = <T extends PresetSource & PresetLimits>(key: T): T => {
  const preset = keyBudgetPreset(key);
  if (!preset) return key;
  return {
    ...key,
    max_budget: key.max_budget ?? preset.maxBudget,
    budget_duration: stringOrNull(key.budget_duration) ?? preset.budgetDuration ?? key.budget_duration,
    rpm_limit: key.rpm_limit ?? preset.rpmLimit,
    tpm_limit: key.tpm_limit ?? preset.tpmLimit,
  };
};

export const budgetPresetUpdate = (selected: string | null, stored: string | null | undefined): string | undefined =>
  selected === null || selected === (stored ?? null) ? undefined : selected;

interface UpdatableKey {
  readonly budget_id?: string | null;
  readonly litellm_budget_table: Readonly<Record<string, unknown>>;
}

export const mergeUpdatedKey = <T extends UpdatableKey>(current: T, updated: Partial<T>): T => {
  const budgetChanged = updated.budget_id !== undefined && updated.budget_id !== current.budget_id;
  return { ...current, ...updated, ...(budgetChanged ? { litellm_budget_table: {} } : {}) };
};
