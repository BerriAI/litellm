import {
  budgetChanges,
  budgetPolicyChanges,
  compactBudgetEditorFields,
  compactBudgetEditorValue,
  type Budget,
  type BudgetEditorFields,
} from "../../customers/_components/customerBudgetForm";
import type { ApplicationRow } from "./applications";
import type { App } from "./appForms";

export type DefaultScope = "organization" | "member";
export type DefaultValue = { source: string; budget: Budget | null };
export type DefaultDraft = { appId: string | null; value: DefaultValue; saved: DefaultValue; error?: string };

export function defaultValue(
  app: App | null,
  scope: DefaultScope,
  groups: readonly { budget_id: string }[],
): DefaultValue {
  const id = scope === "member" ? app?.default_customer_member_budget_id : app?.default_tier_budget_id;
  const budget = scope === "member" ? app?.default_customer_member_budget ?? null : null;
  const custom = budget !== null && !groups.some((group) => group.budget_id === id);
  if (custom) return { source: "custom", budget };
  return { source: id ? `profile:${id}` : "inherit", budget };
}

export function sameDefault(left: DefaultValue, right: DefaultValue) {
  if (left.source !== right.source) return false;
  if (left.source !== "custom") return true;
  return (
    Object.keys(budgetChanges(left.budget ?? {}, right.budget)).length === 0 &&
    Object.keys(budgetChanges(right.budget ?? {}, left.budget)).length === 0
  );
}

export function defaultPatch(draft: DefaultDraft, scope: DefaultScope) {
  const id = draft.value.source.startsWith("profile:") ? draft.value.source.slice(8) : null;
  if (scope === "organization") return { default_tier_budget_id: id };
  if (draft.value.source !== "custom") return { default_customer_member_budget_id: id };
  return {
    default_customer_member_budget: {
      ...budgetChanges(draft.value.budget ?? {}, draft.saved.budget),
      ...budgetPolicyChanges(draft.value.budget, draft.saved.budget),
    },
  };
}

export function pruneSavedDefaultDrafts(
  drafts: Record<string, DefaultDraft>,
  rows: readonly ApplicationRow[],
  valueFor: (app: App | null) => DefaultValue,
): Record<string, DefaultDraft> {
  const entries = Object.entries(drafts);
  const remaining = entries.filter(([id, draft]) => {
    const app = rows.find(({ resource }) => resource.resource_id === id)?.app;
    return !app || !sameDefault(draft.value, draft.saved) || !sameDefault(valueFor(app), draft.saved);
  });
  return remaining.length === entries.length ? drafts : Object.fromEntries(remaining);
}

export const memberDefaultDraft = (budget: Budget | null): BudgetEditorFields => ({
  ...compactBudgetEditorFields(budget),
  budgetEnabled: true,
});

export const memberDefaultBody = (fields: BudgetEditorFields, budget: Budget | null) =>
  compactBudgetEditorValue(fields, budget);
