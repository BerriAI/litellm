import { budgetSelectionFields, budgetSelectionValue } from "../../customers/_components/customerBudgetForm";
import type { BudgetGroups } from "../../customers/_components/customerBudgetGroupsPlan";
import type { App, AppResource } from "./appForms";
import type { GroupBudgetTarget } from "./AppGroupBudgetDialog";
import type { AppGroupBudgetDraft } from "./appGroupBudgetSchema";

export function appGroupBudgetDraft(
  target: GroupBudgetTarget,
  apps: readonly App[],
  profiles: BudgetGroups["default_budgets"],
  defaultBudgetId?: string | null,
): AppGroupBudgetDraft {
  const entity = target.kind === "group" ? target.group : target.organization;
  return {
    name: target.group?.name ?? "",
    appResources: apps
      .filter((app) => target.group && app.app_group_id === target.group.app_group_id)
      .map((app) => app.resource_id),
    description: target.group?.description ?? "",
    organization: target.kind === "organization" ? target.organization?.customer_org_id ?? "" : "",
    ...budgetSelectionFields(entity, profiles, defaultBudgetId),
  };
}

export function appGroupBudgetBody(
  fields: AppGroupBudgetDraft,
  target: GroupBudgetTarget,
  resources: readonly AppResource[],
) {
  if (target.kind === "group" && !fields.name.trim()) return { ok: false, error: "apps.groups.nameRequired" } as const;
  if (target.kind === "organization" && !fields.organization)
    return { ok: false, error: "apps.groups.customerRequired" } as const;
  const entity = target.kind === "group" ? target.group : target.organization;
  const budget = budgetSelectionValue(fields, entity?.budget);
  if (!budget.ok) return budget;
  return {
    ok: true,
    value: {
      name: fields.name.trim(),
      selectedApps: resources
        .filter((resource) => fields.appResources.includes(resource.resource_id))
        .map(({ resource_type, resource_id }) => ({ resource_type, resource_id })),
      description: fields.description || null,
      organization: fields.organization,
      selection: budget.value,
    },
  } as const;
}
