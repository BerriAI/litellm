import type { BudgetWindowEntry } from "../key_team_helpers/BudgetWindowsEditor";
import { budgetLimitsCreate } from "../key_team_helpers/budgetLimitsPayload";
import type { ModelMaxBudget } from "../key_team_helpers/ModelMaxBudgetEditor";
import type { CreateUserFormValues } from "./schema";

export const buildCreateUserPayload = (
  values: CreateUserFormValues,
  isPersonalKeyOpen: boolean,
  budgetLimits: readonly BudgetWindowEntry[] = [],
  modelMaxBudget: ModelMaxBudget = {},
) => {
  const { supply_user_id, user_id, user_alias, ...fields } = values;
  if (!isPersonalKeyOpen) {
    delete fields.models;
  }
  const trimmedAlias = user_alias?.trim();
  const baseFields = trimmedAlias ? { ...fields, user_alias: trimmedAlias } : fields;
  const apiValues = supply_user_id ? { ...baseFields, user_id: user_id?.trim() } : baseFields;
  const withModels =
    (!fields.models || fields.models.length === 0) && values.user_role !== "proxy_admin"
      ? { ...apiValues, models: ["no-default-models"] }
      : apiValues;
  const validBudgetLimits = budgetLimitsCreate(budgetLimits);
  const withBudgets = {
    ...withModels,
    ...(validBudgetLimits !== undefined ? { budget_limits: validBudgetLimits } : {}),
    ...(Object.keys(modelMaxBudget).length > 0 ? { model_max_budget: modelMaxBudget } : {}),
  };
  if (!withBudgets.organization_ids) {
    return withBudgets;
  }
  const { organization_ids, ...rest } = withBudgets;
  return { ...rest, organizations: organization_ids };
};
