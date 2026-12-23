import { customerBudgetGroupRows, planCustomerBudgetGroups, type BudgetGroups } from "../customerBudgetGroupsPlan";
import type { CustomerBudgetGroupFields } from "../customerOrganizationForm";

export interface CustomerBudgetGroupsValues {
  groups: CustomerBudgetGroupFields[];
  defaultGroupId: string;
}

export function customerBudgetGroupsDefaults(organization: BudgetGroups): CustomerBudgetGroupsValues {
  return {
    groups: customerBudgetGroupRows(organization),
    defaultGroupId: organization.default_budget_template_id ?? "",
  };
}

export function toCustomerBudgetGroupsPlan(
  organization: BudgetGroups,
  values: CustomerBudgetGroupsValues,
  memberGroups: boolean,
) {
  return planCustomerBudgetGroups(organization, values.groups, values.defaultGroupId, memberGroups);
}
