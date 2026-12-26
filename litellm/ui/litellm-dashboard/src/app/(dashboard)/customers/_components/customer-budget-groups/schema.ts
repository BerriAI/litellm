import { z } from "zod";
import { budgetEditorFieldsSchema } from "../customerBudgetFieldsSchema";
import type { BudgetGroups } from "../customerBudgetGroupsPlan";
import { toCustomerBudgetGroupsPlan } from "./mapper";

const budgetGroupRowSchema = budgetEditorFieldsSchema.extend({
  id: z.string(),
  name: z.string(),
  capPolicy: z.enum(["pause_until_reset", "pause_allow_increase"]),
});

export const customerBudgetGroupsSchema = (organization: BudgetGroups, memberGroups: boolean) =>
  z
    .object({
      groups: z.array(budgetGroupRowSchema),
      defaultGroupId: z.string(),
    })
    .transform((values) => toCustomerBudgetGroupsPlan(organization, values, memberGroups));
