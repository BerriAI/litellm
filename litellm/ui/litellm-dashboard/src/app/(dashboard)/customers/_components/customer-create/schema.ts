import type { TFunction } from "i18next";
import { z } from "zod";
import { budgetEditorFieldsSchema, budgetLimitFieldsSchema } from "../customerBudgetFieldsSchema";
import { validateCustomerBudgetGroups, type CustomerOrganizationFormError } from "../customerOrganizationForm";
import { toCustomerCreateBody } from "./mapper";

const customerCreateShape = {
  name: z.string(),
  customerOrgId: z.string(),
  limits: budgetLimitFieldsSchema.extend({
    budgetMode: z.enum(["inherit", "custom", "profile"]),
    budgetId: z.string(),
    budgetAmount: z.string(),
  }),
  budgetGroups: z.object({
    defaultGroupId: z.string(),
    groups: z.array(
      budgetEditorFieldsSchema.extend({
        id: z.string(),
        name: z.string(),
        capPolicy: z.enum(["pause_until_reset", "pause_allow_increase"]),
      }),
    ),
  }),
};

const GROUP_ONLY_ERRORS = new Set<CustomerOrganizationFormError>([
  "groupNameRequired",
  "duplicateGroups",
  "groupLimitRequired",
  "defaultRequired",
]);

export const createCustomerCreateSchema = (t: TFunction) =>
  z.object(customerCreateShape).transform((fields, ctx) => {
    const result = toCustomerCreateBody(fields);
    if (result.ok) return result.body;
    const message = t(`customerPortal.createDialog.errors.${result.error}`);
    if (result.error === "nameRequired") {
      ctx.addIssue({ code: "custom", path: ["name"], message });
    } else if (GROUP_ONLY_ERRORS.has(result.error) || !validateCustomerBudgetGroups(fields.budgetGroups).ok) {
      ctx.addIssue({ code: "custom", path: ["budgetGroups"], message });
    } else {
      ctx.addIssue({ code: "custom", path: ["limits"], message });
    }
    return z.NEVER;
  });

export type CustomerCreateFormValues = z.input<ReturnType<typeof createCustomerCreateSchema>>;
