import type { TFunction } from "i18next";
import { z } from "zod";
import { budgetEditorFieldsSchema } from "../customerBudgetFieldsSchema";
import { CUSTOMER_HIERARCHY_FORM_ERRORS, type CustomerHierarchyCreateTarget } from "../customerHierarchyForms";
import { toHierarchyCreate } from "./mapper";

export const createHierarchyCreateSchema = (target: CustomerHierarchyCreateTarget, t: TFunction) =>
  z
    .object({
      alias: z.string(),
      identifier: z.string(),
      budget: budgetEditorFieldsSchema.extend({ templateId: z.string() }),
    })
    .transform((fields, ctx) => {
      const result = toHierarchyCreate(target, fields);
      if (result.ok) return result.create;
      const message = t(CUSTOMER_HIERARCHY_FORM_ERRORS[result.error]);
      ctx.addIssue({
        code: "custom",
        path: [result.error === "invalidIdentifier" ? "identifier" : "budget"],
        message,
      });
      return z.NEVER;
    });

export type HierarchyCreateFormValues = z.input<ReturnType<typeof createHierarchyCreateSchema>>;
