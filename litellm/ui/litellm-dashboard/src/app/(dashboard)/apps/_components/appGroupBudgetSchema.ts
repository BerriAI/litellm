import type { TFunction } from "i18next";
import { z } from "zod";
import type { budgetSelectionFields } from "../../customers/_components/customerBudgetForm";
import type { AppResource } from "./appForms";
import type { GroupBudgetTarget } from "./AppGroupBudgetDialog";
import { appGroupBudgetBody } from "./appGroupBudgetMapper";

export type AppGroupBudgetDraft = ReturnType<typeof budgetSelectionFields> & {
  name: string;
  appResources: string[];
  description: string;
  organization: string;
};

const appGroupBudgetShape = {
  name: z.string(),
  appResources: z.array(z.string()),
  description: z.string(),
  organization: z.string(),
  budgetSource: z.string(),
  budget: z.custom<AppGroupBudgetDraft["budget"]>(),
  policy: z.custom<AppGroupBudgetDraft["policy"]>(),
};

function groupErrorPath(error: string): [string] {
  if (error === "apps.groups.nameRequired") return ["name"];
  if (error === "apps.groups.customerRequired") return ["organization"];
  return ["budget"];
}

export const createAppGroupBudgetSchema = (
  target: GroupBudgetTarget,
  resources: readonly AppResource[],
  t: TFunction,
) =>
  z.object(appGroupBudgetShape).transform((draft, context) => {
    const result = appGroupBudgetBody(draft, target, resources);
    if (result.ok) return result.value;
    context.addIssue({ code: "custom", path: groupErrorPath(result.error), message: t(result.error) });
    return z.NEVER;
  });

export type AppGroupBudgetFormValues = z.input<ReturnType<typeof createAppGroupBudgetSchema>>;
