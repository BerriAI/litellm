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

export const createAppGroupBudgetSchema = (
  target: GroupBudgetTarget,
  resources: readonly AppResource[],
  t: TFunction,
) =>
  z.object({ draft: z.custom<AppGroupBudgetDraft>() }).transform(({ draft }, context) => {
    const result = appGroupBudgetBody(draft, target, resources);
    if (result.ok) return result.value;
    context.addIssue({ code: "custom", message: t(result.error) });
    return z.NEVER;
  });
