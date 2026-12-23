import type { TFunction } from "i18next";
import { z } from "zod";
import type { Budget, BudgetEditorFields } from "../../customers/_components/customerBudgetForm";
import { memberDefaultBody, type DefaultDraft } from "./appBudgetDefaultsMapper";

export const createMemberDefaultSchema = (budget: Budget | null, t: TFunction) =>
  z.object({ draft: z.custom<BudgetEditorFields>() }).transform(({ draft }, context) => {
    const result = memberDefaultBody(draft, budget);
    if (result.ok) return result.value;
    context.addIssue({ code: "custom", message: t(result.error) });
    return z.NEVER;
  });

export const appBudgetDefaultsSchema = z.object({
  drafts: z.record(z.string(), z.custom<DefaultDraft>()),
});
