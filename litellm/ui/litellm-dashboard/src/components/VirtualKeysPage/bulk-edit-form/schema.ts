import type { TFunction } from "i18next";
import { z } from "zod";

const bulkKeyEditFields = {
  teamId: z.string().nullable(),
  userId: z.string().nullable(),
  budgetInput: z.string(),
  duration: z.string().nullable(),
};

export const bulkKeyEditSchema = z.object(bulkKeyEditFields);

export const bulkKeyBudgetSchema = z.string().transform((input, ctx) => {
  const amount = Number(input);
  if (input.trim() !== "" && Number.isFinite(amount) && amount >= 0) return amount;
  ctx.addIssue({ code: "custom" });
  return z.NEVER;
});

export const buildBulkKeyEditSchema = (action: "team" | "user" | "budget", t: TFunction) =>
  bulkKeyEditSchema.superRefine((values, ctx) => {
    if (action === "team" && !values.teamId) {
      ctx.addIssue({
        code: "custom",
        path: ["teamId"],
        message: t("apiKeys.virtualKeysTable.bulkEdit.teamRequired"),
      });
      return;
    }

    if (action === "user" && !values.userId) {
      ctx.addIssue({
        code: "custom",
        path: ["userId"],
        message: t("apiKeys.virtualKeysTable.bulkEdit.userRequired"),
      });
      return;
    }

    if (action === "budget") {
      if (!bulkKeyBudgetSchema.safeParse(values.budgetInput).success) {
        ctx.addIssue({
          code: "custom",
          path: ["budgetInput"],
          message: t("apiKeys.virtualKeysTable.bulkEdit.invalidBudget"),
        });
      }
      if (!values.duration) {
        ctx.addIssue({
          code: "custom",
          path: ["duration"],
          message: t("apiKeys.virtualKeysTable.bulkEdit.resetPeriodRequired"),
        });
      }
    }
  });
