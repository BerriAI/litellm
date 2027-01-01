import type { TFunction } from "i18next";
import { z } from "zod";

const isValidOptionalBudget = (value: string): boolean => {
  const trimmed = value.trim();
  if (trimmed === "") return true;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) && parsed >= 0;
};

export const createEditCustomerSchema = (t: TFunction) =>
  z.object({
    alias: z.string(),
    budget: z.string().refine(isValidOptionalBudget, {
      message: t("customerPortal.createDialog.errors.invalidBudget"),
    }),
  });

export type EditCustomerFormValues = z.output<ReturnType<typeof createEditCustomerSchema>>;
