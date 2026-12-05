import { z } from "zod";

export const budgetWindowFields = z.array(
  z.object({ budget_duration: z.string().min(1), max_budget: z.number().nonnegative() }),
);

export type BudgetWindowFields = z.infer<typeof budgetWindowFields>;
