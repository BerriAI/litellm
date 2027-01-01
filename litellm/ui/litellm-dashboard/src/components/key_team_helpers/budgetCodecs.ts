import { z } from "zod";

import { type BudgetLimitPayloadEntry, budgetLimitsToEntries, validBudgetLimits } from "./budgetLimitsPayload";
import type { BudgetWindowEntry } from "./BudgetWindowsEditor";
import {
  entriesToModelMaxBudget,
  type ModelBudgetConfig,
  type ModelMaxBudget,
  modelMaxBudgetToEntries,
} from "./ModelMaxBudgetEditor";

export const budgetWindowsCodec = z.codec(
  z.custom<BudgetWindowEntry[]>(),
  z.custom<BudgetLimitPayloadEntry[] | null | undefined>(),
  { decode: validBudgetLimits, encode: budgetLimitsToEntries },
);

/** Reads both spellings of a budget. A row without a budget, such as one with only a token limit, stays as stored. */
const readableRow = ([model, config]: [string, ModelBudgetConfig]) => [
  model,
  entriesToModelMaxBudget(modelMaxBudgetToEntries({ [model]: config }))[model] ?? config,
];

export const modelBudgetsCodec = z.codec(z.custom<ModelMaxBudget>(), z.custom<ModelMaxBudget | null | undefined>(), {
  decode: (budgets) => budgets,
  encode: (stored) => Object.fromEntries(Object.entries(stored ?? {}).map(readableRow)),
});
