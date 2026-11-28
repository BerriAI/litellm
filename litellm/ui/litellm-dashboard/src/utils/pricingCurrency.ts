import { z } from "zod";

export const PRICING_CURRENCIES = ["USD", "EUR", "HUF"] as const;
export type PricingCurrency = (typeof PRICING_CURRENCIES)[number];

const pricingSourceSchema = z.object({
  currency: z.enum(PRICING_CURRENCIES),
  usd_per_currency_unit: z.string(),
  litellm_params: z.record(z.string(), z.unknown()),
  model_info: z.record(z.string(), z.unknown()),
  revision: z.string(),
});
export type PricingSource = z.infer<typeof pricingSourceSchema>;

export const parsePricingSource = (raw: unknown): PricingSource | null => {
  const parsed = pricingSourceSchema.safeParse(raw);
  return parsed.success ? parsed.data : null;
};

export const readPricingSource = (modelInfo: unknown): PricingSource | null =>
  modelInfo !== null && typeof modelInfo === "object"
    ? parsePricingSource((modelInfo as Record<string, unknown>).pricing_source)
    : null;

export const isPositiveUsdRate = (value: unknown): boolean =>
  value !== null &&
  value !== undefined &&
  String(value).trim() !== "" &&
  Number.isFinite(Number(value)) &&
  Number(value) > 0;

export const enteredPrice = (source: PricingSource, key: string): unknown =>
  source.litellm_params[key] ?? source.model_info[key];

export const formatEnteredPerMillion = (perToken: unknown): string | null => {
  if (perToken === null || perToken === undefined || !Number.isFinite(Number(perToken))) return null;
  return (Number(perToken) * 1_000_000).toFixed(2);
};
