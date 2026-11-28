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

// Mirrors _PRICE_LIKE_NAME, _NESTED_PRICES and the table settings in
// litellm/litellm_core_utils/deployment_pricing_currency.py
const PRICE_LIKE_KEY = /(?:^|_)cost(?:_|$)/;
const PRICE_TABLE_KEYS = new Set([
  "tiered_pricing",
  "off_peak_pricing",
  "search_context_cost_per_query",
  "search_queries_cost_per_query",
  "output_cost_per_video_clip",
]);
const UNPRICED_TABLE_KEYS = new Set(["range", "max_results_range", "hours_utc", "windows", "weekday_timezone"]);
export const MODEL_INFO_PRICE_KEYS = new Set(["off_peak_pricing", "cost_per_ptu_per_hour"]);

export const isPriceKey = (key: string): boolean => PRICE_LIKE_KEY.test(key) || PRICE_TABLE_KEYS.has(key);

const inCurrency = (value: unknown, usdPerUnit: number): unknown => {
  if (typeof value === "number") return value / usdPerUnit;
  if (Array.isArray(value)) return value.map((entry) => inCurrency(entry, usdPerUnit));
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [
        key,
        UNPRICED_TABLE_KEYS.has(key) ? entry : inCurrency(entry, usdPerUnit),
      ]),
    );
  }
  return value;
};

export const pricesInSourceCurrency = (
  section: Record<string, unknown>,
  entered: Record<string, unknown>,
  source: PricingSource | null,
): Record<string, unknown> => {
  if (source === null) return section;
  const usdPerUnit = Number(source.usd_per_currency_unit);
  return Object.fromEntries(
    Object.entries(section).map(([key, value]) => [
      key,
      !isPriceKey(key) ? value : key in entered ? entered[key] : inCurrency(value, usdPerUnit),
    ]),
  );
};
