import { z } from "zod";

export const PRICING_CURRENCIES = ["USD", "EUR", "HUF"] as const;
export type PricingCurrency = (typeof PRICING_CURRENCIES)[number];

const pricingSourceShape = {
  currency: z.enum(PRICING_CURRENCIES),
  usd_per_currency_unit: z.string(),
  litellm_params: z.record(z.string(), z.unknown()),
  model_info: z.record(z.string(), z.unknown()),
  revision: z.string(),
};
const pricingSourceSchema = z.object(pricingSourceShape);
export type PricingSource = z.infer<typeof pricingSourceSchema>;

export const parsePricingSource = (raw: unknown): PricingSource | null => {
  const parsed = pricingSourceSchema.safeParse(raw);
  return parsed.success ? parsed.data : null;
};

export const readPricingSource = (modelInfo: unknown): PricingSource | null =>
  modelInfo !== null && typeof modelInfo === "object"
    ? parsePricingSource((modelInfo as Record<string, unknown>).pricing_source)
    : null;

export const isPositiveUsdRate = (value: unknown): boolean => {
  if (value === null || value === undefined) return false;
  const text = String(value).trim();
  if (text === "") return false;
  const rate = Number(text);
  return Number.isFinite(rate) && rate > 0;
};

export const enteredPrice = (source: PricingSource, key: string): unknown =>
  source.litellm_params[key] ?? source.model_info[key];

export const formatEnteredPerMillion = (perToken: unknown): string | null => {
  if (perToken === null || perToken === undefined || !Number.isFinite(Number(perToken))) return null;
  return (Number(perToken) * 1_000_000).toFixed(2);
};

// Mirrors the price families in litellm/litellm_core_utils/deployment_pricing_currency.py: only rate leaves
// convert, so tier ranges, off-peak schedules and clip labels stay as they are.
const PRICE_LIKE_KEY = /(?:^|_)cost(?:_|$)/;
const TIERED_PRICING = "tiered_pricing";
const OFF_PEAK_PRICING = "off_peak_pricing";
const VIDEO_CLIP_PRICING = "output_cost_per_video_clip";
const SEARCH_PRICE_TABLES = new Set(["search_context_cost_per_query", "search_queries_cost_per_query"]);
const PRICE_TABLE_KEYS = new Set([TIERED_PRICING, OFF_PEAK_PRICING, VIDEO_CLIP_PRICING, ...SEARCH_PRICE_TABLES]);
const TIER_BOUNDS = new Set(["range", "max_results_range"]);
const OFF_PEAK_RATES = new Set([
  "input_cost_per_token",
  "output_cost_per_token",
  "output_cost_per_reasoning_token",
  "cache_read_input_token_cost",
  "explicit_cache_read_input_token_cost",
  "cache_creation_input_token_cost",
]);
const SEARCH_CONTEXT_SIZES = new Set([
  "search_context_size_low",
  "search_context_size_medium",
  "search_context_size_high",
]);
export const DEPLOYMENT_MODEL_INFO_PRICE_KEYS = new Set([OFF_PEAK_PRICING, "cost_per_ptu_per_hour"]);

export const asRecord = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? Object.fromEntries(Object.entries(value)) : {};

export const isPriceKey = (key: string): boolean => PRICE_LIKE_KEY.test(key) || PRICE_TABLE_KEYS.has(key);

const isTable = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);

const amount = (value: unknown, usdPerUnit: number): unknown =>
  typeof value === "number" ? value / usdPerUnit : value;

const rateTable = (value: unknown, isRate: (key: string) => boolean, usdPerUnit: number): unknown =>
  isTable(value)
    ? Object.fromEntries(
        Object.entries(value).map(([key, entry]) => [key, isRate(key) ? amount(entry, usdPerUnit) : entry]),
      )
    : value;

const isTierRate = (key: string): boolean => !TIER_BOUNDS.has(key) && PRICE_LIKE_KEY.test(key);

const priceInCurrency = (key: string, value: unknown, usdPerUnit: number): unknown => {
  if (key === TIERED_PRICING) {
    return Array.isArray(value) ? value.map((tier) => rateTable(tier, isTierRate, usdPerUnit)) : value;
  }
  if (key === OFF_PEAK_PRICING) return rateTable(value, (rate) => OFF_PEAK_RATES.has(rate), usdPerUnit);
  if (key === VIDEO_CLIP_PRICING) {
    return isTable(value)
      ? Object.fromEntries(
          Object.entries(value).map(([duration, rates]) => [duration, rateTable(rates, () => true, usdPerUnit)]),
        )
      : value;
  }
  if (SEARCH_PRICE_TABLES.has(key) && isTable(value)) {
    return rateTable(value, (size) => SEARCH_CONTEXT_SIZES.has(size), usdPerUnit);
  }
  return amount(value, usdPerUnit);
};

export const pricesInSourceCurrency = (
  section: Record<string, unknown>,
  entered: Record<string, unknown>,
  source: PricingSource | null,
): Record<string, unknown> => {
  if (source === null) return section;
  const usdPerUnit = Number(source.usd_per_currency_unit);
  const shown = (key: string, value: unknown): unknown => {
    if (!isPriceKey(key)) return value;
    if (key in entered) return entered[key];
    return priceInCurrency(key, value, usdPerUnit);
  };
  return Object.fromEntries(Object.entries(section).map(([key, value]) => [key, shown(key, value)]));
};
