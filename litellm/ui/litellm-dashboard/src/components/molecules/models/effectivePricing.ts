export type PricingSource = "custom" | "costMap";

export interface EffectivePrice {
  field: string;
  rate: number;
  perMillionTokens: boolean;
  source: PricingSource;
}

const FIELD_ORDER = ["input_cost", "output_cost", "cache_read", "cache_creation"];

const groupRank = (field: string): number => {
  const rank = FIELD_ORDER.findIndex((prefix) => field.startsWith(prefix));
  return rank === -1 ? FIELD_ORDER.length : rank;
};

const isPriceField = (field: string, value: unknown): value is number =>
  typeof value === "number" && /(^|_)cost(_|$)/.test(field);

export const effectivePrices = (modelInfo: object | null | undefined): EffectivePrice[] => {
  const info: Record<string, unknown> = { ...modelInfo };
  const overrides = new Set(Array.isArray(info.pricing_overrides) ? info.pricing_overrides : []);
  return Object.entries(info)
    .flatMap(([field, value]) =>
      isPriceField(field, value)
        ? [
            {
              field,
              rate: value,
              perMillionTokens: field.includes("token"),
              source: overrides.has(field) ? ("custom" as const) : ("costMap" as const),
            },
          ]
        : [],
    )
    .sort(
      (a, b) =>
        groupRank(a.field) - groupRank(b.field) || a.field.length - b.field.length || a.field.localeCompare(b.field),
    );
};

export const formatRate = ({ rate, perMillionTokens }: Pick<EffectivePrice, "rate" | "perMillionTokens">): string =>
  String(Number((perMillionTokens ? rate * 1_000_000 : rate).toPrecision(12)));
