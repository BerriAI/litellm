import { enteredPrice, type PricingCurrency, type PricingSource } from "@/utils/pricingCurrency";
import { PRICE_KEYS } from "./mapper";
import type { ModelEditSubmitValues, TouchedField, TouchedPricingField } from "./schema";

type Section = Record<string, unknown>;

const PRICE_FIELDS = Object.keys(PRICE_KEYS) as TouchedPricingField[];
const CURRENCY_TOUCH_FIELDS: readonly TouchedField[] = [...PRICE_FIELDS, "pricing_currency", "usd_per_currency_unit"];
const MARKER_KEYS = ["pricing_currency", "usd_per_currency_unit"] as const;

// Mirrors _PRICE_LIKE_NAME and _NESTED_PRICES in litellm/litellm_core_utils/deployment_pricing_currency.py
const PRICE_LIKE_KEY = /(?:^|_)cost(?:_|$)/;
const PRICE_TABLE_KEYS = new Set(["tiered_pricing", "off_peak_pricing"]);

export type CurrencyEdit =
  | { kind: "unchanged" }
  | { kind: "opt_out"; litellmParams: Section }
  | {
      kind: "declared";
      currency: PricingCurrency;
      rate: number;
      source: PricingSource | null;
      litellmParams: Section;
      modelInfo: Section;
    };

interface CurrencyEditInput {
  values: ModelEditSubmitValues;
  isFieldTouched: (field: TouchedField) => boolean;
  source: PricingSource | null;
  storedLitellmParams: Section;
  storedModelInfo: Section;
  litellmParams: Section;
  modelInfo: Section;
}

const sameJson = (left: unknown, right: unknown): boolean => JSON.stringify(left) === JSON.stringify(right);

const isPriceEntry = (key: string, record: Section): boolean =>
  PRICE_LIKE_KEY.test(key) || PRICE_TABLE_KEYS.has(key) || key in record;

const withEchoesInSourceCurrency = (section: Section, stored: Section, record: Section): Section =>
  Object.fromEntries(
    Object.entries(section).flatMap(([key, value]): [string, unknown][] => {
      if (!isPriceEntry(key, record) || !sameJson(value, stored[key])) return [[key, value]];
      return key in record ? [[key, record[key]]] : [];
    }),
  );

const formPrices = (
  values: ModelEditSubmitValues,
  isFieldTouched: (field: TouchedField) => boolean,
  source: PricingSource | null,
): Section => {
  const priceOf = (field: TouchedPricingField): unknown => {
    if (isFieldTouched(field)) return values[field];
    if (field === "cache_read_cost" && isFieldTouched("input_cost")) {
      return values.cache_read_cost ?? values.input_cost ?? undefined;
    }
    return source === null ? undefined : (enteredPrice(source, PRICE_KEYS[field]) ?? undefined);
  };
  return Object.fromEntries(
    PRICE_FIELDS.map((field): [string, unknown] => [PRICE_KEYS[field], priceOf(field)]).filter(
      ([, price]) => price !== undefined,
    ),
  );
};

export const currencyEdit = ({
  values,
  isFieldTouched,
  source,
  storedLitellmParams,
  storedModelInfo,
  litellmParams,
  modelInfo,
}: CurrencyEditInput): CurrencyEdit => {
  const currency = values.pricing_currency ?? "USD";
  if (!CURRENCY_TOUCH_FIELDS.some(isFieldTouched)) return { kind: "unchanged" };
  if (currency === "USD" && source?.currency !== "USD") {
    return source === null
      ? { kind: "unchanged" }
      : { kind: "opt_out", litellmParams: { ...litellmParams, pricing_currency: null } };
  }
  const rate = currency === "USD" ? 1 : Number(values.usd_per_currency_unit);
  const prices = formPrices(values, isFieldTouched, source);
  const infoInSourceCurrency = withEchoesInSourceCurrency(modelInfo, storedModelInfo, source?.model_info ?? {});
  return {
    kind: "declared",
    currency,
    rate,
    source,
    litellmParams: {
      ...withEchoesInSourceCurrency(litellmParams, storedLitellmParams, source?.litellm_params ?? {}),
      ...prices,
      pricing_currency: currency,
      usd_per_currency_unit: rate,
    },
    modelInfo: Object.fromEntries(Object.entries(infoInSourceCurrency).filter(([key]) => !(key in prices))),
  };
};

const inUsd = (value: unknown, rate: number): unknown => (typeof value === "number" ? value * rate : value);

const enteredEntries = (section: Section, record: Section): Section =>
  Object.fromEntries(Object.entries(section).filter(([key]) => isPriceEntry(key, record)));

const withoutKeys = (section: Section, keys: readonly string[]): Section =>
  Object.fromEntries(Object.entries(section).filter(([key]) => !keys.includes(key)));

const recorded = (stored: Section, sent: Section): Section =>
  Object.fromEntries(
    Object.entries({ ...withoutKeys(stored, Object.keys(sent)), ...sent }).filter(([, value]) => value != null),
  );

export const locallyStoredPricing = (
  edit: CurrencyEdit,
  litellmParams: Section,
  modelInfo: Section,
): { litellmParams: Section; modelInfo: Section } => {
  if (edit.kind === "unchanged") return { litellmParams, modelInfo };
  if (edit.kind === "opt_out") {
    return {
      litellmParams: withoutKeys(litellmParams, MARKER_KEYS),
      modelInfo: withoutKeys(modelInfo, ["pricing_source"]),
    };
  }
  const paramsRecord = edit.source?.litellm_params ?? {};
  const infoRecord = edit.source?.model_info ?? {};
  const sentParams = enteredEntries(withoutKeys(edit.litellmParams, MARKER_KEYS), paramsRecord);
  const sentInfo = enteredEntries(edit.modelInfo, infoRecord);
  const toUsd = (section: Section) =>
    Object.fromEntries(Object.entries(section).map(([key, value]) => [key, inUsd(value, edit.rate)]));
  const pricingSource: PricingSource = {
    currency: edit.currency,
    usd_per_currency_unit: String(edit.rate),
    litellm_params: recorded(paramsRecord, sentParams),
    model_info: recorded(withoutKeys(infoRecord, Object.keys(sentParams)), sentInfo),
    revision: edit.source?.revision ?? "",
  };
  return {
    litellmParams: { ...withoutKeys(litellmParams, MARKER_KEYS), ...toUsd(sentParams) },
    modelInfo: { ...modelInfo, ...toUsd(sentInfo), pricing_source: pricingSource },
  };
};
