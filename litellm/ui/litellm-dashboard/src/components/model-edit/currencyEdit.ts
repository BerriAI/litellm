import {
  isPriceKey,
  MODEL_INFO_PRICE_KEYS,
  type PricingCurrency,
  type PricingSource,
} from "@/utils/pricingCurrency";
import { displayedLitellmParams, displayedModelInfo, PRICE_KEYS } from "./mapper";
import type { ModelEditSubmitValues, TouchedField, TouchedPricingField } from "./schema";

type Section = Record<string, unknown>;

const PRICE_FIELDS = Object.keys(PRICE_KEYS) as TouchedPricingField[];
const MAIN_PRICE_KEYS = new Set<string>(Object.values(PRICE_KEYS));
const PTU_RATE_KEY = "cost_per_ptu_per_hour";
const CONTROL_KEYS = new Set(["pricing_currency", "usd_per_currency_unit", "pricing_source"]);

export type CurrencyEditRefusal =
  | "price_outside_pricing_fields"
  | "entries_outside_pricing_fields"
  | "prices_edited_with_first_currency";

export type CurrencyEdit =
  | { kind: "unchanged" }
  | { kind: "refused"; reason: CurrencyEditRefusal; keys: string[] }
  | { kind: "declared"; litellmParams: Section; modelInfo: Section };

interface CurrencyEditInput {
  values: ModelEditSubmitValues;
  isFieldTouched: (field: TouchedField) => boolean;
  source: PricingSource | null;
  storedLitellmParams: Section;
  storedModelInfo: Section;
  litellmParams: Section;
  modelInfo: Section;
  modelInfoEdited: boolean;
}

const sameJson = (left: unknown, right: unknown): boolean =>
  JSON.stringify(left ?? null) === JSON.stringify(right ?? null);

const pick = (section: Section, keys: Iterable<string>): Section =>
  Object.fromEntries([...keys].filter((key) => key in section).map((key) => [key, section[key]]));

const changedPrices = (sent: Section, shown: Section, ignored: Set<string>): Section =>
  Object.fromEntries(
    Object.entries(sent).filter(
      ([key, value]) =>
        isPriceKey(key) && !ignored.has(key) && !CONTROL_KEYS.has(key) && !sameJson(value, shown[key]),
    ),
  );

const withoutPrices = (section: Section): Section =>
  Object.fromEntries(Object.entries(section).filter(([key]) => !isPriceKey(key) && !CONTROL_KEYS.has(key)));

const touchedPrices = (values: ModelEditSubmitValues, isFieldTouched: (field: TouchedField) => boolean): Section => {
  const touched: [string, unknown][] = PRICE_FIELDS.filter(isFieldTouched).map((field) => [
    PRICE_KEYS[field],
    values[field] ?? null,
  ]);
  const cacheReadFollowsInput = isFieldTouched("input_cost") && !isFieldTouched("cache_read_cost");
  const followed: [string, unknown][] = cacheReadFollowsInput
    ? [[PRICE_KEYS.cache_read_cost, values.cache_read_cost ?? values.input_cost ?? null]]
    : [];
  return Object.fromEntries([...touched, ...followed]);
};

const shownPrices = (values: ModelEditSubmitValues, recorded: string[]): Section =>
  Object.fromEntries(
    PRICE_FIELDS.map((field): [string, unknown] => [PRICE_KEYS[field], values[field] ?? null]).filter(
      ([key, price]) => price !== null || recorded.includes(key),
    ),
  );

const marker = (currency: PricingCurrency, rate: number): Section =>
  currency === "USD" ? { pricing_currency: currency } : { pricing_currency: currency, usd_per_currency_unit: rate };

export const currencyEdit = ({
  values,
  isFieldTouched,
  source,
  storedLitellmParams,
  storedModelInfo,
  litellmParams,
  modelInfo,
  modelInfoEdited,
}: CurrencyEditInput): CurrencyEdit => {
  const storedCurrency: PricingCurrency = source?.currency ?? "USD";
  const currency: PricingCurrency = values.pricing_currency ?? storedCurrency;
  if (source === null && currency === "USD") return { kind: "unchanged" };
  const currencyChanged = currency !== storedCurrency;
  const declaredRate = Number(
    currency === "USD" ? 1 : (values.usd_per_currency_unit ?? source?.usd_per_currency_unit),
  );
  const rateChanged =
    currency !== "USD" && !currencyChanged && declaredRate !== Number(source?.usd_per_currency_unit);

  const mainPrices = touchedPrices(values, isFieldTouched);
  const jsonPrices = changedPrices(
    litellmParams,
    displayedLitellmParams(storedLitellmParams, source),
    new Set(Object.keys(mainPrices)),
  );
  const shownModelInfo = modelInfoEdited ? displayedModelInfo(storedModelInfo, source) : storedModelInfo;
  const shownPtuRate = displayedModelInfo({ [PTU_RATE_KEY]: storedModelInfo[PTU_RATE_KEY] ?? null }, source)[
    PTU_RATE_KEY
  ];
  const infoPrices: Section = {
    ...changedPrices(modelInfo, shownModelInfo, new Set([PTU_RATE_KEY])),
    ...(sameJson(modelInfo[PTU_RATE_KEY], shownPtuRate) ? {} : { [PTU_RATE_KEY]: modelInfo[PTU_RATE_KEY] ?? null }),
  };

  const displayOnly = Object.keys(infoPrices).filter((key) => !MODEL_INFO_PRICE_KEYS.has(key));
  if (displayOnly.length > 0) {
    return { kind: "refused", reason: "price_outside_pricing_fields", keys: displayOnly };
  }
  const editedOutsideFields = [...Object.keys(jsonPrices), ...Object.keys(infoPrices)];
  if (source === null && editedOutsideFields.length > 0) {
    return { kind: "refused", reason: "prices_edited_with_first_currency", keys: editedOutsideFields };
  }
  const sendsPrices = Object.keys(mainPrices).length + editedOutsideFields.length > 0;
  if (!currencyChanged && !rateChanged && !sendsPrices) {
    return { kind: "declared", litellmParams: withoutPrices(litellmParams), modelInfo: withoutPrices(modelInfo) };
  }

  const recordedParams = Object.keys(source?.litellm_params ?? {});
  const recordedInfo = Object.keys(source?.model_info ?? {});
  const shownInfoNow = modelInfoEdited ? modelInfo : displayedModelInfo(storedModelInfo, source);
  const hidden = currencyChanged
    ? [
        ...recordedParams.filter((key) => !MAIN_PRICE_KEYS.has(key) && !(key in litellmParams)),
        ...recordedInfo.filter((key) => key !== PTU_RATE_KEY && !(key in shownInfoNow)),
      ]
    : [];
  if (hidden.length > 0) return { kind: "refused", reason: "entries_outside_pricing_fields", keys: hidden };

  const resentParams: Section = currencyChanged
    ? {
        ...shownPrices(values, recordedParams),
        ...pick(
          litellmParams,
          recordedParams.filter((key) => !MAIN_PRICE_KEYS.has(key)),
        ),
      }
    : {};
  const resentInfo: Section = currencyChanged
    ? {
        ...pick(shownInfoNow, recordedInfo),
        ...(recordedInfo.includes(PTU_RATE_KEY) ? { [PTU_RATE_KEY]: modelInfo[PTU_RATE_KEY] ?? null } : {}),
      }
    : {};
  const paramsPrices = { ...resentParams, ...jsonPrices, ...mainPrices };
  const sentInfoPrices = { ...resentInfo, ...infoPrices };
  const paramsMarker: Section =
    currencyChanged || Object.keys(paramsPrices).length > 0
      ? marker(currency, declaredRate)
      : rateChanged
        ? { usd_per_currency_unit: declaredRate }
        : {};
  return {
    kind: "declared",
    litellmParams: {
      ...withoutPrices(litellmParams),
      ...paramsPrices,
      ...paramsMarker,
    },
    modelInfo: {
      ...withoutPrices(modelInfo),
      ...sentInfoPrices,
      ...(Object.keys(sentInfoPrices).length > 0 ? marker(currency, declaredRate) : {}),
    },
  };
};
