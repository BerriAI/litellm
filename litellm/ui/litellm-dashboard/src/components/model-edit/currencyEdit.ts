import {
  asRecord,
  isPriceKey,
  DEPLOYMENT_MODEL_INFO_PRICE_KEYS,
  readPricingSource,
  type PricingCurrency,
  type PricingSource,
} from "@/utils/pricingCurrency";
import { displayedLitellmParams, displayedModelInfo, PRICE_KEYS } from "./mapper";
import type { ModelEditSubmitValues, TouchedField, TouchedPricingField } from "./schema";

type Section = Record<string, unknown>;

const PRICE_FIELDS = Object.keys(PRICE_KEYS) as TouchedPricingField[];
const PTU_RATE_KEY = "cost_per_ptu_per_hour";
const CONTROL_KEYS = new Set(["pricing_currency", "usd_per_currency_unit", "pricing_source"]);

export type CurrencyEditRefusal = "entries_outside_pricing_fields";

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

const isEditedPrice = (key: string, value: unknown, shown: Section, ignored: Set<string>): boolean => {
  if (!isPriceKey(key) || CONTROL_KEYS.has(key)) return false;
  return !ignored.has(key) && !sameJson(value, shown[key]);
};

const changedPrices = (sent: Section, shown: Section, ignored: Set<string>): Section =>
  Object.fromEntries(Object.entries(sent).filter(([key, value]) => isEditedPrice(key, value, shown, ignored)));

const hasEntries = (section: Section): boolean => Object.keys(section).length > 0;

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

const marker = (currency: PricingCurrency, rate: string): Section =>
  currency === "USD" ? { pricing_currency: currency } : { pricing_currency: currency, usd_per_currency_unit: rate };

const rateText = (rate: unknown): string => String(rate ?? "").trim();

interface DeclaredCurrency {
  currency: PricingCurrency;
  currencyChanged: boolean;
  declaredRate: string;
  rateChanged: boolean;
}

const declaredCurrency = (values: ModelEditSubmitValues, source: PricingSource | null): DeclaredCurrency => {
  const storedCurrency: PricingCurrency = source?.currency ?? "USD";
  const currency: PricingCurrency = values.pricing_currency ?? storedCurrency;
  const currencyChanged = currency !== storedCurrency;
  const storedRate = rateText(source?.usd_per_currency_unit);
  const declaredRate = currency === "USD" ? "1" : rateText(values.usd_per_currency_unit ?? storedRate);
  const rateChanged = currency !== "USD" && !currencyChanged && declaredRate !== storedRate;
  return { currency, currencyChanged, declaredRate, rateChanged };
};

const litellmParamsMarker = (declared: DeclaredCurrency, declaresCurrency: boolean): Section => {
  if (declaresCurrency) return marker(declared.currency, declared.declaredRate);
  if (declared.rateChanged) return { usd_per_currency_unit: declared.declaredRate };
  return {};
};

const shownPtuRate = (input: CurrencyEditInput): unknown =>
  displayedModelInfo({ [PTU_RATE_KEY]: input.storedModelInfo[PTU_RATE_KEY] ?? null }, input.source)[PTU_RATE_KEY];

const editedPrices = (input: CurrencyEditInput): { main: Section; json: Section; info: Section } => {
  const main = touchedPrices(input.values, input.isFieldTouched);
  const shownParams = displayedLitellmParams(input.storedLitellmParams, input.source);
  const shownInfo = input.modelInfoEdited
    ? displayedModelInfo(input.storedModelInfo, input.source)
    : input.storedModelInfo;
  const ptuRate = input.modelInfo[PTU_RATE_KEY] ?? null;
  const changedPtuRate = sameJson(ptuRate, shownPtuRate(input)) ? {} : { [PTU_RATE_KEY]: ptuRate };
  return {
    main,
    json: changedPrices(input.litellmParams, shownParams, new Set(Object.keys(main))),
    info: { ...changedPrices(input.modelInfo, shownInfo, new Set([PTU_RATE_KEY])), ...changedPtuRate },
  };
};

const missingRecordedInfo = (source: PricingSource | null, shownInfo: Section): string[] =>
  Object.keys(source?.model_info ?? {}).filter((key) => key !== PTU_RATE_KEY && !(key in shownInfo));

const resentEntries = (input: CurrencyEditInput, shownInfo: Section): { params: Section; info: Section } => {
  const recordedInfo = Object.keys(input.source?.model_info ?? {});
  const deploymentInfo = Object.keys(shownInfo).filter((key) => DEPLOYMENT_MODEL_INFO_PRICE_KEYS.has(key));
  const configuredInfo = [...new Set([...recordedInfo, ...deploymentInfo])];
  const ptuRate = input.modelInfo[PTU_RATE_KEY] ?? null;
  const resendsPtuRate = configuredInfo.includes(PTU_RATE_KEY) || ptuRate !== null;
  return {
    params: {
      ...pick(input.litellmParams, Object.keys(input.litellmParams).filter(isPriceKey)),
      ...shownPrices(input.values, Object.keys(input.source?.litellm_params ?? {})),
    },
    info: {
      ...pick(
        shownInfo,
        configuredInfo.filter((key) => key !== PTU_RATE_KEY),
      ),
      ...(resendsPtuRate ? { [PTU_RATE_KEY]: ptuRate } : {}),
    },
  };
};

export const currencyEdit = (input: CurrencyEditInput): CurrencyEdit => {
  const declared = declaredCurrency(input.values, input.source);
  if (input.source === null && declared.currency === "USD") return { kind: "unchanged" };
  const edited = editedPrices(input);
  const sendsPrices = [edited.main, edited.json, edited.info].some(hasEntries);
  if (!declared.currencyChanged && !declared.rateChanged && !sendsPrices) {
    const litellmParams = withoutPrices(input.litellmParams);
    return { kind: "declared", litellmParams, modelInfo: withoutPrices(input.modelInfo) };
  }
  const shownInfo = input.modelInfoEdited ? input.modelInfo : displayedModelInfo(input.storedModelInfo, input.source);
  const hidden = declared.currencyChanged ? missingRecordedInfo(input.source, shownInfo) : [];
  if (hidden.length > 0) return { kind: "refused", reason: "entries_outside_pricing_fields", keys: hidden };
  const resent = declared.currencyChanged ? resentEntries(input, shownInfo) : { params: {}, info: {} };
  const paramsPrices = { ...resent.params, ...edited.json, ...edited.main };
  const infoPrices = { ...resent.info, ...edited.info };
  const infoMarker = hasEntries(infoPrices) ? marker(declared.currency, declared.declaredRate) : {};
  return {
    kind: "declared",
    litellmParams: {
      ...withoutPrices(input.litellmParams),
      ...paramsPrices,
      ...litellmParamsMarker(declared, declared.currencyChanged || hasEntries(paramsPrices)),
    },
    modelInfo: { ...withoutPrices(input.modelInfo), ...infoPrices, ...infoMarker },
  };
};

export type ModelEditPayload =
  | { kind: "refused"; messageKey: "modelInfoView.toasts.pricing.entries_outside_pricing_fields"; fields: string }
  | { kind: "ready"; litellmParams: Section; modelInfo: unknown; refetchesAfterSave: boolean };

interface ModelEditPayloadInput {
  values: ModelEditSubmitValues;
  isFieldTouched: (field: TouchedField) => boolean;
  localModelData: { litellm_params?: unknown; model_info?: unknown } | null;
  modelData: { model_info?: unknown } | null | undefined;
  updatedLitellmParams: Section;
  updatedModelInfo: unknown;
}

export const modelEditPayload = (input: ModelEditPayloadInput): ModelEditPayload => {
  const editInput: CurrencyEditInput = {
    values: input.values,
    isFieldTouched: input.isFieldTouched,
    source: readPricingSource(input.localModelData?.model_info),
    storedLitellmParams: asRecord(input.localModelData?.litellm_params),
    storedModelInfo: asRecord(input.modelData?.model_info),
    litellmParams: input.updatedLitellmParams,
    modelInfo: asRecord(input.updatedModelInfo),
    modelInfoEdited: input.values.model_info !== undefined,
  };
  const edit = currencyEdit(editInput);
  if (edit.kind === "refused") {
    return { kind: "refused", messageKey: `modelInfoView.toasts.pricing.${edit.reason}`, fields: edit.keys.join(", ") };
  }
  if (edit.kind === "unchanged") {
    return {
      kind: "ready",
      litellmParams: input.updatedLitellmParams,
      modelInfo: input.updatedModelInfo,
      refetchesAfterSave: false,
    };
  }
  return { kind: "ready", litellmParams: edit.litellmParams, modelInfo: edit.modelInfo, refetchesAfterSave: true };
};
