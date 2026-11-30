import { editableModelExtraParams } from "@/utils/modelEditParams";
import { enteredPrice, pricesInSourceCurrency, readPricingSource, type PricingSource } from "@/utils/pricingCurrency";
import { utcIsoToPickerValue } from "@/utils/ptuDatetime";
import type { ModelEditFormValues, TouchedPricingField } from "./schema";

export const PRICE_KEYS: Record<TouchedPricingField, string> = {
  input_cost: "input_cost_per_token",
  output_cost: "output_cost_per_token",
  cache_read_cost: "cache_read_input_token_cost",
  cache_write_cost: "cache_creation_input_token_cost",
  cache_write_cost_1h: "cache_creation_input_token_cost_above_1hr",
};

const perMillionTokens = (...rates: (number | null | undefined)[]): number | null => {
  const rate = rates.find((candidate) => candidate != null);
  return rate == null ? null : rate * 1_000_000;
};

interface StoredSections {
  litellm_params?: Record<string, unknown>;
  model_info?: Record<string, unknown>;
}

const storedPrice = (value: unknown): number | undefined => {
  if (value === null || value === undefined) return undefined;
  return Number(value);
};

const pricePerMillion = (stored: StoredSections, source: PricingSource | null, field: TouchedPricingField) => {
  const key = PRICE_KEYS[field];
  const entered = source === null ? undefined : enteredPrice(source, key);
  if (entered != null) return Number(entered) * 1_000_000;
  const usd = perMillionTokens(storedPrice(stored.litellm_params?.[key]), storedPrice(stored.model_info?.[key]));
  return usd === null || source === null ? usd : usd / Number(source.usd_per_currency_unit);
};

export const displayedLitellmParams = (litellmParams: Record<string, unknown>, source: PricingSource | null) =>
  pricesInSourceCurrency(litellmParams, source?.litellm_params ?? {}, source);

export const displayedModelInfo = (modelInfo: Record<string, unknown>, source: PricingSource | null) =>
  Object.fromEntries(
    Object.entries(pricesInSourceCurrency(modelInfo, source?.model_info ?? {}, source)).filter(
      ([key]) => key !== "pricing_source",
    ),
  );

const ptuRate = (stored: StoredSections, source: PricingSource | null): number | string | null => {
  const rate = displayedModelInfo(
    { cost_per_ptu_per_hour: stored.model_info?.cost_per_ptu_per_hour ?? null },
    source,
  ).cost_per_ptu_per_hour;
  return typeof rate === "number" || typeof rate === "string" ? rate : null;
};

export const toModelEditFormValues = (localModelData: any, isWildcardModel: boolean): ModelEditFormValues => {
  const source = readPricingSource(localModelData.model_info);
  return {
    model_name: localModelData.model_name,
    litellm_model_name: localModelData.litellm_model_name,
    api_base: localModelData.litellm_params.api_base,
    custom_llm_provider: localModelData.litellm_params.custom_llm_provider,
    organization: localModelData.litellm_params.organization,
    tpm: localModelData.litellm_params.tpm,
    rpm: localModelData.litellm_params.rpm,
    max_retries: localModelData.litellm_params.max_retries,
    timeout: localModelData.litellm_params.timeout,
    stream_timeout: localModelData.litellm_params.stream_timeout,
    input_cost: pricePerMillion(localModelData, source, "input_cost"),
    output_cost: pricePerMillion(localModelData, source, "output_cost"),
    pricing_currency: source?.currency ?? "USD",
    usd_per_currency_unit: source?.usd_per_currency_unit ?? null,
    ptu_count: localModelData.model_info?.ptu_count ?? null,
    cost_per_ptu_per_hour: ptuRate(localModelData, source),
    ptu_effective_from: utcIsoToPickerValue(localModelData.model_info?.ptu_effective_from),
    ptu_effective_to: utcIsoToPickerValue(localModelData.model_info?.ptu_effective_to),
    cache_read_cost: pricePerMillion(localModelData, source, "cache_read_cost"),
    cache_write_cost: pricePerMillion(localModelData, source, "cache_write_cost"),
    cache_write_cost_1h: pricePerMillion(localModelData, source, "cache_write_cost_1h"),
    cache_control: localModelData.litellm_params?.cache_control_injection_points ? true : false,
    cache_control_injection_points: localModelData.litellm_params?.cache_control_injection_points || [],
    model_access_group: Array.isArray(localModelData.model_info?.access_groups)
      ? localModelData.model_info.access_groups
      : [],
    guardrails: Array.isArray(localModelData.litellm_params?.guardrails)
      ? localModelData.litellm_params.guardrails
      : [],
    vector_store_ids:
      Array.isArray(localModelData.litellm_params?.vector_store_ids) &&
      localModelData.litellm_params.vector_store_ids.length > 0
        ? localModelData.litellm_params.vector_store_ids
        : undefined,
    tags: Array.isArray(localModelData.litellm_params?.tags) ? localModelData.litellm_params.tags : [],
    // antd never mounted this field for a non-wildcard model, so the key must be absent, not null.
    ...(isWildcardModel ? { health_check_model: localModelData.model_info?.health_check_model } : {}),
    litellm_credential_name: localModelData.litellm_params?.litellm_credential_name ?? null,
    litellm_extra_params: JSON.stringify(
      displayedLitellmParams(editableModelExtraParams(localModelData.litellm_params ?? {}), source),
      null,
      2,
    ),
    team_id: localModelData.model_info?.team_id ?? undefined,
  };
};
