export const BASE_PRICING_PARAMS = {
  input_cost: "input_cost_per_token",
  output_cost: "output_cost_per_token",
  cache_read_cost: "cache_read_input_token_cost",
  cache_write_cost: "cache_creation_input_token_cost",
  cache_write_cost_1h: "cache_creation_input_token_cost_above_1hr",
} as const;

export type BasePricingField = keyof typeof BASE_PRICING_PARAMS;
export type LongContextPricingParam = `${"input" | "output"}_cost_per_token_above_${string}_tokens`;
export type TouchedPricingField = BasePricingField | LongContextPricingParam;

type Params = Readonly<Record<string, unknown>>;

interface PricedModel {
  litellm_params?: Params | null;
  model_info?: (Params & { pricing_overrides?: readonly string[] }) | null;
}

// Only the thresholds the proxy bills as a deployment's custom price (CustomPricingLiteLLMParams); a box for any other would save a rate that never bills.
const LONG_CONTEXT_PARAM = /^(input|output)_cost_per_token_above_(100|128|200|272|512)k_tokens$/;

export const isLongContextPricingParam = (key: string): key is LongContextPricingParam => LONG_CONTEXT_PARAM.test(key);

export const isFormPricingParam = (key: string): boolean =>
  isLongContextPricingParam(key) || Object.values<string>(BASE_PRICING_PARAMS).includes(key);

export interface LongContextTier {
  threshold: string;
  input: LongContextPricingParam;
  output: LongContextPricingParam;
}

export const longContextTiers = (model: PricedModel): LongContextTier[] => {
  const thresholds = [model.litellm_params, model.model_info]
    .flatMap((source) => Object.entries(source ?? {}))
    .flatMap(([key, value]) => {
      const match = value == null ? null : LONG_CONTEXT_PARAM.exec(key);
      return match ? [Number(match[2])] : [];
    });
  return [...new Set(thresholds)]
    .sort((a, b) => a - b)
    .map((threshold) => ({
      threshold: `${threshold}k`,
      input: `input_cost_per_token_above_${threshold}k_tokens`,
      output: `output_cost_per_token_above_${threshold}k_tokens`,
    }));
};

export const customPricingParams = (model: PricedModel): string[] => [
  ...new Set([
    ...Object.entries(model.litellm_params ?? {})
      .filter(([key, value]) => value != null && isFormPricingParam(key))
      .map(([key]) => key),
    ...(model.model_info?.pricing_overrides ?? []),
  ]),
];

interface PricingPatchInput {
  customPricing: boolean;
  values: Readonly<Record<BasePricingField, number | null>> & {
    long_context_costs?: Readonly<Record<string, number | null>>;
  };
  isFieldTouched: (field: TouchedPricingField) => boolean;
  stored: PricedModel;
}

export interface PricingPatch {
  set: Record<string, number | null>;
  remove: string[];
}

export const buildPricingPatch = ({
  customPricing,
  values,
  isFieldTouched,
  stored,
}: PricingPatchInput): PricingPatch => {
  if (!customPricing) {
    return { set: {}, remove: customPricingParams(stored) };
  }

  const baseEntries = (Object.keys(BASE_PRICING_PARAMS) as BasePricingField[])
    .filter((field) => isFieldTouched(field))
    .map((field): [string, number | null] => [BASE_PRICING_PARAMS[field], values[field]]);
  const cacheReadFollowsFreeInput =
    values.input_cost === 0 &&
    values.cache_read_cost === null &&
    (isFieldTouched("input_cost") ||
      (isFieldTouched("cache_read_cost") && stored.litellm_params?.input_cost_per_token === 0));
  const longContextEntries = Object.entries(values.long_context_costs ?? {}).filter(
    ([param]) => isLongContextPricingParam(param) && isFieldTouched(param),
  );

  return {
    set: {
      ...Object.fromEntries(baseEntries),
      ...(cacheReadFollowsFreeInput && { cache_read_input_token_cost: 0 }),
      ...Object.fromEntries(longContextEntries.filter(([, rate]) => rate !== null)),
    },
    remove: longContextEntries.filter(([, rate]) => rate === null).map(([param]) => param),
  };
};

export const withoutPricingOverrides = (
  modelInfo: Readonly<Record<string, unknown>>,
  removed: readonly string[],
): Record<string, unknown> => ({
  ...Object.fromEntries(Object.entries(modelInfo).filter(([key]) => !removed.includes(key))),
  ...(Array.isArray(modelInfo.pricing_overrides) && {
    pricing_overrides: modelInfo.pricing_overrides.filter((field) => !removed.includes(field)),
  }),
});

/**
 * A custom price the Model Info box showed and the operator deleted there. `/model/info` lists a stored
 * price that does not bill as null, so one the box never showed is not a deletion.
 */
export const pricesDeletedFromModelInfoBox = (
  stored: PricedModel,
  modelInfoBox: Readonly<Record<string, unknown>>,
): string[] =>
  customPricingParams(stored).filter((param) => stored.model_info?.[param] != null && modelInfoBox[param] == null);

export const pricesRemovedBySave = (
  stored: PricedModel,
  modelInfoBox: Readonly<Record<string, unknown>> | undefined,
  patch: PricingPatch,
): string[] => [
  ...new Set([
    ...patch.remove,
    ...(modelInfoBox
      ? pricesDeletedFromModelInfoBox(stored, modelInfoBox).filter((param) => !(param in patch.set))
      : []),
  ]),
];

export const withoutRemovedPrices = (
  litellmParams: Readonly<Record<string, unknown>>,
  removedPrices: readonly string[],
): Record<string, unknown> =>
  Object.fromEntries(Object.entries(litellmParams).filter(([key]) => !removedPrices.includes(key)));

const MODEL_INFO_RESPONSE_ONLY_KEYS: ReadonlySet<string> = new Set(["key", "pricing_overrides"]);

/**
 * The proxy reads a model_info carrying `key` or `pricing_overrides` as a `/model/info` response sent back
 * and stores none of its prices. A Model Info box the operator edited is not that, so those two keys are
 * dropped, along with any price the same save removes or sets on litellm_params. A rate the operator left as `/model/info` showed
 * it is dropped too: the proxy merges model_info, and a derived rate sent back would be stored as a custom price.
 */
export const editedModelInfoBox = (
  modelInfo: Readonly<Record<string, unknown>>,
  removed: readonly string[],
  shown: Readonly<Record<string, unknown>> | null | undefined,
): Record<string, unknown> =>
  Object.fromEntries(
    Object.entries(modelInfo).filter(
      ([key, value]) =>
        !MODEL_INFO_RESPONSE_ONLY_KEYS.has(key) &&
        !removed.includes(key) &&
        !(key.includes("cost") && JSON.stringify(value) === JSON.stringify(shown?.[key])),
    ),
  );

/** What a save does with the Model Info box: the prices it removes and the model_info it sends, if the box was edited. */
export const modelInfoBoxSave = (
  stored: PricedModel,
  modelInfoBox: Readonly<Record<string, unknown>> | undefined,
  patch: PricingPatch,
): { removedPrices: string[]; modelInfo: Record<string, unknown> | undefined } => {
  const removedPrices = pricesRemovedBySave(stored, modelInfoBox, patch);
  return {
    removedPrices,
    modelInfo:
      modelInfoBox &&
      editedModelInfoBox(modelInfoBox, [...removedPrices, ...Object.keys(patch.set)], stored.model_info),
  };
};

export const newLongContextParams = (
  extraParams: Params,
  formCosts: Readonly<Record<string, unknown>> | undefined,
): Record<string, unknown> =>
  Object.fromEntries(
    Object.entries(extraParams).filter(([key]) => isLongContextPricingParam(key) && !(key in (formCosts ?? {}))),
  );
