import { describe, expect, it } from "vitest";
import type { PricingSource } from "@/utils/pricingCurrency";
import { currencyEdit } from "./currencyEdit";
import { displayedLitellmParams } from "./mapper";
import { buildModelEditSchema, type TouchedField } from "./schema";

const eurSource: PricingSource = {
  currency: "EUR",
  usd_per_currency_unit: "1.2",
  litellm_params: { input_cost_per_token: 0.0000018, output_cost_per_token: 0.0000075 },
  model_info: {},
  revision: "r1",
};

const storedLitellmParams = {
  model: "openai/on-prem",
  timeout: 30,
  input_cost_per_token: 0.00000216,
  output_cost_per_token: 0.000009,
  tiered_pricing: [{ range: [0, 1000], input_cost_per_token: 0.0000012 }],
};

const storedModelInfo = { id: "m1", cost_per_ptu_per_hour: 6, pricing_source: eurSource };

const submitted = (formValues: Record<string, unknown>) =>
  buildModelEditSchema(false, () => false).parse({ litellm_extra_params: "{}", ...formValues });

const touched =
  (...fields: TouchedField[]) =>
  (field: TouchedField) =>
    fields.includes(field);

const eurForm = { input_cost: "1.8", output_cost: "7.5", pricing_currency: "EUR", usd_per_currency_unit: "1.2" };

const edit = (
  formValues: Record<string, unknown>,
  fields: TouchedField[],
  overrides: Partial<Parameters<typeof currencyEdit>[0]> = {},
) => {
  const source = overrides.source === undefined ? eurSource : overrides.source;
  return currencyEdit({
    values: submitted(formValues),
    isFieldTouched: touched(...fields),
    source,
    storedLitellmParams,
    storedModelInfo,
    litellmParams: displayedLitellmParams(storedLitellmParams, source),
    modelInfo: { ...storedModelInfo, cost_per_ptu_per_hour: 5 },
    modelInfoEdited: false,
    ...overrides,
  });
};

const declared = (result: ReturnType<typeof currencyEdit>) => {
  if (result.kind !== "declared") throw new Error(`expected a declared edit, got ${result.kind}`);
  return result;
};

describe("currencyEdit", () => {
  it("sends no price and no currency when no price, currency or rate changes", () => {
    expect(edit(eurForm, [])).toEqual({
      kind: "declared",
      litellmParams: { model: "openai/on-prem", timeout: 30 },
      modelInfo: { id: "m1" },
    });
  });

  it("sends only the edited price, in the deployment's currency, and none of the prices read back", () => {
    expect(declared(edit({ ...eurForm, output_cost: "8" }, ["output_cost"]))).toEqual({
      kind: "declared",
      litellmParams: {
        model: "openai/on-prem",
        timeout: 30,
        output_cost_per_token: 0.000008,
        pricing_currency: "EUR",
        usd_per_currency_unit: 1.2,
      },
      modelInfo: { id: "m1" },
    });
  });

  it("sends a price equal to the old USD price as a price in the deployment's currency", () => {
    expect(declared(edit({ ...eurForm, input_cost: "2.16" }, ["input_cost"])).litellmParams).toMatchObject({
      input_cost_per_token: 0.00000216,
      pricing_currency: "EUR",
    });
  });

  it("sends only the new rate for a rate-only edit", () => {
    expect(declared(edit({ ...eurForm, usd_per_currency_unit: "1.5" }, ["usd_per_currency_unit"]))).toEqual({
      kind: "declared",
      litellmParams: { model: "openai/on-prem", timeout: 30, usd_per_currency_unit: 1.5 },
      modelInfo: { id: "m1" },
    });
  });

  it("sends a tier table edited in LiteLLM Params as entered in the deployment's currency", () => {
    const tiers = [{ range: [0, 1000], input_cost_per_token: 0.000002 }];

    const result = declared(
      edit(eurForm, [], {
        litellmParams: { ...displayedLitellmParams(storedLitellmParams, eurSource), tiered_pricing: tiers },
      }),
    );

    expect(result.litellmParams).toMatchObject({ tiered_pricing: tiers, pricing_currency: "EUR" });
    expect(result.litellmParams).not.toHaveProperty("input_cost_per_token");
  });

  it("sends a changed PTU hourly rate in the deployment's currency, marked in Model Info", () => {
    const result = declared(edit(eurForm, [], { modelInfo: { ...storedModelInfo, cost_per_ptu_per_hour: 7 } }));

    expect(result.modelInfo).toEqual({
      id: "m1",
      cost_per_ptu_per_hour: 7,
      pricing_currency: "EUR",
      usd_per_currency_unit: 1.2,
    });
    expect(result.litellmParams).not.toHaveProperty("pricing_currency");
  });

  it("sends every price shown again when the currency changes", () => {
    const result = declared(
      edit({ ...eurForm, pricing_currency: "HUF", usd_per_currency_unit: "0.003" }, ["pricing_currency"]),
    );

    expect(result.litellmParams).toMatchObject({
      input_cost_per_token: 0.0000018,
      output_cost_per_token: 0.0000075,
      pricing_currency: "HUF",
      usd_per_currency_unit: 0.003,
    });
  });

  it("declares USD with every price shown when a currency deployment switches to USD", () => {
    const result = declared(edit({ ...eurForm, pricing_currency: "USD" }, ["pricing_currency"]));

    expect(result.litellmParams).toMatchObject({
      input_cost_per_token: 0.0000018,
      output_cost_per_token: 0.0000075,
      pricing_currency: "USD",
    });
    expect(result.litellmParams).not.toHaveProperty("usd_per_currency_unit");
  });

  it("gives a USD deployment a currency with every price shown, entered in that currency", () => {
    const usdDeployment = { source: null, storedModelInfo: { id: "m1" }, modelInfo: { id: "m1" } };

    expect(declared(edit(eurForm, ["pricing_currency"], usdDeployment)).litellmParams).toMatchObject({
      input_cost_per_token: 0.0000018,
      output_cost_per_token: 0.0000075,
      pricing_currency: "EUR",
      usd_per_currency_unit: 1.2,
    });
  });

  it("sends a deliberately edited threshold price in Model Info as entered, marked in Model Info", () => {
    const result = declared(
      edit(eurForm, [], {
        modelInfo: { id: "m1", cost_per_ptu_per_hour: 5, input_cost_per_token_above_200k_tokens: 0.000004 },
        modelInfoEdited: true,
      }),
    );

    expect(result.modelInfo).toEqual({
      id: "m1",
      input_cost_per_token_above_200k_tokens: 0.000004,
      pricing_currency: "EUR",
      usd_per_currency_unit: 1.2,
    });
  });

  it("gives a USD deployment a currency with its tier and cache prices from LiteLLM Params as entered", () => {
    const usdParams = { ...storedLitellmParams, cache_read_input_token_cost: 0.0000005 };
    const result = declared(
      edit(eurForm, ["pricing_currency"], {
        source: null,
        storedLitellmParams: usdParams,
        litellmParams: usdParams,
        storedModelInfo: { id: "m1" },
        modelInfo: { id: "m1" },
      }),
    );

    expect(result.litellmParams).toMatchObject({
      tiered_pricing: [{ range: [0, 1000], input_cost_per_token: 0.0000012 }],
      cache_read_input_token_cost: 0.0000005,
      input_cost_per_token: 0.0000018,
      pricing_currency: "EUR",
      usd_per_currency_unit: 1.2,
    });
  });

  it("resends an entered tier table with its ranges when a currency deployment switches to USD", () => {
    const withTier: PricingSource = {
      ...eurSource,
      litellm_params: {
        ...eurSource.litellm_params,
        tiered_pricing: [{ range: [0, 1000], input_cost_per_token: 0.000001 }],
      },
    };

    const result = declared(
      edit({ ...eurForm, pricing_currency: "USD" }, ["pricing_currency"], {
        source: withTier,
        litellmParams: displayedLitellmParams(storedLitellmParams, withTier),
      }),
    );

    expect(result.litellmParams).toMatchObject({
      tiered_pricing: [{ range: [0, 1000], input_cost_per_token: 0.000001 }],
      pricing_currency: "USD",
    });
  });

  it("refuses a currency change when an entered Model Info price is missing from Model Info", () => {
    const withOffPeak: PricingSource = {
      ...eurSource,
      model_info: { off_peak_pricing: { hours_utc: "00:00-06:00", input_cost_per_token: 0.000001 } },
    };

    expect(
      edit({ ...eurForm, pricing_currency: "HUF", usd_per_currency_unit: "0.003" }, ["pricing_currency"], {
        source: withOffPeak,
        modelInfo: { id: "m1" },
        modelInfoEdited: true,
      }),
    ).toEqual({ kind: "refused", reason: "entries_outside_pricing_fields", keys: ["off_peak_pricing"] });
  });

  it("keeps today's payload for a USD deployment that stays in USD", () => {
    const usdDeployment = { source: null, storedModelInfo: { id: "m1" }, modelInfo: { id: "m1" } };

    expect(edit({ input_cost: "3" }, ["input_cost"], usdDeployment)).toEqual({ kind: "unchanged" });
  });
});
