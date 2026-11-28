import { describe, expect, it } from "vitest";
import type { PricingSource } from "@/utils/pricingCurrency";
import { currencyEdit, locallyStoredPricing } from "./currencyEdit";
import { buildModelEditSchema, type TouchedField } from "./schema";

const eurSource: PricingSource = {
  currency: "EUR",
  usd_per_currency_unit: "1.2",
  litellm_params: { input_cost_per_token: 0.0000015, output_cost_per_token: 0.0000075, input_cost_per_second: 0.01 },
  model_info: {},
  revision: "r1",
};

const storedLitellmParams = {
  model: "gpt-4o",
  timeout: 30,
  input_cost_per_token: 0.0000018,
  output_cost_per_token: 0.000009,
  input_cost_per_second: 0.012,
  output_cost_per_second: 0.5,
};

const storedModelInfo = { id: "m1", input_cost_per_token: 0.0000018, pricing_source: eurSource };

const submitted = (formValues: Record<string, unknown>) =>
  buildModelEditSchema(false, () => false).parse({ litellm_extra_params: "{}", ...formValues });

const touched =
  (...fields: TouchedField[]) =>
  (field: TouchedField) =>
    fields.includes(field);

const todaysLitellmParams = {
  model: "gpt-4o",
  timeout: 30,
  input_cost_per_second: 0.012,
  output_cost_per_second: 0.5,
};

describe("currencyEdit", () => {
  it("leaves the payload alone when no price, currency or rate was touched", () => {
    const edit = currencyEdit({
      values: submitted({ input_cost: "1.5", pricing_currency: "EUR", usd_per_currency_unit: "1.2" }),
      isFieldTouched: touched(),
      source: eurSource,
      storedLitellmParams,
      storedModelInfo,
      litellmParams: todaysLitellmParams,
      modelInfo: storedModelInfo,
    });

    expect(edit).toEqual({ kind: "unchanged" });
  });

  it("sends every price in the deployment's currency, never its USD echo, once a price changes", () => {
    const edit = currencyEdit({
      values: submitted({ input_cost: "2", output_cost: 7.5, pricing_currency: "EUR", usd_per_currency_unit: "1.2" }),
      isFieldTouched: touched("input_cost"),
      source: eurSource,
      storedLitellmParams,
      storedModelInfo,
      litellmParams: { ...todaysLitellmParams, input_cost_per_token: 2 / 1_000_000 },
      modelInfo: storedModelInfo,
    });

    expect(edit.kind).toBe("declared");
    if (edit.kind !== "declared") return;
    expect(edit.litellmParams).toEqual({
      model: "gpt-4o",
      timeout: 30,
      input_cost_per_second: 0.01,
      input_cost_per_token: 2 / 1_000_000,
      output_cost_per_token: 0.0000075,
      cache_read_input_token_cost: 2 / 1_000_000,
      pricing_currency: "EUR",
      usd_per_currency_unit: 1.2,
    });
    expect(edit.modelInfo).toEqual({ id: "m1", pricing_source: eurSource });
  });

  it("declares a new currency on a USD deployment and drops the USD prices it would otherwise echo", () => {
    const edit = currencyEdit({
      values: submitted({ output_cost: "9", pricing_currency: "HUF", usd_per_currency_unit: "0.0027" }),
      isFieldTouched: touched("pricing_currency", "usd_per_currency_unit", "output_cost"),
      source: null,
      storedLitellmParams,
      storedModelInfo: { id: "m1", input_cost_per_token: 0.0000018 },
      litellmParams: { ...todaysLitellmParams, output_cost_per_token: 9 / 1_000_000 },
      modelInfo: { id: "m1", input_cost_per_token: 0.0000018 },
    });

    expect(edit).toMatchObject({ kind: "declared", currency: "HUF", rate: 0.0027 });
    if (edit.kind !== "declared") return;
    expect(edit.litellmParams).toEqual({
      model: "gpt-4o",
      timeout: 30,
      output_cost_per_token: 9 / 1_000_000,
      pricing_currency: "HUF",
      usd_per_currency_unit: 0.0027,
    });
    expect(edit.modelInfo).toEqual({ id: "m1" });
  });

  it("keeps the USD prices and drops the currency record when the currency is switched back to USD", () => {
    const edit = currencyEdit({
      values: submitted({ input_cost: "1.5", pricing_currency: "USD", usd_per_currency_unit: "1.2" }),
      isFieldTouched: touched("pricing_currency"),
      source: eurSource,
      storedLitellmParams,
      storedModelInfo,
      litellmParams: todaysLitellmParams,
      modelInfo: storedModelInfo,
    });

    expect(edit).toEqual({ kind: "opt_out", litellmParams: { ...todaysLitellmParams, pricing_currency: null } });
  });

  it("sends nothing new when a USD deployment's currency stays USD", () => {
    const edit = currencyEdit({
      values: submitted({ input_cost: "3", pricing_currency: "USD" }),
      isFieldTouched: touched("input_cost", "pricing_currency"),
      source: null,
      storedLitellmParams,
      storedModelInfo: { id: "m1" },
      litellmParams: todaysLitellmParams,
      modelInfo: { id: "m1" },
    });

    expect(edit).toEqual({ kind: "unchanged" });
  });
});

describe("locallyStoredPricing", () => {
  it("keeps USD prices and the entered values apart in the saved deployment", () => {
    const edit = currencyEdit({
      values: submitted({ input_cost: "2", pricing_currency: "EUR", usd_per_currency_unit: "1.5" }),
      isFieldTouched: touched("input_cost", "usd_per_currency_unit"),
      source: eurSource,
      storedLitellmParams,
      storedModelInfo,
      litellmParams: todaysLitellmParams,
      modelInfo: storedModelInfo,
    });

    const stored = locallyStoredPricing(edit, { ...storedLitellmParams, ...todaysLitellmParams }, storedModelInfo);

    expect(stored.litellmParams).not.toHaveProperty("pricing_currency");
    expect(stored.litellmParams).not.toHaveProperty("usd_per_currency_unit");
    expect(stored.litellmParams.input_cost_per_token).toBeCloseTo(0.000003, 12);
    expect(stored.litellmParams.output_cost_per_token).toBeCloseTo(0.00001125, 12);
    expect(stored.litellmParams.output_cost_per_second).toBe(0.5);
    expect(stored.modelInfo.pricing_source).toMatchObject({
      currency: "EUR",
      usd_per_currency_unit: "1.5",
      litellm_params: { input_cost_per_token: 2 / 1_000_000, output_cost_per_token: 0.0000075 },
    });
  });
});
