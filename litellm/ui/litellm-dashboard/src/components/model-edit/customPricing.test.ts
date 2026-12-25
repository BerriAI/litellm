import { describe, expect, it } from "vitest";

import {
  buildPricingPatch,
  customPricingParams,
  editedModelInfoBox,
  pricesDeletedFromModelInfoBox,
  pricesRemovedBySave,
  longContextTiers,
  newLongContextParams,
  withoutPricingOverrides,
  withoutRemovedPrices,
  type TouchedPricingField,
} from "./customPricing";
import { editableModelExtraParams } from "@/utils/modelEditParams";

const blankValues = {
  input_cost: null,
  output_cost: null,
  cache_read_cost: null,
  cache_write_cost: null,
  cache_write_cost_1h: null,
};

const touched =
  (...fields: TouchedPricingField[]) =>
  (field: TouchedPricingField) =>
    fields.includes(field);

describe("longContextTiers", () => {
  it("offers one input and output pair per threshold priced on the model, smallest first", () => {
    const model = {
      litellm_params: { model: "gpt-5.4", output_cost_per_token_above_512k_tokens: 0.00003 },
      model_info: {
        input_cost_per_token_above_272k_tokens: 0.000005,
        output_cost_per_token_above_272k_tokens: 0.0000225,
        input_cost_per_token_above_128k_tokens: null,
      },
    };

    expect(longContextTiers(model)).toEqual([
      {
        threshold: "272k",
        input: "input_cost_per_token_above_272k_tokens",
        output: "output_cost_per_token_above_272k_tokens",
      },
      {
        threshold: "512k",
        input: "input_cost_per_token_above_512k_tokens",
        output: "output_cost_per_token_above_512k_tokens",
      },
    ]);
  });

  it("offers no box for a threshold the proxy does not bill as a custom price", () => {
    const model = {
      litellm_params: { model: "kyma/qwen-3.6-plus" },
      model_info: {
        input_cost_per_token_above_256k_tokens: 0.000002,
        output_cost_per_token_above_256k_tokens: 0.000006,
      },
    };

    expect(longContextTiers(model)).toEqual([]);
  });

  it("offers nothing for a model with no long context price", () => {
    expect(longContextTiers({ litellm_params: { model: "gpt-4o" }, model_info: { input_cost_per_token: 1 } })).toEqual(
      [],
    );
  });
});

describe("customPricingParams", () => {
  it("lists the prices stored on the deployment and the overrides the proxy reports, without cost map prices", () => {
    const model = {
      litellm_params: {
        model: "gpt-5.4",
        input_cost_per_token: 0.000001,
        output_cost_per_token: null,
        input_cost_per_token_above_272k_tokens: 0.000002,
        rpm: 10,
      },
      model_info: {
        output_cost_per_token: 0.00001,
        pricing_overrides: ["input_cost_per_token", "input_cost_per_character"],
      },
    };

    expect(customPricingParams(model).sort()).toEqual([
      "input_cost_per_character",
      "input_cost_per_token",
      "input_cost_per_token_above_272k_tokens",
    ]);
  });

  it("is empty for a model that follows the cost map", () => {
    const model = {
      litellm_params: { model: "gpt-4o" },
      model_info: { input_cost_per_token: 0.0000025, pricing_overrides: [] },
    };
    expect(customPricingParams(model)).toEqual([]);
  });
});

describe("buildPricingPatch", () => {
  const stored = {
    litellm_params: {
      model: "gpt-5.4",
      input_cost_per_token: 0.000001,
      input_cost_per_token_above_272k_tokens: 0.000002,
    },
    model_info: { pricing_overrides: ["input_cost_per_token", "input_cost_per_token_above_272k_tokens"] },
  };

  it("removes every custom price and sets none when custom pricing is turned off", () => {
    const edit = {
      customPricing: false,
      values: { ...blankValues, input_cost: 0.000009 },
      isFieldTouched: touched("input_cost"),
      stored,
    };
    const patch = buildPricingPatch(edit);

    expect(patch.set).toEqual({});
    expect(patch.remove.sort()).toEqual(["input_cost_per_token", "input_cost_per_token_above_272k_tokens"]);
  });

  it("sets only the prices the user changed and leaves the rest to the cost map", () => {
    const edit = {
      customPricing: true,
      values: {
        ...blankValues,
        output_cost: 0.00002,
        cache_write_cost: 0.000004,
        long_context_costs: {
          input_cost_per_token_above_272k_tokens: 0.000006,
          output_cost_per_token_above_272k_tokens: 0.00003,
        },
      },
      isFieldTouched: touched("output_cost", "input_cost_per_token_above_272k_tokens"),
      stored,
    };
    const patch = buildPricingPatch(edit);

    expect(patch).toEqual({
      set: { output_cost_per_token: 0.00002, input_cost_per_token_above_272k_tokens: 0.000006 },
      remove: [],
    });
  });

  it("clears a blanked base price with null and removes a blanked long context price", () => {
    const edit = {
      customPricing: true,
      values: { ...blankValues, long_context_costs: { input_cost_per_token_above_272k_tokens: null } },
      isFieldTouched: touched("output_cost", "input_cost_per_token_above_272k_tokens"),
      stored,
    };
    const patch = buildPricingPatch(edit);

    expect(patch).toEqual({
      set: { output_cost_per_token: null },
      remove: ["input_cost_per_token_above_272k_tokens"],
    });
  });

  it("leaves an untouched blank cache read price unset when the input price changes", () => {
    const edit = {
      customPricing: true,
      values: { ...blankValues, input_cost: 0.000003 },
      isFieldTouched: touched("input_cost"),
      stored,
    };
    const patch = buildPricingPatch(edit);

    expect(patch).toEqual({ set: { input_cost_per_token: 0.000003 }, remove: [] });
  });

  it("keeps an untouched blank cache read price free when the input price changes to 0", () => {
    const edit = {
      customPricing: true,
      values: { ...blankValues, input_cost: 0 },
      isFieldTouched: touched("input_cost"),
      stored,
    };
    const patch = buildPricingPatch(edit);

    expect(patch).toEqual({ set: { input_cost_per_token: 0, cache_read_input_token_cost: 0 }, remove: [] });
  });

  it.each([
    ["the input price changes to 0", touched("input_cost", "cache_read_cost"), stored],
    [
      "the stored input price is already 0",
      touched("cache_read_cost"),
      { ...stored, litellm_params: { ...stored.litellm_params, input_cost_per_token: 0 } },
    ],
  ])("saves a cleared cache read price as 0 when %s", (_case, isFieldTouched, storedModel) => {
    const edit = {
      customPricing: true,
      values: { ...blankValues, input_cost: 0 },
      isFieldTouched,
      stored: storedModel,
    };
    const patch = buildPricingPatch(edit);

    expect(patch.set.cache_read_input_token_cost).toBe(0);
  });

  it("leaves a cleared cache read price unset when the input price shown as 0 was never set", () => {
    const edit = {
      customPricing: true,
      values: { ...blankValues, input_cost: 0 },
      isFieldTouched: touched("cache_read_cost"),
      stored: { litellm_params: { model: "dashscope/qwen-flash", output_cost_per_token: 0.0000005 }, model_info: {} },
    };
    const patch = buildPricingPatch(edit);

    expect(patch).toEqual({ set: { cache_read_input_token_cost: null }, remove: [] });
  });

  it("leaves the cache read price alone when a free model's other prices change", () => {
    const edit = {
      customPricing: true,
      values: { ...blankValues, input_cost: 0, output_cost: 0.000001 },
      isFieldTouched: touched("output_cost"),
      stored,
    };
    const patch = buildPricingPatch(edit);

    expect(patch).toEqual({ set: { output_cost_per_token: 0.000001 }, remove: [] });
  });

  it.each([0.00000025, 0])("saves a changed cache read price of %s next to a changed input price", (cacheRead) => {
    const edit = {
      customPricing: true,
      values: { ...blankValues, input_cost: 0.000003, cache_read_cost: cacheRead },
      isFieldTouched: touched("input_cost", "cache_read_cost"),
      stored,
    };
    const patch = buildPricingPatch(edit);

    expect(patch).toEqual({
      set: { input_cost_per_token: 0.000003, cache_read_input_token_cost: cacheRead },
      remove: [],
    });
  });

  it("does not turn an untouched cost map cache read price into an override when the input price changes", () => {
    const edit = {
      customPricing: true,
      values: { ...blankValues, input_cost: 0.000009, cache_read_cost: 0.00000025 },
      isFieldTouched: touched("input_cost"),
      stored,
    };
    const patch = buildPricingPatch(edit);

    expect(patch.set).toEqual({ input_cost_per_token: 0.000009 });
  });
});

describe("withoutPricingOverrides", () => {
  it("drops the removed prices and their override markers and keeps everything else", () => {
    const modelInfo = {
      id: "abc",
      input_cost_per_token: 0.000001,
      output_cost_per_token: 0.00001,
      pricing_overrides: ["input_cost_per_token", "output_cost_per_token"],
    };

    expect(withoutPricingOverrides(modelInfo, ["input_cost_per_token"])).toEqual({
      id: "abc",
      output_cost_per_token: 0.00001,
      pricing_overrides: ["output_cost_per_token"],
    });
  });
});

describe("long context prices and the LiteLLM Params JSON", () => {
  const params = { input_cost_per_token_above_200k_tokens: 0.000004, input_cost_per_character: 0.1, rpm_limit: 5 };

  it("keeps the prices that have their own box out of the JSON", () => {
    expect(editableModelExtraParams(params)).toEqual({ input_cost_per_character: 0.1, rpm_limit: 5 });
  });

  it("still saves a long context price typed into the JSON for a threshold the form has no box for", () => {
    expect(newLongContextParams(params, { input_cost_per_token_above_272k_tokens: 1 })).toEqual({
      input_cost_per_token_above_200k_tokens: 0.000004,
    });
    expect(newLongContextParams(params, { input_cost_per_token_above_200k_tokens: 4 })).toEqual({});
  });
});

describe("withoutRemovedPrices", () => {
  it("drops removed prices without changing the params it was given", () => {
    const params = { model: "gpt-4o-mini", output_cost_per_token: 0.000026 };

    expect(withoutRemovedPrices(params, ["output_cost_per_token"])).toEqual({ model: "gpt-4o-mini" });
    expect(params).toEqual({ model: "gpt-4o-mini", output_cost_per_token: 0.000026 });
  });
});

describe("editedModelInfoBox", () => {
  const box = {
    key: "gpt-5.4",
    pricing_overrides: ["input_cost_per_token"],
    input_cost_per_token: 0.000009,
    output_cost_per_token: 0.000026,
    mode: "chat",
  };

  it("drops the two keys that would make the proxy discard an edited price", () => {
    expect(editedModelInfoBox(box, [], undefined)).toEqual({
      input_cost_per_token: 0.000009,
      output_cost_per_token: 0.000026,
      mode: "chat",
    });
  });

  it("does not send back a price the same save removes", () => {
    expect(editedModelInfoBox(box, ["input_cost_per_token"], undefined)).toEqual({
      output_cost_per_token: 0.000026,
      mode: "chat",
    });
  });
  it("does not send back a rate the operator left as /model/info showed it", () => {
    const shown = { ...box, output_cost_per_token: 0.00001, output_cost_per_token_batches: 0.000005 };

    expect(editedModelInfoBox({ ...box, output_cost_per_token_batches: 0.000005 }, [], shown)).toEqual({
      output_cost_per_token: 0.000026,
      mode: "chat",
    });
  });
});

describe("pricesDeletedFromModelInfoBox", () => {
  const stored = {
    litellm_params: { output_cost_per_token: 0.000026 },
    model_info: { output_cost_per_token: 0.000026, pricing_overrides: ["output_cost_per_token"] },
  };

  it("reports nothing for a stored price the Model Info box never showed", () => {
    const unbilled = { ...stored, model_info: { output_cost_per_token: null } };

    expect(pricesDeletedFromModelInfoBox(unbilled, { mode: "chat", output_cost_per_token: null })).toEqual([]);
  });

  it("reports a custom price the operator deleted from the Model Info box", () => {
    expect(pricesDeletedFromModelInfoBox(stored, { mode: "chat", input_cost_per_token: 0.00000015 })).toEqual([
      "output_cost_per_token",
    ]);
  });

  it("reports nothing while the custom price is still in the box", () => {
    expect(pricesDeletedFromModelInfoBox(stored, { mode: "chat", output_cost_per_token: 0.00003 })).toEqual([]);
  });

  it("reports nothing for a cost map price deleted from the box", () => {
    expect(pricesDeletedFromModelInfoBox({ litellm_params: {}, model_info: {} }, { mode: "chat" })).toEqual([]);
  });
});

describe("pricesRemovedBySave", () => {
  const stored = {
    litellm_params: { output_cost_per_token: 0.000026 },
    model_info: { output_cost_per_token: 0.000026, pricing_overrides: ["output_cost_per_token"] },
  };

  it("keeps a price the pricing boxes set in the same save, even when it was deleted from the Model Info box", () => {
    expect(
      pricesRemovedBySave(stored, { mode: "chat" }, { set: { output_cost_per_token: 0.00004 }, remove: [] }),
    ).toEqual([]);
  });

  it("removes a price deleted from the Model Info box alongside the ones the pricing boxes clear", () => {
    expect(
      pricesRemovedBySave(stored, { mode: "chat" }, { set: {}, remove: ["input_cost_per_token_above_200k_tokens"] }),
    ).toEqual(["input_cost_per_token_above_200k_tokens", "output_cost_per_token"]);
  });
});
