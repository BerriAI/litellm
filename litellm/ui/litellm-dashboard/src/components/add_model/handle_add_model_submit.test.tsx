import { describe, expect, it, vi } from "vitest";
import { prepareModelAddRequest } from "./handle_add_model_submit";

vi.mock("../networking", () => ({
  modelCreateCall: vi.fn(),
}));

describe("prepareModelAddRequest", () => {
  it("returns deployment data for the most basic form", async () => {
    const formValues = {
      model_mappings: [
        {
          public_name: "Public Model",
          litellm_model: "litellm/public",
        },
      ],
      model_name: "custom-model-name",
      base_model: "gpt-4",
      team_id: "team-123",
      model_access_group: ["group-1"],
      input_cost_per_token: "2000000",
      output_cost_per_token: "1000000",
    };

    const deployments = await prepareModelAddRequest({ ...formValues }, "token", null);

    expect(deployments).toHaveLength(1);
    const [deployment] = deployments!;
    expect(deployment.modelName).toBe("Public Model");
    expect(deployment.litellmParamsObj.model).toBe("custom-model-name");
    expect(deployment.litellmParamsObj.input_cost_per_token).toBe(2);
    expect(deployment.litellmParamsObj.output_cost_per_token).toBe(1);
    expect(deployment.modelInfoObj.base_model).toBe("gpt-4");
    expect(deployment.modelInfoObj.access_groups).toEqual(["group-1"]);
    expect(deployment.modelInfoObj.team_id).toBe("team-123");
  });

  it("converts both cache write tiers from per-million to per-token", async () => {
    const formValues = {
      model_mappings: [{ public_name: "claude-sonnet", litellm_model: "anthropic/claude-sonnet-4-6" }],
      model_name: "anthropic/claude-sonnet-4-6",
      custom_pricing: true,
      input_cost_per_token: "3",
      output_cost_per_token: "15",
      cache_creation_input_token_cost: "3.75",
      cache_creation_input_token_cost_above_1hr: "6",
    };

    const [deployment] = (await prepareModelAddRequest({ ...formValues }, "token", null))!;

    expect(deployment.litellmParamsObj.cache_creation_input_token_cost).toBeCloseTo(0.00000375, 12);
    expect(deployment.litellmParamsObj.cache_creation_input_token_cost_above_1hr).toBeCloseTo(0.000006, 12);
  });

  it("converts the pricing once when several models are added together", async () => {
    const formValues = {
      model_mappings: [
        { public_name: "claude-sonnet", litellm_model: "anthropic/claude-sonnet-4-6" },
        { public_name: "claude-opus", litellm_model: "anthropic/claude-opus-4-2" },
      ],
      model_name: "anthropic/claude-sonnet-4-6",
      custom_pricing: true,
      input_cost_per_token: "3",
      cache_creation_input_token_cost: "3.75",
      cache_creation_input_token_cost_above_1hr: "6",
    };

    const deployments = (await prepareModelAddRequest({ ...formValues }, "token", null))!;

    expect(deployments).toHaveLength(2);
    for (const deployment of deployments) {
      expect(deployment.litellmParamsObj.input_cost_per_token).toBeCloseTo(0.000003, 12);
      expect(deployment.litellmParamsObj.cache_creation_input_token_cost).toBeCloseTo(0.00000375, 12);
      expect(deployment.litellmParamsObj.cache_creation_input_token_cost_above_1hr).toBeCloseTo(0.000006, 12);
    }
  });

  describe("pricing currency", () => {
    const pricedForm = {
      model_mappings: [{ public_name: "claude-sonnet", litellm_model: "anthropic/claude-sonnet-4-6" }],
      model_name: "anthropic/claude-sonnet-4-6",
      custom_pricing: true,
      input_cost_per_token: "1.8",
      output_cost_per_token: "9",
    };

    it("sends EUR prices per token with the currency and its USD rate", async () => {
      const [deployment] = (await prepareModelAddRequest(
        { ...pricedForm, pricing_currency: "EUR", usd_per_currency_unit: "1.2" },
        "token",
        null,
      ))!;

      expect(deployment.litellmParamsObj.pricing_currency).toBe("EUR");
      expect(deployment.litellmParamsObj.usd_per_currency_unit).toBe("1.2");
      expect(deployment.litellmParamsObj.input_cost_per_token).toBeCloseTo(0.0000018, 12);
      expect(deployment.litellmParamsObj.output_cost_per_token).toBeCloseTo(0.000009, 12);
      expect(deployment.litellmParamsObj.cache_read_input_token_cost).toBeCloseTo(0.0000018, 12);
    });

    it("sends a rate with more significant digits than a JS number holds exactly as entered", async () => {
      const preciseForm = { ...pricedForm, pricing_currency: "EUR", usd_per_currency_unit: " 1.23456789012345678901 " };

      const [deployment] = (await prepareModelAddRequest(preciseForm, "token", null))!;

      expect(deployment.litellmParamsObj.usd_per_currency_unit).toBe("1.23456789012345678901");
    });

    it("keeps a USD deployment's payload free of currency fields", async () => {
      const [usd] = (await prepareModelAddRequest(
        { ...pricedForm, pricing_currency: "USD", usd_per_currency_unit: "1.2" },
        "token",
        null,
      ))!;
      const [legacy] = (await prepareModelAddRequest({ ...pricedForm }, "token", null))!;

      expect(usd.litellmParamsObj).toEqual(legacy.litellmParamsObj);
      expect(usd.litellmParamsObj).not.toHaveProperty("pricing_currency");
      expect(usd.litellmParamsObj).not.toHaveProperty("usd_per_currency_unit");
    });

    it("sends no currency when custom pricing is switched off", async () => {
      const unpricedForm = {
        ...pricedForm,
        custom_pricing: false,
        pricing_currency: "EUR",
        usd_per_currency_unit: "1.2",
      };
      const [deployment] = (await prepareModelAddRequest(unpricedForm, "token", null))!;

      expect(deployment.litellmParamsObj).not.toHaveProperty("pricing_currency");
      expect(deployment.litellmParamsObj).not.toHaveProperty("usd_per_currency_unit");
    });
  });

  it("leaves the 1 hour cache write tier unset when its field is blank", async () => {
    const formValues = {
      model_mappings: [{ public_name: "claude-sonnet", litellm_model: "anthropic/claude-sonnet-4-6" }],
      model_name: "anthropic/claude-sonnet-4-6",
      custom_pricing: true,
      cache_creation_input_token_cost: "3.75",
      cache_creation_input_token_cost_above_1hr: "",
    };

    const [deployment] = (await prepareModelAddRequest({ ...formValues }, "token", null))!;

    expect(deployment.litellmParamsObj).not.toHaveProperty("cache_creation_input_token_cost_above_1hr");
    expect(deployment.litellmParamsObj.cache_creation_input_token_cost).toBeCloseTo(0.00000375, 12);
  });

  it("uses a lowercase fallback for unrecognized custom providers", async () => {
    const fallbackValues = {
      model_mappings: [
        {
          public_name: "Petals Model",
          litellm_model: "petals/model",
        },
      ],
      model_name: "petals/model",
      custom_llm_provider: "Petals",
    };

    const deployments = await prepareModelAddRequest({ ...fallbackValues }, "token", null);

    expect(deployments).toHaveLength(1);
    const [deployment] = deployments!;
    expect(deployment.litellmParamsObj.custom_llm_provider).toBe("petals");
  });

  it("sends the backend's own slug for a provider whose key is spelled differently in provider_map", async () => {
    const formValues = {
      model_mappings: [{ public_name: "Composer", litellm_model: "cursor/composer-1" }],
      model_name: "cursor/composer-1",
      custom_llm_provider: "CURSOR",
    };

    const deployments = await prepareModelAddRequest({ ...formValues }, "token", null);

    expect(deployments![0].litellmParamsObj.custom_llm_provider).toBe("cursor");
  });

  it("builds the wildcard model from the backend slug, not the raw dropdown key", async () => {
    const formValues = {
      model: ["all-wildcard"],
      custom_llm_provider: "CURSOR",
    };

    const deployments = await prepareModelAddRequest({ ...formValues }, "token", null);

    expect(deployments).toHaveLength(1);
    const [deployment] = deployments!;
    expect(deployment.modelName).toBe("cursor/*");
    expect(deployment.litellmParamsObj.model).toBe("cursor/*");
  });

  it("ignores litellm_credential_name inside LiteLLM Params JSON", async () => {
    const formValues = {
      model_mappings: [
        {
          public_name: "Public Model",
          litellm_model: "litellm/public",
        },
      ],
      model_name: "custom-model-name",
      litellm_credential_name: "selected-credential",
      litellm_extra_params: JSON.stringify({
        litellm_credential_name: "from-json",
        timeout: 5,
      }),
    };

    const deployments = await prepareModelAddRequest({ ...formValues }, "token", null);

    expect(deployments).toHaveLength(1);
    const [deployment] = deployments!;
    expect(deployment.litellmParamsObj.litellm_credential_name).toBe("selected-credential");
    expect(deployment.litellmParamsObj.timeout).toBe(5);
  });

  it("keeps litellm_credential_name from LiteLLM Params JSON when no credential is selected", async () => {
    const formValues = {
      model_mappings: [
        {
          public_name: "Public Model",
          litellm_model: "litellm/public",
        },
      ],
      model_name: "custom-model-name",
      litellm_extra_params: JSON.stringify({
        litellm_credential_name: "from-json",
        timeout: 5,
      }),
      litellm_credential_name: null,
    };

    const deployments = await prepareModelAddRequest({ ...formValues }, "token", null);

    expect(deployments).toHaveLength(1);
    const [deployment] = deployments!;
    expect(deployment.litellmParamsObj.litellm_credential_name).toBe("from-json");
    expect(deployment.litellmParamsObj.timeout).toBe(5);
  });

  it("saves the selected mode under model_info", async () => {
    const formValues = {
      model_mappings: [{ public_name: "Jev", litellm_model: "typesafe/jev-latest" }],
      mode: "evaluation",
    };

    const deployments = await prepareModelAddRequest({ ...formValues }, "token", null);

    expect(deployments).toHaveLength(1);
    const [deployment] = deployments!;
    expect(deployment.modelInfoObj.mode).toBe("evaluation");
    expect(deployment.litellmParamsObj).not.toHaveProperty("mode");
  });

  it.each([
    ["OpenAI", "openai/*"],
    ["Azure_AI_Studio", "azure_ai/*"],
    ["Petals", "petals/*"],
  ])("composes wildcard names for the all-model selection", async (custom_llm_provider, wildcardModel) => {
    const formValues = {
      model_mappings: [],
      model: "all-wildcard",
      custom_llm_provider,
    };

    const deployments = await prepareModelAddRequest({ ...formValues }, "token", null);

    expect(deployments).toHaveLength(1);
    const [deployment] = deployments!;
    expect(deployment.modelName).toBe(wildcardModel);
    expect(deployment.litellmParamsObj.model).toBe(wildcardModel);
  });
});
