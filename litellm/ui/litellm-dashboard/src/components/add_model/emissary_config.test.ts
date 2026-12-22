import { describe, expect, it } from "vitest";
import { BETA_ROUTER_MODEL, CODING_ROUTER_MODEL } from "../../../tests/mocks/emissaryRouterModels";
import {
  applyEmissaryPreset,
  chooseEmissaryRouterModel,
  emissaryConfigSchema,
  emissaryConnectionError,
  emissaryModelGroups,
  emissaryRouterModelsRequest,
  emissaryRouterPayload,
  emissarySaveError,
  emptyEmissaryConfig,
  parseEmissaryRouterModels,
  routeEmissaryLabel,
  type EmissaryConfig,
} from "./emissary_config";

const [CODING] = parseEmissaryRouterModels([CODING_ROUTER_MODEL]);

const CONFIG: EmissaryConfig = {
  ...emptyEmissaryConfig(),
  router_model: CODING_ROUTER_MODEL.id,
  models: [
    { label: "claude-opus-5.5", model_group: "claude-opus", effort_routing: true },
    { label: "claude-haiku-5.5", model_group: "claude-haiku", effort_routing: false },
  ],
  default: "claude-opus-5.5",
  confidence: 0.7,
};

const issues = (config: unknown) => {
  const parsed = emissaryConfigSchema.safeParse(config);
  return parsed.success ? [] : parsed.error.issues.map((issue) => issue.message);
};

describe("Emissary configuration schema", () => {
  it("accepts a valid router and fills the backend defaults", () => {
    const parsed = emissaryConfigSchema.parse({
      router_model: CONFIG.router_model,
      models: [{ label: "claude-opus-5.5", model_group: "claude-opus" }],
      default: "claude-opus-5.5",
    });
    const withDefaults = {
      router_model: CONFIG.router_model,
      models: [{ label: "claude-opus-5.5", model_group: "claude-opus", effort_routing: false }],
      default: "claude-opus-5.5",
      is_zdr: true,
      timeout_ms: 3000,
      circuit_breaker_enabled: true,
      circuit_breaker_cooldown_seconds: 30,
    };
    expect(parsed).toEqual(withDefaults);
    expect(parsed).not.toHaveProperty("confidence");
  });

  it.each([
    ["no router model", { router_model: " " }, "Select a router model"],
    ["no routed model", { models: [], default: "" }, "Map at least one Emissary model to a model group"],
    [
      "a routed model without a group",
      { models: [{ label: "claude-opus-5.5", model_group: "" }] },
      "Select a model group for every routed Emissary model",
    ],
    [
      "a duplicate label",
      {
        models: [
          { label: "claude-opus-5.5", model_group: "claude-opus" },
          { label: "claude-opus-5.5", model_group: "claude-haiku" },
        ],
      },
      "Each Emissary model can be mapped only once",
    ],
    [
      "a duplicate group",
      {
        models: [
          { label: "claude-opus-5.5", model_group: "claude-opus" },
          { label: "claude-haiku-5.5", model_group: "claude-opus" },
        ],
      },
      "Each model group can serve only one Emissary model",
    ],
    [
      "an auto-router group",
      { models: [{ label: "claude-opus-5.5", model_group: "auto_router/other" }] },
      "Select a concrete model group, not an auto router",
    ],
    ["a default that is not routed", { default: "claude-sonnet-5.5" }, "Select a default among the routed models"],
    ["a confidence above 1", { confidence: 1.2 }, "Confidence must be between 0 and 1"],
    ["a confidence below 0", { confidence: -0.1 }, "Confidence must be between 0 and 1"],
    ["a zero timeout", { timeout_ms: 0 }, "Timeout must be a whole number of at least 1 ms"],
    ["a fractional timeout", { timeout_ms: 1.5 }, "Timeout must be a whole number of at least 1 ms"],
    ["a zero cooldown", { circuit_breaker_cooldown_seconds: 0 }, "Cooldown must be greater than 0 seconds"],
  ])("rejects %s", (_case, change, message) => {
    expect(issues({ ...CONFIG, ...change })).toContain(message);
  });

  it("rejects settings the backend does not know", () => {
    expect(emissaryConfigSchema.safeParse({ ...CONFIG, provider: "anthropic" }).success).toBe(false);
    expect(
      emissaryConfigSchema.safeParse({
        ...CONFIG,
        models: [{ label: "claude-opus-5.5", model_group: "claude-opus", enabled: true }],
      }).success,
    ).toBe(false);
  });
});

describe("Emissary save checks", () => {
  it("needs a name, a valid config and a router that does not route to itself", () => {
    expect(emissarySaveError("emissary-coding", CONFIG)).toBeNull();
    expect(emissarySaveError("  ", CONFIG)).toBe("Enter a router name");
    expect(emissarySaveError("emissary-coding", { ...CONFIG, router_model: "" })).toBe("Select a router model");
    expect(emissarySaveError(" claude-opus ", CONFIG)).toBe("The router cannot route to itself");
  });

  it("requires a key with a custom API base, so the proxy never sends its own key there", () => {
    const keyRequired = "Enter an Emissary key to use a custom API base";
    expect(emissaryConnectionError({ apiKey: "", apiBase: "" })).toBeNull();
    expect(emissaryConnectionError({ apiKey: "", apiBase: "https://emissary.internal" })).toBe(keyRequired);
    expect(emissaryConnectionError({ apiKey: "k", apiBase: "https://emissary.internal" })).toBeNull();
    expect(
      emissaryConnectionError({ apiKey: "", apiBase: "https://emissary.internal" }, "https://emissary.internal"),
    ).toBeNull();
    expect(
      emissaryConnectionError({ apiKey: "", apiBase: "https://other.internal" }, "https://emissary.internal"),
    ).toBe(keyRequired);
  });

  it("refuses a blank API base when editing a router with a stored one, since the PATCH cannot clear it", () => {
    const baseRequired = "Enter an API base URL. The stored one can't be cleared here.";
    expect(emissaryConnectionError({ apiKey: "k", apiBase: " " }, "https://emissary.internal")).toBe(baseRequired);
    expect(emissaryConnectionError({ apiKey: "", apiBase: "" }, "https://emissary.internal")).toBe(baseRequired);
    expect(
      emissaryConnectionError({ apiKey: "k", apiBase: "https://api.withemissary.com" }, "https://emissary.internal"),
    ).toBeNull();
    expect(emissaryConnectionError({ apiKey: "k", apiBase: "" }, null)).toBeNull();
  });
});

describe("Emissary router payload", () => {
  it("leaves a blank key and base out, so an edit keeps the stored ones", () => {
    const payload = emissaryRouterPayload(" r ", CONFIG, { apiKey: "", apiBase: " " });
    expect(payload.model_name).toBe("r");
    expect(payload.litellm_params.model).toBe("auto_router/emissary");
    expect(payload.litellm_params).not.toHaveProperty("api_key");
    expect(payload.litellm_params).not.toHaveProperty("api_base");
    expect(payload.litellm_params.emissary_router_config).toEqual(emissaryConfigSchema.parse(CONFIG));
  });

  it("sends a typed key and base", () => {
    const payload = emissaryRouterPayload("r", CONFIG, { apiKey: "k", apiBase: "https://emissary.internal" });
    expect(payload.litellm_params).toMatchObject({ api_key: "k", api_base: "https://emissary.internal" });
  });
});

describe("Emissary router models request", () => {
  it("sends only what the admin typed when adding a router", () => {
    expect(emissaryRouterModelsRequest({ apiKey: "", apiBase: "" })).toEqual({});
    expect(emissaryRouterModelsRequest({ apiKey: "k", apiBase: "https://emissary.internal" })).toEqual({
      api_key: "k",
      api_base: "https://emissary.internal",
    });
  });

  it("uses the stored connection when an edit leaves the key blank", () => {
    const saved = { modelId: "emissary-1", apiBase: "https://emissary.internal" };
    expect(emissaryRouterModelsRequest({ apiKey: "", apiBase: "https://emissary.internal" }, saved)).toEqual({
      model_id: "emissary-1",
    });
    expect(emissaryRouterModelsRequest({ apiKey: "k", apiBase: "https://emissary.internal" }, saved)).toEqual({
      api_key: "k",
      api_base: "https://emissary.internal",
    });
  });
});

describe("Emissary router models", () => {
  it("skips entries that do not parse and fills what a release may omit", () => {
    const parsed = parseEmissaryRouterModels([
      { id: "broken" },
      "not a router model",
      { ...CODING_ROUTER_MODEL, models: [{ name: "claude-opus-5.5" }, { providers: {} }] },
    ]);
    expect(parsed).toHaveLength(1);
    expect(parsed[0].models).toEqual([{ name: "claude-opus-5.5", efforts: [] }]);
    expect(parsed[0].recommended.presets.map((preset) => preset.name)).toEqual(["Balanced", "Savings"]);
  });

  it("reads the release stage and status for its badges", () => {
    const [beta] = parseEmissaryRouterModels([BETA_ROUTER_MODEL]);
    expect(beta).toMatchObject({ stage: "beta", status: "deprecated", display_name: "General Router v0" });
  });

  it("offers concrete model groups other than the router itself", () => {
    expect(emissaryModelGroups(["claude-opus", "auto_router/other", "emissary-coding"], "emissary-coding")).toEqual([
      "claude-opus",
    ]);
  });
});

describe("Emissary presets and mapping", () => {
  const suggestions = { "claude-sonnet-5.5": "sonnet-prod", "claude-haiku-5.5": "haiku-suggested" };

  it("applies a preset's models, default, confidence and efforts and keeps the admin's groups", () => {
    const applied = applyEmissaryPreset(CONFIG, CODING, "Savings", suggestions);
    expect(applied.models).toEqual([
      { label: "claude-sonnet-5.5", model_group: "sonnet-prod", effort_routing: false },
      { label: "claude-haiku-5.5", model_group: "claude-haiku", effort_routing: false },
    ]);
    expect(applied).toMatchObject({ default: "claude-sonnet-5.5", confidence: 0.6 });
    const balanced = applyEmissaryPreset(applied, CODING, "Balanced");
    expect(balanced.models).toEqual([
      { label: "claude-opus-5.5", model_group: "", effort_routing: true },
      { label: "claude-sonnet-5.5", model_group: "sonnet-prod", effort_routing: true },
    ]);
    expect(applyEmissaryPreset(CONFIG, CODING, "Unknown")).toBe(CONFIG);
  });

  it("starts a newly chosen router model on its first preset with suggested groups", () => {
    const chosen = chooseEmissaryRouterModel(emptyEmissaryConfig(), CODING, suggestions);
    expect(chosen).toMatchObject({ router_model: CODING_ROUTER_MODEL.id, default: "claude-opus-5.5", confidence: 0.7 });
    expect(chosen.models.map((mapping) => [mapping.label, mapping.model_group])).toEqual([
      ["claude-opus-5.5", ""],
      ["claude-sonnet-5.5", "sonnet-prod"],
    ]);
  });

  it("routes every suggested label of a router model without presets", () => {
    const [beta] = parseEmissaryRouterModels([BETA_ROUTER_MODEL]);
    const chosen = chooseEmissaryRouterModel(CONFIG, beta, suggestions);
    expect(chosen).toMatchObject({ router_model: BETA_ROUTER_MODEL.id, confidence: 0.5 });
    expect(chosen.models.map((mapping) => [mapping.label, mapping.model_group])).toEqual([
      ["claude-opus-5.5", "claude-opus"],
      ["claude-haiku-5.5", "claude-haiku"],
      ["claude-sonnet-5.5", "sonnet-prod"],
    ]);
  });

  it("routes, re-routes and un-routes one label", () => {
    const routed = routeEmissaryLabel(CONFIG, "claude-sonnet-5.5", "sonnet-prod");
    expect(routed.models.at(-1)).toEqual({
      label: "claude-sonnet-5.5",
      model_group: "sonnet-prod",
      effort_routing: false,
    });
    const rerouted = routeEmissaryLabel(routed, "claude-opus-5.5", "opus-backup");
    expect(rerouted.models[0]).toEqual({ label: "claude-opus-5.5", model_group: "opus-backup", effort_routing: true });
    expect(routeEmissaryLabel(rerouted, "claude-opus-5.5", null).models.map((mapping) => mapping.label)).toEqual([
      "claude-haiku-5.5",
      "claude-sonnet-5.5",
    ]);
  });
});
