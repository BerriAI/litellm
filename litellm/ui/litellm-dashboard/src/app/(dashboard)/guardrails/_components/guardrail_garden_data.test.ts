import { describe, expect, it } from "vitest";
import { GUARDRAIL_PRESETS, getGuardrailPreset } from "./guardrail_garden_configs";
import {
  ALL_CARDS,
  DECISION_MODEL_CARDS,
  LITELLM_CONTENT_FILTER_CARDS,
  PARTNER_GUARDRAIL_CARDS,
} from "./guardrail_garden_data";
import { buildGardenCardsFromCatalog, type GuardrailUICatalogEntry } from "./guardrail_garden_catalog";
import {
  getGuardrailLogoAndName,
  getGuardrailProviders,
  guardrailLogoMap,
  guardrail_provider_map,
  populateGuardrailProviderMap,
  populateGuardrailProviders,
} from "./guardrail_info_helpers";

const EXPECTED_PARTNER_LOGO_FILES: Record<string, string> = {
  presidio: "microsoft_azure.svg",
  bedrock: "bedrock.svg",
  lakera: "lakeraai.jpeg",
  openai_moderation: "openai_small.svg",
  google_model_armor: "google.svg",
  guardrails_ai: "guardrails_ai.jpeg",
  zscaler: "zscaler.svg",
  panw: "palo_alto_networks.jpeg",
  cisco_ai_defense: "cisco.png",
  noma: "noma_security.png",
  aporia: "aporia.png",
  aim: "aim_security.jpeg",
  cato_networks: "cato_networks.svg",
  prompt_security: "prompt_security.png",
  lasso: "lasso.png",
  pangea: "pangea.png",
  enkryptai: "enkrypt_ai.avif",
  javelin: "javelin.png",
  pillar: "pillar.jpeg",
  akto: "akto.svg",
  promptguard: "promptguard.svg",
  xecguard: "xecguard.svg",
  deepkeep: "deepkeep.svg",
  repelloai: "repelloai.png",
  straiker: "straiker.svg",
  alice: "alice.svg",
  agent_365: "microsoft_azure.svg",
  llm_shield_proxy: "llm_shield_proxy.svg",
  conduct: "conduct.png",
  wingback: "wingback.png",
  airia: "airia.svg",
  collieai: "collieai.svg",
  reco: "reco.png",
  crowdstrike_aidr: "crowdstrike.png",
};

describe("CrowdStrike AIDR preset", () => {
  it("configures the partner card with the registered provider and scans both prompts and responses when enabled", () => {
    const providerId = "crowdstrike_aidr";
    const displayName = "CrowdStrike AIDR Guardrail";
    const providerParams = { [providerId]: { ui_friendly_name: displayName } };
    populateGuardrailProviders(providerParams);
    populateGuardrailProviderMap(providerParams);
    const card = PARTNER_GUARDRAIL_CARDS.find(({ id }) => id === providerId);
    const preset = GUARDRAIL_PRESETS[providerId];

    expect(card?.providerKey).toBe(preset.provider);
    expect(guardrail_provider_map[preset.provider]).toBe(providerId);
    expect(preset.guardrailNameSuggestion).toBe(displayName);
    expect(preset.mode).toEqual(["pre_call", "post_call"]);
    expect(preset.defaultOn).toBe(false);
    expect(getGuardrailLogoAndName(providerId)).toEqual({ displayName, logo: card?.logo });
  });
});

describe("guardrail_garden_data logos", () => {
  it("points every partner card at its own provider's bundled logo file", () => {
    expect(new Set(PARTNER_GUARDRAIL_CARDS.map((card) => card.id))).toEqual(
      new Set(Object.keys(EXPECTED_PARTNER_LOGO_FILES)),
    );
    for (const card of PARTNER_GUARDRAIL_CARDS) {
      expect(card.logo, `card ${card.id}`).toContain(EXPECTED_PARTNER_LOGO_FILES[card.id]);
    }
  });

  it("uses the LiteLLM logo for every content filter card", () => {
    for (const card of LITELLM_CONTENT_FILTER_CARDS) {
      expect(card.logo, `card ${card.id}`).toContain("litellm_monogram.svg");
    }
  });

  it("uses each decision model card's provider logo", () => {
    const expected: Record<string, string> = {
      dm_typesafe_jev: "typesafe.png",
      dm_perplexity: "perplexity-ai.svg",
      dm_microsoft: "microsoft_azure.svg",
      dm_openai: "openai_small.svg",
      dm_databricks: "databricks.svg",
    };
    expect(new Set(DECISION_MODEL_CARDS.map((card) => card.id))).toEqual(new Set(Object.keys(expected)));
    for (const card of DECISION_MODEL_CARDS) {
      expect(card.logo, `card ${card.id}`).toContain(expected[card.id]);
    }
  });

  it("bundles every card logo instead of referencing runtime /ui asset paths", () => {
    for (const card of ALL_CARDS) {
      expect(card.logo, `card ${card.id}`).not.toBe("");
      expect(card.logo, `card ${card.id}`).not.toContain("/ui/assets/logos/");
    }
  });
});

describe("decision model presets", () => {
  it("opens each decision model card as a pre_call Decision Model guardrail scoped to its provider", () => {
    const expectedProviders: Record<string, string> = {
      dm_typesafe_jev: "typesafe",
      dm_perplexity: "perplexity",
      dm_microsoft: "azure_ai",
      dm_openai: "openai",
      dm_databricks: "databricks",
    };
    for (const card of DECISION_MODEL_CARDS) {
      const expectedPreset = {
        provider: "DecisionModel",
        guardrailNameSuggestion: card.name,
        mode: "pre_call",
        defaultOn: false,
        decisionProvider: expectedProviders[card.id],
      };
      expect(GUARDRAIL_PRESETS[card.id], `card ${card.id}`).toEqual(expectedPreset);
    }
  });
});

describe("collieai preset", () => {
  it("opens the CollieAi card on both halves of the call, off until a request or Always On asks for it", () => {
    const expectedPreset = {
      provider: "Collieai",
      guardrailNameSuggestion: "CollieAi",
      mode: ["pre_call", "post_call"],
      defaultOn: false,
    };
    expect(GUARDRAIL_PRESETS["collieai"]).toEqual(expectedPreset);
  });

  it("uses the provider key the proxy's provider list generates, so saved guardrails keep their name and logo", () => {
    const providerParams = { collieai: { ui_friendly_name: "CollieAi" } };
    populateGuardrailProviders(providerParams);
    populateGuardrailProviderMap(providerParams);
    const provider = GUARDRAIL_PRESETS["collieai"].provider;

    expect(getGuardrailLogoAndName("collieai")).toEqual({ logo: guardrailLogoMap.CollieAi, displayName: "CollieAi" });
    expect(Object.keys(getGuardrailProviders())).toContain(provider);
    expect(PARTNER_GUARDRAIL_CARDS.find((card) => card.id === "collieai")?.providerKey).toBe(provider);
  });
});

describe("backend UI catalog generation and preset alignment", () => {
  it("generates cards for backend catalog providers while preserving overrides and omitting exclusions", () => {
    const catalog: GuardrailUICatalogEntry[] = [
      {
        provider_id: "crowdstrike_aidr",
        display_name: "CrowdStrike AIDR Guardrail",
        description: "AI detection and response.",
        category: "partner",
        show_in_garden: true,
        show_in_dropdown: true,
        default_mode: "pre_call",
        default_on: false,
        supported_modes: ["pre_call", "post_call"],
        logo_key: "CrowdStrike AIDR Guardrail",
        tags: ["AI Security"],
      },
      {
        provider_id: "dynamoai",
        display_name: "DynamoAI Guardrails",
        description: "Enterprise AI guardrails and policy enforcement.",
        category: "partner",
        show_in_garden: true,
        show_in_dropdown: true,
        default_mode: "pre_call",
        default_on: false,
        supported_modes: ["pre_call", "post_call"],
        logo_key: "DynamoAI Guardrails",
        tags: ["Policy"],
      },
      {
        provider_id: "lakera_v2",
        display_name: "Lakera AI",
        description: "Backend description",
        category: "partner",
        show_in_garden: true,
        show_in_dropdown: true,
        default_mode: "pre_call",
        default_on: false,
        supported_modes: ["pre_call", "post_call"],
        logo_key: "Lakera AI",
        tags: ["Prompt Injection"],
      },
      {
        provider_id: "custom_code",
        display_name: "Custom Code",
        description: "Custom code modal only.",
        category: "partner",
        show_in_garden: false,
        show_in_dropdown: false,
        default_mode: "pre_call",
        default_on: false,
        supported_modes: ["pre_call"],
        logo_key: null,
        tags: [],
        exclusion_reason: "Dedicated CustomCodeModal flow.",
      },
      {
        provider_id: "lakera",
        display_name: "Lakera",
        description: "Legacy Lakera v1.",
        category: "partner",
        show_in_garden: false,
        show_in_dropdown: false,
        default_mode: "pre_call",
        default_on: false,
        supported_modes: ["pre_call"],
        logo_key: null,
        tags: [],
        exclusion_reason: "Superseded by lakera_v2.",
      },
    ];

    const cards = buildGardenCardsFromCatalog(catalog);
    const crowdstrikeCards = cards.filter((c) => c.id === "crowdstrike_aidr");
    expect(crowdstrikeCards).toHaveLength(1);
    const crowdstrike = crowdstrikeCards[0];
    expect(crowdstrike.name).toBe("CrowdStrike AIDR");
    expect(crowdstrike.descriptionKey).toBe("guardrails.gardenCatalog.partner.crowdstrikeAidr.description");
    expect(crowdstrike.logo).toContain("crowdstrike.png");
    expect(crowdstrike.providerId).toBe("crowdstrike_aidr");
    expect(crowdstrike.providerKey).toBe("CrowdstrikeAidr");

    const dynamoai = cards.find((c) => c.id === "dynamoai");
    expect(dynamoai).toBeDefined();
    expect(dynamoai?.name).toBe("DynamoAI Guardrails");
    expect(dynamoai?.logo).toContain("dynamoai.png");
    expect(dynamoai?.providerId).toBe("dynamoai");
    expect(dynamoai?.providerKey).toBe("Dynamoai");

    const lakeraCards = cards.filter((c) => c.id === "lakera" || c.id === "lakera_v2");
    expect(lakeraCards).toHaveLength(1);
    expect(lakeraCards[0].id).toBe("lakera");
    expect(lakeraCards[0].providerId).toBe("lakera_v2");

    expect(cards.find((c) => c.id === "custom_code")).toBeUndefined();
  });

  it("maps aporia, cato_networks, and llm_shield_proxy presets to valid backend provider keys", () => {
    const providerParams = {
      aporia: { ui_friendly_name: "Aporia AI" },
      cato_networks: { ui_friendly_name: "Cato Networks Guardrail" },
      llm_shield_proxy: { ui_friendly_name: "LLM Shield Proxy" },
    };
    populateGuardrailProviders(providerParams);
    populateGuardrailProviderMap(providerParams);

    const providers: Record<string, string> = getGuardrailProviders();
    expect(providers[GUARDRAIL_PRESETS.aporia.provider]).toBe("Aporia AI");
    expect(guardrail_provider_map[GUARDRAIL_PRESETS.aporia.provider]).toBe("aporia");

    expect(providers[GUARDRAIL_PRESETS.cato_networks.provider]).toBe("Cato Networks Guardrail");
    expect(guardrail_provider_map[GUARDRAIL_PRESETS.cato_networks.provider]).toBe("cato_networks");

    expect(providers[GUARDRAIL_PRESETS.llm_shield_proxy.provider]).toBe("LLM Shield Proxy");
    expect(guardrail_provider_map[GUARDRAIL_PRESETS.llm_shield_proxy.provider]).toBe("llm_shield_proxy");
  });

  it("skips blank ui_friendly_name entries when populating dropdown providers", () => {
    const providers = populateGuardrailProviders({
      custom_code: { ui_friendly_name: "" },
      crowdstrike_aidr: { ui_friendly_name: "CrowdStrike AIDR Guardrail" },
    });

    expect(providers).not.toHaveProperty("CustomCode");
    expect(providers.CrowdstrikeAidr).toBe("CrowdStrike AIDR Guardrail");
  });

  it("builds a preset dynamically for generated cards without a hardcoded preset", () => {
    const generatedCard = {
      id: "dynamoai",
      providerId: "dynamoai",
      providerKey: "Dynamoai",
      name: "DynamoAI Guardrails",
      description: "Enterprise AI guardrails and policy enforcement.",
      category: "partner" as const,
      logo: "",
      tags: ["Policy"],
      defaultMode: "pre_call",
      defaultOn: false,
    };
    const expectedPreset = {
      provider: "Dynamoai",
      guardrailNameSuggestion: "DynamoAI Guardrails",
      mode: "pre_call",
      defaultOn: false,
    };

    expect(getGuardrailPreset(generatedCard)).toEqual(expectedPreset);
  });
});
