// One Emissary release as GET /v1/router-models returns it, passed through by
// POST /auto_router/emissary/router_models. Haiku has no effort heads on this release.
const label = (name: string, providerModel: string, efforts: string[]) => ({
  name,
  providers: { anthropic: providerModel },
  maker: "anthropic",
  context_window: 200000,
  supports_vision: true,
  facts: {},
  efforts,
});

export const CODING_ROUTER_MODEL = {
  id: "emissary-model-router-shared-v4",
  family: "emissary-model-router-shared",
  version: 4,
  type: "label_classifier",
  status: "active",
  stage: "stable",
  enterprise: false,
  display_name: "Coding Router v4",
  description: "Routes coding agents",
  released_at: 1765000000,
  recommended: {
    confidence: 0.7,
    presets: [
      {
        id: "balanced",
        name: "Balanced",
        description: "Opus for hard turns, Sonnet otherwise",
        default: "claude-opus-5.5",
        models: ["claude-opus-5.5", "claude-sonnet-5.5"],
        effort_routing: ["claude-opus-5.5", "claude-sonnet-5.5"],
        confidence: 0.7,
      },
      {
        id: "savings",
        name: "Savings",
        description: "Sonnet and Haiku",
        default: "claude-sonnet-5.5",
        models: ["claude-sonnet-5.5", "claude-haiku-5.5"],
        effort_routing: [],
        confidence: 0.6,
      },
    ],
  },
  models: [
    label("claude-haiku-5.5", "claude-haiku-5-5", []),
    label("claude-sonnet-5.5", "claude-sonnet-5-5", ["low", "medium", "high"]),
    label("claude-opus-5.5", "claude-opus-5-5", ["low", "medium", "high"]),
  ],
  makers: [{ id: "anthropic", name: "Anthropic" }],
};

export const BETA_ROUTER_MODEL = {
  ...CODING_ROUTER_MODEL,
  id: "emissary-model-router-general-v0",
  display_name: "General Router v0",
  status: "deprecated",
  stage: "beta",
  recommended: { confidence: 0.5, presets: [] },
};

export const EMISSARY_ROUTER_MODELS_RESPONSE = {
  default: CODING_ROUTER_MODEL.id,
  router_models: [CODING_ROUTER_MODEL, BETA_ROUTER_MODEL],
  suggested_mapping: {
    [CODING_ROUTER_MODEL.id]: { "claude-opus-5.5": "claude-opus", "claude-sonnet-5.5": "sonnet-prod" },
  },
};
