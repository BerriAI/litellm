import { describe, expect, it } from "vitest";
import { transitionClassifierType } from "../add_model/classifier_type_transition";
import { effectiveClassifierType } from "../add_model/ComplexityRouterConfig";

import {
  MANAGED_COMPLEXITY_ROUTER_KEYS,
  buildUpdatedComplexityRouterConfig,
  hydrateComplexityRouterConfig,
  type KeywordMatchingState,
} from "./edit_auto_router_modal";

// The custom-tier router these cases round-trip, so a variant differs only by what it overrides.
const storedCustomConfig = (overrides: Record<string, unknown> = {}) => ({
  tiers: { CASUAL: ["gpt-4o-mini"], AUDIT: ["o1"] },
  tier_definitions: [
    { name: "CASUAL", description: "small talk" },
    { name: "AUDIT", description: "security review" },
  ],
  fallback_tier: "CASUAL",
  classifier_type: "llm",
  classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000, reasoning_effort: "low" },
  ...overrides,
});

const STORED = {
  tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: [], COMPLEX: [], REASONING: [] },
  classifier_type: "heuristic",
  keyword_tier_rules: [{ keywords: ["invoice", "refund"], tier: "MEDIUM" }],
  escalation_keywords: ["urgent", "outage"],
  semantic_keyword_matching: true,
  embedding_model: "voyage-4-large",
  match_threshold: 0.72,
  // A key no UI control owns; it must survive every save untouched.
  some_future_backend_key: { nested: true },
};

const FORM_VALUE = {
  tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: [], COMPLEX: [], REASONING: [] },
  classifier_type: "heuristic" as const,
};

const hydratedState: KeywordMatchingState = {
  keywordTierRules: [{ id: "stored-0", keywords: ["invoice", "refund"], tier: "MEDIUM" }],
  escalationKeywords: ["urgent", "outage"],
  semanticMatchingEnabled: true,
  embeddingModel: "voyage-4-large",
  matchThreshold: 0.72,
};

describe("output token policy edits", () => {
  it.each([undefined, true, false, "clamp"] as const)("preserves and edits stored mode %s", (mode) => {
    const stored = {
      ...STORED,
      ...(mode !== undefined && { max_tokens_from_tier_model: mode }),
      tier_model_configs: { SIMPLE: [{ model_name: "gpt-4o-mini", litellm_params: { max_tokens: 700 } }] },
    };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    expect(hydrated.max_tokens_from_tier_model).toBe(mode);
    const unchanged = buildUpdatedComplexityRouterConfig(stored, { ...hydrated, return_raw_model_name: true });
    expect(unchanged.max_tokens_from_tier_model).toBe(mode);
    expect("max_tokens_from_tier_model" in unchanged).toBe(mode !== undefined);
    for (const nextMode of [true, false, "clamp"] as const) {
      const saved = buildUpdatedComplexityRouterConfig(stored, {
        ...hydrated,
        max_tokens_from_tier_model: nextMode,
      });
      expect(saved.max_tokens_from_tier_model).toBe(nextMode === true && mode !== true ? undefined : nextMode);
      expect(saved.tier_model_configs).toEqual(stored.tier_model_configs);
    }
  });
});

describe("buildUpdatedComplexityRouterConfig keyword matching", () => {
  it.each([undefined, false, true])("preserves cache settings through edit and save: %s", (enabled) => {
    const stored = {
      ...STORED,
      classifier_type: "heuristic" as const,
      cache_aware_routing: enabled,
      cache_aware_routing_output_tokens: 0,
      cache_aware_routing_timeout_ms: 750,
    };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    expect(hydrated.cache_aware_routing).toBe(enabled);
    const saved = buildUpdatedComplexityRouterConfig(stored, hydrated);
    expect(saved.cache_aware_routing).toBe(enabled);
    expect(Object.hasOwn(saved, "cache_aware_routing")).toBe(enabled !== undefined);
    expect(saved).toMatchObject({
      cache_aware_routing_output_tokens: 0,
      cache_aware_routing_timeout_ms: 750,
      some_future_backend_key: STORED.some_future_backend_key,
    });
  });

  it("disables cache routing and removes cleared overrides without changing context or output limits", () => {
    const stored = {
      ...STORED,
      classifier_type: "heuristic" as const,
      cache_aware_routing: true,
      cache_aware_routing_output_tokens: 512,
      cache_aware_routing_timeout_ms: 750,
      enable_context_window_escalation: false,
      max_tokens_from_tier_model: false,
    };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    const edited = {
      ...hydrated,
      cache_aware_routing: false,
      cache_aware_routing_output_tokens: undefined,
      cache_aware_routing_timeout_ms: undefined,
    };
    const saved = buildUpdatedComplexityRouterConfig(stored, edited);
    expect(saved).toMatchObject({
      cache_aware_routing: false,
      enable_context_window_escalation: false,
      max_tokens_from_tier_model: false,
    });
    expect(saved).not.toHaveProperty("cache_aware_routing_output_tokens");
    expect(saved).not.toHaveProperty("cache_aware_routing_timeout_ms");
  });

  it.each([false, true])("omits masked Jev credentials from legacy/canonical saves, edited: %s", (edited) => {
    const stored = {
      classifier_type: "jev" as const,
      tiers: FORM_VALUE.tiers,
      jev_classifier_config: {
        model: "jev-configured",
        timeout_ms: 6100,
        instructions: "Existing instructions",
        api_key: "sk-s****************cret",
        api_base: "https://jev.example.com",
      },
    };
    const source = edited
      ? {
          ...stored,
          classifier_type: "oss_classifier" as const,
          jev_classifier_config: undefined,
          opensource_classifier_config: { ...stored.jev_classifier_config, provider: "typesafe" },
        }
      : stored;
    const hydrated = hydrateComplexityRouterConfig(source, undefined);
    expect(hydrated.jev_classifier_config).not.toHaveProperty("api_key");
    expect(hydrated.jev_classifier_config).not.toHaveProperty("api_base");
    const value = edited
      ? {
          ...hydrated,
          jev_classifier_config: { model: "jev-updated", timeout_ms: 8100, instructions: "" },
        }
      : hydrated;
    const saved = buildUpdatedComplexityRouterConfig(source, value);
    expect(saved.opensource_classifier_config).toEqual({
      provider: "jev",
      ...(edited
        ? { model: "jev-updated", timeout_ms: 8100 }
        : { model: "jev-configured", timeout_ms: 6100, instructions: "Existing instructions" }),
    });
    for (const classifierType of ["llm", "heuristic"] as const) {
      expect(
        buildUpdatedComplexityRouterConfig(saved, transitionClassifierType(value, classifierType)),
      ).not.toHaveProperty("opensource_classifier_config");
    }
  });

  it("hydrates nullable JEV instructions without resetting the server configuration", () => {
    const stored = {
      classifier_type: "jev" as const,
      jev_classifier_config: {
        model: "jev-configured",
        timeout_ms: 6100,
        instructions: null,
        circuit_breaker_enabled: false,
      },
      tiers: FORM_VALUE.tiers,
    };
    const saved = buildUpdatedComplexityRouterConfig(stored, hydrateComplexityRouterConfig(stored, undefined));
    expect(saved.opensource_classifier_config).toEqual({
      provider: "jev",
      model: "jev-configured",
      timeout_ms: 6100,
      circuit_breaker_enabled: false,
    });
  });
  it.each([false, true])("round trips Laya settings and preserves unmanaged fields, custom: %s", (custom) => {
    const stored = {
      ...(custom ? storedCustomConfig() : STORED),
      classifier_llm_config: { model: "stale-judge", timeout_ms: 3000 },
      classifier_type: "oss_classifier" as const,
      opensource_classifier_config: {
        provider: "laya" as const,
        model: "english",
        timeout_ms: 4100,
        instructions: "Judge the request",
        circuit_breaker_enabled: false,
        circuit_breaker_cooldown_seconds: 10.5,
      },
      classifier_context_window_size: 7,
      classifier_context_budget_chars: 9000,
      classifier_context_per_turn_chars: 450,
      classifier_context_include_assistant_turns: true,
      some_future_backend_key: { nested: true },
    };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    expect(effectiveClassifierType(hydrated)).toBe("jev");
    expect(hydrated.classifier_llm_config).toBeUndefined();
    expect(hydrated.jev_classifier_config).toEqual(stored.opensource_classifier_config);
    expect(hydrated.classifier_context_per_turn_chars).toBe(450);
    const saved = buildUpdatedComplexityRouterConfig(stored, hydrated);
    const expectedSavedConfig = {
      classifier_type: "oss_classifier",
      opensource_classifier_config: stored.opensource_classifier_config,
      classifier_context_window_size: 7,
      classifier_context_budget_chars: 9000,
      classifier_context_per_turn_chars: 450,
      classifier_context_include_assistant_turns: true,
      some_future_backend_key: { nested: true },
    };
    expect(saved).toMatchObject(expectedSavedConfig);
    expect(saved).not.toHaveProperty("classifier_llm_config");
    expect(saved).not.toHaveProperty("jev_classifier_config");
    const reloaded = hydrateComplexityRouterConfig(saved, undefined);
    expect(reloaded.jev_classifier_config).toEqual(hydrated.jev_classifier_config);
    expect(reloaded.classifier_context_per_turn_chars).toBe(450);
    expect(effectiveClassifierType(reloaded)).toBe("jev");
    const llm = buildUpdatedComplexityRouterConfig(saved, transitionClassifierType(reloaded, "llm"));
    expect(llm).not.toHaveProperty("opensource_classifier_config");
  });

  it.each([0, 0.92, 1])("hydrates and saves a success threshold of %s without changing the artifact", (threshold) => {
    const stored = {
      ...STORED,
      classifier_type: "heuristic_v2" as const,
      heuristic_v2_success_threshold: threshold,
      heuristic_v2_artifact: { routing_threshold: 0.82, custom_metadata: "retained" },
    };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    expect(hydrated.heuristic_v2_success_threshold).toBe(threshold);
    const saved = buildUpdatedComplexityRouterConfig(stored, hydrated);
    expect(saved.heuristic_v2_success_threshold).toBe(threshold);
    expect(saved.heuristic_v2_artifact).toEqual(stored.heuristic_v2_artifact);

    const cleared = buildUpdatedComplexityRouterConfig(stored, {
      ...hydrated,
      heuristic_v2_success_threshold: undefined,
    });
    expect(cleared).not.toHaveProperty("heuristic_v2_success_threshold");
    expect(cleared.heuristic_v2_artifact).toEqual(stored.heuristic_v2_artifact);
  });

  it.each([undefined, null])("keeps an inherited success threshold %s omitted after saving", (threshold) => {
    const stored = { ...STORED, heuristic_v2_success_threshold: threshold };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    expect(hydrated.heuristic_v2_success_threshold).toBeUndefined();
    expect(buildUpdatedComplexityRouterConfig(stored, hydrated)).not.toHaveProperty("heuristic_v2_success_threshold");
  });

  it.each(["capability", "llm_v2", "heuristic"] as const)(
    "handles enabled stored overrides when editing %s with or without keyword form state",
    (classifier_type) => {
      const stored = {
        ...STORED,
        classifier_type,
        adaptive: classifier_type !== "llm_v2",
        adaptive_weights: { quality: 0.6, cost: 0.4 },
        adaptive_eligible: "all",
        tier_distance_penalty: 0.8,
        enable_context_window_escalation: true,
        context_window_escalation_buffer: 0.9,
      };
      const value = hydrateComplexityRouterConfig(stored, undefined);
      for (const keywordState of [undefined, hydratedState]) {
        const saved = buildUpdatedComplexityRouterConfig(stored, value, undefined, keywordState);
        const forecast = classifier_type !== "heuristic";
        expect(saved.adaptive).toBe(!forecast);
        expect(saved.enable_context_window_escalation).toBe(true);
        expect(saved.context_window_escalation_buffer).toBe(0.9);
        expect(saved.escalation_keywords).toEqual(forecast ? [] : stored.escalation_keywords);
        for (const key of ["adaptive_weights", "adaptive_eligible", "tier_distance_penalty"]) {
          expect(Object.hasOwn(saved, key)).toBe(!forecast);
        }
        expect(saved.keyword_tier_rules).toEqual(STORED.keyword_tier_rules);
        expect(saved.semantic_keyword_matching).toBe(true);
        expect(saved.some_future_backend_key).toEqual(STORED.some_future_backend_key);
      }
      expect(value.enable_context_window_escalation).toBe(true);
      expect(stored.escalation_keywords).toEqual(["urgent", "outage"]);
    },
  );

  it.each([undefined, false, true])("preserves stored context-window escalation on save: %s", (enabled) => {
    const stored = {
      ...STORED,
      ...(enabled !== undefined && { enable_context_window_escalation: enabled }),
    };
    const value = hydrateComplexityRouterConfig(stored, undefined);
    const saved = buildUpdatedComplexityRouterConfig(stored, value, undefined, hydratedState);
    const serialized: typeof saved = JSON.parse(JSON.stringify(saved));
    expect(value.enable_context_window_escalation).toBe(enabled);
    expect(serialized.enable_context_window_escalation).toBe(enabled);
    expect(Object.hasOwn(serialized, "enable_context_window_escalation")).toBe(enabled !== undefined);
  });

  it("round-trips an untouched edit without changing any keyword-matching value", () => {
    // Opening the modal hydrates state from STORED; saving with nothing changed must be a
    // no-op. These keys are now MANAGED, so a hydration bug silently wipes them.
    const result = buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE, undefined, hydratedState);

    expect(result.keyword_tier_rules).toEqual([{ keywords: ["invoice", "refund"], tier: "MEDIUM" }]);
    expect(result.escalation_keywords).toEqual(["urgent", "outage"]);
    expect(result.semantic_keyword_matching).toBe(true);
    expect(result.embedding_model).toBe("voyage-4-large");
    expect(result.match_threshold).toBe(0.72);
  });

  it("preserves keys no control owns", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE, undefined, hydratedState);
    expect(result.some_future_backend_key).toEqual({ nested: true });
  });

  describe("custom dimensions", () => {
    const stored = [
      { name: "internalFrameworks", weight: 0.7, keywords: ["orbitmesh"] },
      { name: "sqlDdl", weight: 0.3, patterns: ["create table"], scoring_mode: "match_count" },
    ];
    const withDimensions = { ...STORED, custom_dimensions: stored };

    it("round-trips stored rows through hydration and save without dropping or reshaping one", () => {
      const hydrated = hydrateComplexityRouterConfig(withDimensions, null);
      expect(hydrated.custom_dimensions).toEqual([
        { id: "stored-0", ...stored[0] },
        { id: "stored-1", ...stored[1] },
      ]);
      const saved = buildUpdatedComplexityRouterConfig(withDimensions, {
        ...FORM_VALUE,
        custom_dimensions: hydrated.custom_dimensions,
      });
      expect(saved.custom_dimensions).toEqual(stored);
    });

    it("is a managed key, so removing the last row does not resurrect the stored dimensions", () => {
      expect(MANAGED_COMPLEXITY_ROUTER_KEYS.has("custom_dimensions")).toBe(true);
      const saved = buildUpdatedComplexityRouterConfig(withDimensions, { ...FORM_VALUE, custom_dimensions: [] });
      expect(saved.custom_dimensions).toEqual([]);
    });

    it("omits the key entirely when the editor never held rows, so an untouched router gains nothing", () => {
      expect(hydrateComplexityRouterConfig(STORED, null).custom_dimensions).toBeUndefined();
      expect(buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE)).not.toHaveProperty("custom_dimensions");
    });

    it("drops rows a custom tier set forbids rather than sending them to a scorer that never runs", () => {
      const customTierStored = storedCustomConfig({ custom_dimensions: stored });
      const saved = buildUpdatedComplexityRouterConfig(customTierStored, {
        tiers: { SIMPLE: [], MEDIUM: [], COMPLEX: [], REASONING: [] },
        classifier_type: "llm" as const,
        custom_tier_set: {
          tiers: [
            { id: "a", name: "CASUAL", definition: "small talk", models: ["gpt-4o-mini"] },
            { id: "b", name: "AUDIT", definition: "security review", models: ["o1"] },
          ],
          fallback_tier_id: "a",
        },
      });
      expect(saved).not.toHaveProperty("custom_dimensions");
    });
  });

  it("persists an edited keyword rule", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE, undefined, {
      ...hydratedState,
      keywordTierRules: [{ id: "stored-0", keywords: ["chargeback"], tier: "COMPLEX" }],
    });

    expect(result.keyword_tier_rules).toEqual([{ keywords: ["chargeback"], tier: "COMPLEX" }]);
  });

  // getKeywordTierRulesError blocks this save, so the builder never runs on a real edit. Keeping
  // the rule here means that if a caller ever reaches it anyway, the stored rules are replaced by
  // something the backend rejects out loud rather than by silence that reads as a clean save.
  it("keeps a rule left empty rather than quietly dropping the caller's row", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE, undefined, {
      ...hydratedState,
      keywordTierRules: [{ id: "new-1", keywords: ["   "], tier: "SIMPLE" }],
    });

    expect(result.keyword_tier_rules).toEqual([{ keywords: [], tier: "SIMPLE" }]);
  });

  it("removes the semantic trio when the toggle is turned off", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE, undefined, {
      ...hydratedState,
      semanticMatchingEnabled: false,
    });

    expect(result.semantic_keyword_matching).toBeUndefined();
    expect(result.embedding_model).toBeUndefined();
    expect(result.match_threshold).toBeUndefined();
  });

  it("carries stored keyword matching through untouched when the caller owns no such state", () => {
    // Any caller that does not render these controls must not have its values dropped just
    // because the keys are listed as managed.
    const result = buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE);

    expect(result.keyword_tier_rules).toEqual([{ keywords: ["invoice", "refund"], tier: "MEDIUM" }]);
    expect(result.escalation_keywords).toEqual(["urgent", "outage"]);
    expect(result.semantic_keyword_matching).toBe(true);
    expect(result.embedding_model).toBe("voyage-4-large");
    expect(result.match_threshold).toBe(0.72);
  });
});

const STORED_LLM = {
  tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: [], COMPLEX: [], REASONING: [] },
  classifier_type: "llm" as const,
  classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000, reasoning_effort: "low" },
  classifier_context_window_size: 5,
  classifier_context_per_turn_chars: 300,
};

describe("capability classifier configuration", () => {
  it("preserves the judge and calibrated policy through an untouched dashboard edit", () => {
    const stored = {
      tiers: { SIMPLE: ["efficient-model"], REASONING: ["capable-model"] },
      classifier_type: "capability" as const,
      classifier_llm_config: { model: "judge", timeout_ms: 30000, temperature: 0 },
      capability_classifier_config: {
        efficient_tier: "SIMPLE",
        capable_tier: "REASONING",
        base_threshold: 0.66,
        max_output_tokens: 512,
        response_format: "json_object",
        calibration: { version: "fitted-v1", slope: 0.15, intercept: 0.19 },
      },
    };
    const hydrated = hydrateComplexityRouterConfig(stored, null);
    const saved = buildUpdatedComplexityRouterConfig(stored, hydrated);

    expect(saved.classifier_type).toBe("capability");
    expect(saved.classifier_llm_config).toEqual(stored.classifier_llm_config);
    expect(saved.capability_classifier_config).toEqual(stored.capability_classifier_config);
    expect(saved).not.toHaveProperty("classification_prompt");
    expect(saved).not.toHaveProperty("custom_dimensions");
  });
});

describe("buildUpdatedComplexityRouterConfig classifier context window", () => {
  it.each(["llm", "jev"] as const)(
    "drops the stored %s per-turn bound when switching to heuristic",
    (classifier_type) => {
      const stored = { ...STORED_LLM, classifier_type };
      const saved = buildUpdatedComplexityRouterConfig(stored, {
        ...hydrateComplexityRouterConfig(stored, undefined),
        classifier_type: "heuristic",
      });

      expect(saved).not.toHaveProperty("classifier_context_per_turn_chars");
    },
  );

  it("does not resurrect an explicitly cleared per-turn bound", () => {
    const saved = buildUpdatedComplexityRouterConfig(STORED_LLM, {
      ...hydrateComplexityRouterConfig(STORED_LLM, undefined),
      classifier_context_per_turn_chars: undefined,
    });

    expect(saved).not.toHaveProperty("classifier_context_per_turn_chars");
  });

  it.each(["llm", "jev"] as const)("saves the form's per-turn bound over the stored %s bound", (classifier_type) => {
    const formValue = {
      ...hydrateComplexityRouterConfig({ ...STORED_LLM, classifier_type }, undefined),
      classifier_context_per_turn_chars: 600,
    };
    const saved = buildUpdatedComplexityRouterConfig(STORED_LLM, formValue);

    expect(saved.classifier_context_per_turn_chars).toBe(600);
    expect(hydrateComplexityRouterConfig(saved, undefined).classifier_context_per_turn_chars).toBe(600);
  });

  it("round-trips an untouched edit without changing the classifier context values", () => {
    const formValue = {
      tiers: STORED_LLM.tiers,
      classifier_type: "llm" as const,
      classifier_llm_config: STORED_LLM.classifier_llm_config,
      classifier_context_window_size: 5,
      classifier_context_per_turn_chars: 300,
    };
    const result = buildUpdatedComplexityRouterConfig(STORED_LLM, formValue);

    expect(result.classifier_context_window_size).toBe(5);
    expect(result.classifier_context_per_turn_chars).toBe(300);
  });

  it("persists an edited classifier context window size", () => {
    const formValue = {
      tiers: STORED_LLM.tiers,
      classifier_type: "llm" as const,
      classifier_llm_config: STORED_LLM.classifier_llm_config,
      classifier_context_window_size: 10,
    };
    const result = buildUpdatedComplexityRouterConfig(STORED_LLM, formValue);

    expect(result.classifier_context_window_size).toBe(10);
  });

  it("carries a stored per-turn cap through untouched now that no control sets it", () => {
    // The modal stopped rendering a per-turn control, so the key left MANAGED_COMPLEXITY_ROUTER_KEYS.
    // Had it stayed managed, every open-and-save would have silently dropped an operator's cap.
    const formValue = {
      tiers: STORED_LLM.tiers,
      classifier_type: "llm" as const,
      classifier_llm_config: STORED_LLM.classifier_llm_config,
      classifier_context_window_size: 10,
    };
    const result = buildUpdatedComplexityRouterConfig(STORED_LLM, formValue);

    expect(result.classifier_context_per_turn_chars).toBe(300);
  });

  it("omits classifier context fields when classifier_type is heuristic even if values linger in state", () => {
    const formValue = {
      tiers: STORED_LLM.tiers,
      classifier_type: "heuristic" as const,
      classifier_context_window_size: 5,
      classifier_context_budget_chars: 4000,
    };
    const result = buildUpdatedComplexityRouterConfig(STORED_LLM, formValue);

    expect(result.classifier_context_window_size).toBeUndefined();
    expect(result.classifier_context_budget_chars).toBeUndefined();
  });

  it("does not resurrect a stale stored classifier_context_window_size once the form's own value is unset", () => {
    // classifier_context_window_size is a MANAGED key: the form's value must win over whatever
    // is still sitting in the stored config, never fall back to it through preservedConfig.
    const formValue = {
      tiers: STORED_LLM.tiers,
      classifier_type: "llm" as const,
      classifier_llm_config: STORED_LLM.classifier_llm_config,
    };
    const result = buildUpdatedComplexityRouterConfig(STORED_LLM, formValue);

    expect(result.classifier_context_window_size).toBeUndefined();
  });
});

const STORED_ASSISTANT_CTX = {
  tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: [], COMPLEX: [], REASONING: [] },
  classifier_type: "llm",
  classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000 },
  classifier_context_include_assistant_turns: true,
};

describe("buildUpdatedComplexityRouterConfig assistant turns", () => {
  const formBase = {
    tiers: STORED_ASSISTANT_CTX.tiers,
    classifier_type: "llm" as const,
    classifier_llm_config: STORED_ASSISTANT_CTX.classifier_llm_config,
  };

  it("round-trips an untouched edit without changing the value", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED_ASSISTANT_CTX, {
      ...formBase,
      classifier_context_include_assistant_turns: true,
    });
    expect(result.classifier_context_include_assistant_turns).toBe(true);
  });

  it("persists turning assistant turns back off", () => {
    // The off case is the one a preserved-config fallback would silently lose, since false and
    // "absent" look alike to a truthiness check.
    const result = buildUpdatedComplexityRouterConfig(STORED_ASSISTANT_CTX, {
      ...formBase,
      classifier_context_include_assistant_turns: false,
    });
    expect(result.classifier_context_include_assistant_turns).toBe(false);
  });

  it("omits it when classifier_type is heuristic even if a value lingers in state", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED_ASSISTANT_CTX, {
      tiers: STORED_ASSISTANT_CTX.tiers,
      classifier_type: "heuristic" as const,
      classifier_context_include_assistant_turns: true,
    });
    expect(result.classifier_context_include_assistant_turns).toBeUndefined();
  });

  it("does not resurrect a stale stored value once the form's own value is unset", () => {
    // A MANAGED key: the form wins over the stored config, never falls back to it.
    const result = buildUpdatedComplexityRouterConfig(STORED_ASSISTANT_CTX, formBase);
    expect(result.classifier_context_include_assistant_turns).toBeUndefined();
  });
});

describe("buildUpdatedComplexityRouterConfig caller system prompt", () => {
  const stored = (mode: unknown) => ({ ...STORED_ASSISTANT_CTX, classifier_caller_system_prompt: mode });

  it.each(["auto", "omit", "include"] as const)("round-trips a stored %s through hydrate then save", (mode) => {
    const hydrated = hydrateComplexityRouterConfig(stored(mode), undefined);
    expect(hydrated.classifier_caller_system_prompt).toBe(mode);
    expect(buildUpdatedComplexityRouterConfig(stored(mode), hydrated).classifier_caller_system_prompt).toBe(mode);
  });

  it("saves the mode the form picked over the stored one", () => {
    const hydrated = hydrateComplexityRouterConfig(stored("include"), undefined);
    const result = buildUpdatedComplexityRouterConfig(stored("include"), {
      ...hydrated,
      classifier_caller_system_prompt: "omit",
    });
    expect(result.classifier_caller_system_prompt).toBe("omit");
  });

  it("does not hydrate a value the backend would reject", () => {
    expect(hydrateComplexityRouterConfig(stored("never"), undefined).classifier_caller_system_prompt).toBeUndefined();
  });

  it.each(["heuristic", "capability"] as const)(
    "drops it when the classifier is %s, which never reads it",
    (classifierType) => {
      const result = buildUpdatedComplexityRouterConfig(stored("omit"), {
        tiers: STORED_ASSISTANT_CTX.tiers,
        classifier_type: classifierType,
        classifier_caller_system_prompt: "omit",
      });
      expect(result.classifier_caller_system_prompt).toBeUndefined();
    },
  );
});

describe("buildUpdatedComplexityRouterConfig session affinity", () => {
  it("writes session_affinity=false when the toggle is off", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, { ...FORM_VALUE, session_affinity: false });
    expect(result.session_affinity).toBe(false);
  });

  it("writes session_affinity=true when the toggle is on", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, { ...FORM_VALUE, session_affinity: true });
    expect(result.session_affinity).toBe(true);
  });

  it("re-asserts the backend's off-by-default when the form value is absent, rather than dropping the key", () => {
    const result = buildUpdatedComplexityRouterConfig({ ...STORED, session_affinity: true }, FORM_VALUE);
    expect(result.session_affinity).toBe(false);
  });

  it("stops a stored session_affinity=true from surviving a save that turned the toggle back off", () => {
    const result = buildUpdatedComplexityRouterConfig(
      { ...STORED, session_affinity: true },
      { ...FORM_VALUE, session_affinity: false },
    );
    expect(result.session_affinity).toBe(false);
  });
});

describe("buildUpdatedComplexityRouterConfig session affinity ttl", () => {
  it("writes an edited idle window", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, { ...FORM_VALUE, session_affinity_ttl_seconds: 300 });
    expect(result.session_affinity_ttl_seconds).toBe(300);
  });

  it("carries a stored idle window through an untouched open-and-save", () => {
    const stored = { ...STORED, session_affinity_ttl_seconds: 900 };
    const result = buildUpdatedComplexityRouterConfig(stored, hydrateComplexityRouterConfig(stored, undefined));
    expect(result.session_affinity_ttl_seconds).toBe(900);
  });

  it("drops the key when the field is cleared, so the router goes back to tracking the backend default", () => {
    const result = buildUpdatedComplexityRouterConfig(
      { ...STORED, session_affinity_ttl_seconds: 900 },
      { ...FORM_VALUE, session_affinity_ttl_seconds: undefined },
    );
    expect(result).not.toHaveProperty("session_affinity_ttl_seconds");
  });

  it("keeps the idle window on a custom tier set, whose deployment pin still uses it", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, {
      ...FORM_VALUE,
      session_affinity_ttl_seconds: 300,
      custom_tier_set: {
        tiers: [
          { id: "a", name: "CASUAL", definition: "small talk", models: ["gpt-4o-mini"] },
          { id: "b", name: "AUDIT", definition: "security review", models: ["o1"] },
        ],
        fallback_tier_id: "a",
      },
    });
    expect(result.session_affinity).toBe(false);
    expect(result.session_affinity_ttl_seconds).toBe(300);
  });
});

describe("buildUpdatedComplexityRouterConfig modality pin override", () => {
  it("writes modality_pin_override explicitly both ways", () => {
    expect(
      buildUpdatedComplexityRouterConfig(STORED, { ...FORM_VALUE, modality_pin_override: true }).modality_pin_override,
    ).toBe(true);
    expect(
      buildUpdatedComplexityRouterConfig(STORED, { ...FORM_VALUE, modality_pin_override: false }).modality_pin_override,
    ).toBe(false);
  });

  it("re-asserts the backend's off-by-default when the form value is absent, rather than dropping the key", () => {
    const result = buildUpdatedComplexityRouterConfig({ ...STORED, modality_pin_override: true }, FORM_VALUE);
    expect(result.modality_pin_override).toBe(false);
  });

  it("round-trips a stored modality_pin_override=true through hydrate then save", () => {
    const stored = { ...STORED, modality_routing: true, modality_pin_override: true };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);

    expect(hydrated.modality_pin_override).toBe(true);
    expect(buildUpdatedComplexityRouterConfig(stored, hydrated).modality_pin_override).toBe(true);
  });
});

describe("buildUpdatedComplexityRouterConfig classification mode", () => {
  it("round-trips a stored user_turn through hydrate then save", () => {
    const stored = { ...STORED, classification_mode: "user_turn" };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);

    expect(hydrated.classification_mode).toBe("user_turn");
    expect(buildUpdatedComplexityRouterConfig(stored, hydrated).classification_mode).toBe("user_turn");
  });

  it("round-trips an explicitly stored every_request, so an untouched save leaves it as written", () => {
    const stored = { ...STORED, classification_mode: "every_request" };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);

    expect(hydrated.classification_mode).toBe("every_request");
    expect(buildUpdatedComplexityRouterConfig(stored, hydrated).classification_mode).toBe("every_request");
  });

  it("rewrites a stored user_turn to every_request once the operator picks the default back", () => {
    const stored = { ...STORED, classification_mode: "user_turn" };
    const result = buildUpdatedComplexityRouterConfig(stored, {
      ...FORM_VALUE,
      classification_mode: "every_request",
    });
    expect(result.classification_mode).toBe("every_request");
  });
});

describe("buildUpdatedComplexityRouterConfig deployment affinity", () => {
  it("writes deployment_affinity=false when the toggle is off", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, { ...FORM_VALUE, deployment_affinity: false });
    expect(result.deployment_affinity).toBe(false);
  });

  it("writes deployment_affinity=true when the toggle is on", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, { ...FORM_VALUE, deployment_affinity: true });
    expect(result.deployment_affinity).toBe(true);
  });

  it("re-asserts the backend's on-by-default when the form value is absent, rather than dropping the key", () => {
    const result = buildUpdatedComplexityRouterConfig({ ...STORED, deployment_affinity: false }, FORM_VALUE);
    expect(result.deployment_affinity).toBe(true);
  });

  it("stops a stored deployment_affinity=false from surviving a save that turned the toggle back on", () => {
    const result = buildUpdatedComplexityRouterConfig(
      { ...STORED, deployment_affinity: false },
      { ...FORM_VALUE, deployment_affinity: true },
    );
    expect(result.deployment_affinity).toBe(true);
  });
});

describe("buildUpdatedComplexityRouterConfig tier labels", () => {
  const RENAMED = { ...STORED, tier_labels: { SIMPLE: "Cheap", REASONING: "Deep" } };

  it("round-trips stored labels through an untouched edit", () => {
    const result = buildUpdatedComplexityRouterConfig(RENAMED, {
      ...FORM_VALUE,
      tier_labels: { SIMPLE: "Cheap", REASONING: "Deep" },
    });
    expect(result.tier_labels).toEqual({ SIMPLE: "Cheap", REASONING: "Deep" });
  });

  it("persists a renamed tier", () => {
    const result = buildUpdatedComplexityRouterConfig(RENAMED, {
      ...FORM_VALUE,
      tier_labels: { SIMPLE: "Budget", REASONING: "Deep" },
    });
    expect(result.tier_labels).toEqual({ SIMPLE: "Budget", REASONING: "Deep" });
  });

  it("drops the key when every label is cleared back to the default", () => {
    const result = buildUpdatedComplexityRouterConfig(RENAMED, { ...FORM_VALUE, tier_labels: {} });
    expect(result.tier_labels).toBeUndefined();
    expect("tier_labels" in result).toBe(false);
  });

  it("leaves an unrenamed router without the key", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE);
    expect("tier_labels" in result).toBe(false);
  });

  it("keeps the tiers keys canonical alongside a rename", () => {
    const result = buildUpdatedComplexityRouterConfig(RENAMED, {
      ...FORM_VALUE,
      tier_labels: { SIMPLE: "Cheap" },
    });
    expect(Object.keys(result.tiers as Record<string, unknown>)).toEqual(["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"]);
  });
});

describe("buildUpdatedComplexityRouterConfig scorer knobs", () => {
  const BOUNDARIES = { simple_medium: 0.22, medium_complex: 0.44, complex_reasoning: 0.66 };
  const STORED_WITH_KNOBS = { ...STORED, tier_boundaries: BOUNDARIES };
  const HYDRATED = { ...FORM_VALUE, tier_boundaries: BOUNDARIES };

  it("round-trips explicit stored knobs through an untouched edit", () => {
    // These keys are MANAGED now, so the stored copy is dropped before the rebuild and only a faithful
    // hydration puts them back. A regression here silently resets a tuned router.
    expect(buildUpdatedComplexityRouterConfig(STORED_WITH_KNOBS, HYDRATED).tier_boundaries).toEqual(BOUNDARIES);
  });

  it("drops a stored knob when the operator resets it, instead of preserving the old value", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED_WITH_KNOBS, FORM_VALUE);

    expect(result).not.toHaveProperty("tier_boundaries");
    expect(result.some_future_backend_key).toEqual({ nested: true });
  });

  it("never invents knobs for a router that never had them", () => {
    expect(buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE)).not.toHaveProperty("tier_boundaries");
  });

  // 0 is an unconditional reasoning override. Treating it as unset here would quietly retune the router
  // back to tracking simple_medium on the next save.
  it("round-trips a stored reasoning override floor of 0", () => {
    const result = buildUpdatedComplexityRouterConfig(
      { ...STORED, reasoning_override_min_score: 0 },
      { ...FORM_VALUE, reasoning_override_min_score: 0 },
    );
    expect(result.reasoning_override_min_score).toBe(0);
  });

  it("writes a newly set reasoning override floor over the stored one", () => {
    const result = buildUpdatedComplexityRouterConfig(
      { ...STORED, reasoning_override_min_score: 0 },
      { ...FORM_VALUE, reasoning_override_min_score: 0.5 },
    );
    expect(result.reasoning_override_min_score).toBe(0.5);
  });

  it("drops a stored reasoning override floor when the operator resets it", () => {
    const result = buildUpdatedComplexityRouterConfig({ ...STORED, reasoning_override_min_score: 0.5 }, FORM_VALUE);

    expect(result).not.toHaveProperty("reasoning_override_min_score");
    expect(result.some_future_backend_key).toEqual({ nested: true });
  });

  it("drops the reasoning override floor on a router whose scorer never runs", () => {
    const neverScores = {
      ...FORM_VALUE,
      reasoning_override_min_score: 0,
      classifier_type: "llm" as const,
      classifier_fallback: "default_model" as const,
    };
    const result = buildUpdatedComplexityRouterConfig({ ...STORED, reasoning_override_min_score: 0 }, neverScores);
    expect(result).not.toHaveProperty("reasoning_override_min_score");
  });
});

describe("buildUpdatedComplexityRouterConfig plan-mode minimum tier", () => {
  it("round-trips a stored tier through an untouched open-and-save", () => {
    const result = buildUpdatedComplexityRouterConfig(
      { ...STORED, plan_mode_min_tier: "COMPLEX" },
      { ...FORM_VALUE, plan_mode_min_tier: "COMPLEX" },
    );
    expect(result.plan_mode_min_tier).toBe("COMPLEX");
  });

  it("stops a stored tier from surviving a save that turned the override off", () => {
    const result = buildUpdatedComplexityRouterConfig({ ...STORED, plan_mode_min_tier: "COMPLEX" }, FORM_VALUE);
    expect(result).not.toHaveProperty("plan_mode_min_tier");
  });

  it("writes a newly selected tier over the stored one", () => {
    const result = buildUpdatedComplexityRouterConfig(
      { ...STORED, plan_mode_min_tier: "COMPLEX" },
      { ...FORM_VALUE, plan_mode_min_tier: "MEDIUM" },
    );
    expect(result.plan_mode_min_tier).toBe("MEDIUM");
  });
});

describe("buildUpdatedComplexityRouterConfig tier model params", () => {
  const storedWithParams = {
    ...STORED,
    tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["opus"], COMPLEX: ["opus"], REASONING: [] },
    tier_model_configs: {
      MEDIUM: [{ model_name: "opus", litellm_params: { reasoning_effort: "medium" } }],
      COMPLEX: [{ model_name: "opus", litellm_params: { reasoning_effort: "high" } }],
    },
  };
  const formValueWithParams = {
    ...FORM_VALUE,
    tiers: storedWithParams.tiers,
    tier_model_params: {
      MEDIUM: { opus: { reasoning_effort: "medium" } },
      COMPLEX: { opus: { reasoning_effort: "high" } },
    },
  };

  it("round-trips hydrated params on an untouched save", () => {
    const result = buildUpdatedComplexityRouterConfig(storedWithParams, formValueWithParams, undefined, hydratedState);
    expect(result.tier_model_configs).toEqual(storedWithParams.tier_model_configs);
  });

  // tier_model_configs is managed now that this modal renders a control for it. Before that, the
  // stale stored key was carried through, so clearing the last effort could never persist.
  it("drops the stored key entirely when the operator unsets every effort", () => {
    const result = buildUpdatedComplexityRouterConfig(
      storedWithParams,
      { ...formValueWithParams, tier_model_params: undefined },
      undefined,
      hydratedState,
    );
    expect(result).not.toHaveProperty("tier_model_configs");
  });

  it("drops params for a model removed from its tier", () => {
    const result = buildUpdatedComplexityRouterConfig(
      storedWithParams,
      {
        ...formValueWithParams,
        tiers: { ...storedWithParams.tiers, COMPLEX: ["gpt-4o-mini"] },
      },
      undefined,
      hydratedState,
    );
    expect(result.tier_model_configs).toEqual({
      MEDIUM: [{ model_name: "opus", litellm_params: { reasoning_effort: "medium" } }],
    });
  });

  it("emits no tier_model_configs for a config that never had params", () => {
    const result = buildUpdatedComplexityRouterConfig(STORED, FORM_VALUE, undefined, hydratedState);
    expect(result).not.toHaveProperty("tier_model_configs");
  });
});

describe("managed keys survive an untouched open-and-save", () => {
  // Every managed key is rewritten from form state on save, so one the hydrator forgets is silently
  // dropped from the saved config. This config sets each managed key to a value that actually
  // applies, so an untouched open-and-save must return every one of them.
  const STORED_ALL_MANAGED: Record<string, unknown> = {
    tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["gpt-4o"], COMPLEX: ["opus"], REASONING: ["o1"] },
    tier_model_configs: { REASONING: [{ model_name: "o1", litellm_params: { reasoning_effort: "high" } }] },
    default_model: "gpt-4o",
    plan_mode_min_tier: "COMPLEX",
    tier_labels: { SIMPLE: "Cheap" },
    classifier_type: "heuristic_first",
    local_heuristic: "heuristic",
    heuristic_v2_success_threshold: 0.89,
    heuristic_first_max_tier: "SIMPLE",
    heuristic_first_max_context_tokens: 8000,
    classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000, reasoning_effort: "low" },
    classifier_context_window_size: 5,
    classifier_context_budget_chars: 4000,
    classifier_context_include_assistant_turns: true,
    classifier_caller_system_prompt: "omit",
    classifier_fallback: "default_model",
    classification_prompt: "Route for a payments team.",
    classification_examples: "- refund status -> SIMPLE",
    classification_mode: "user_turn",
    session_affinity: true,
    session_affinity_ttl_seconds: 300,
    modality_routing: true,
    modality_pin_override: true,
    deployment_affinity: false,
    adaptive: true,
    adaptive_weights: { quality: 0.4, cost: 0.6 },
    tier_distance_penalty: 0.25,
    adaptive_eligible: "all",
    return_raw_model_name: true,
    tier_boundaries: { simple_medium: 0.2, medium_complex: 0.4, complex_reasoning: 0.7 },
    token_thresholds: { simple: 20, complex: 500 },
    dimension_weights: { tokenCount: 0.1 },
    custom_dimensions: [{ name: "domain", weight: 0.9, keywords: ["orbitmesh"] }],
    reasoning_override_min_score: 0.3,
    enable_context_window_escalation: false,
    context_window_escalation_buffer: 0.9,
    cache_aware_routing: false,
    cache_aware_routing_output_tokens: 512,
    cache_aware_routing_timeout_ms: 750,
    code_keywords: ["async", "await"],
    reasoning_keywords: ["prove"],
    technical_keywords: ["api"],
    simple_keywords: ["hello"],
    plan_mode_patterns: ["plan now"],
    route_housekeeping_to_cheapest_tier: false,
    housekeeping_patterns: ["conversation title"],
    reminder_markers: [{ open: "<system-reminder>", close: "</system-reminder>" }],
    max_tokens_from_tier_model: false,
    classifier_plugin_timeout_ms: 3000,
  };

  // tier_definitions and fallback_tier cannot sit beside heuristic_first, which this fixture uses,
  // and hybrid_boundary_margin belongs to the sibling hybrid type, so no single stored config can
  // hold every managed key. Each gets its own round trip below.
  const KEYS_ANOTHER_CLASSIFIER_TYPE_OWNS = new Set([
    "tier_definitions",
    "fallback_tier",
    "hybrid_boundary_margin",
    "jev_classifier_config",
    "opensource_classifier_config",
    "classifier_plugin_timeout_ms",
  ]);

  // The stall keys are rejected beside the session pinning and user-turn classification this
  // fixture sets, so they get their own round trip below rather than widening this one.
  const KEYS_ANOTHER_CLASSIFICATION_FREQUENCY_OWNS = new Set([
    "stall_escalation_enabled",
    "stall_escalation_window",
    "stall_escalation_repeat_threshold",
  ]);

  // The opt-in fifth tier requires the LLM classifier, which this heuristic_first fixture is not,
  // so it gets its own round trip below.
  const KEYS_ANOTHER_TIER_LADDER_OWNS = new Set([
    "capability_classifier_config",
    "llm_v2_config",
    "enable_non_reasoning_tier",
  ]);

  it("carries every managed key a built-in router can hold through hydrate then save", () => {
    const hydrated = hydrateComplexityRouterConfig(STORED_ALL_MANAGED, undefined);
    const saved = buildUpdatedComplexityRouterConfig(STORED_ALL_MANAGED, hydrated);
    expect(hydrated.local_heuristic).toBe(STORED_ALL_MANAGED.local_heuristic);
    expect(saved.local_heuristic).toBe(STORED_ALL_MANAGED.local_heuristic);

    const dropped = [...MANAGED_COMPLEXITY_ROUTER_KEYS]
      .filter((key) => !KEYS_ANOTHER_CLASSIFIER_TYPE_OWNS.has(key))
      .filter((key) => !KEYS_ANOTHER_CLASSIFICATION_FREQUENCY_OWNS.has(key))
      .filter((key) => !KEYS_ANOTHER_TIER_LADDER_OWNS.has(key))
      .filter((key) => saved[key] === undefined);
    expect(dropped).toEqual([]);
  });

  it("keeps the custom classifier plugin timeout through an untouched save", () => {
    const stored = { ...STORED_ALL_MANAGED, classifier_type: "custom", classifier_plugin_timeout_ms: 3000 };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    expect(buildUpdatedComplexityRouterConfig(stored, hydrated).classifier_plugin_timeout_ms).toBe(3000);
  });

  it("carries an enabled non-reasoning tier and its models through their own round trip", () => {
    // `tiers` is rewritten wholesale on save, so this is the regression that matters: opening an
    // enabled router and saving an unrelated edit must not delete the tier or its pool.
    const stored: Record<string, unknown> = {
      ...STORED_ALL_MANAGED,
      classifier_type: "llm",
      classifier_llm_config: { model: "haiku-classifier" },
      heuristic_first_max_tier: undefined,
      enable_non_reasoning_tier: true,
      tiers: { ...(STORED_ALL_MANAGED.tiers as object), NON_REASONING: ["gpt-4o-mini"] },
    };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    const saved = buildUpdatedComplexityRouterConfig(stored, hydrated);

    expect(saved.enable_non_reasoning_tier).toBe(true);
    expect((saved.tiers as Record<string, string[]>).NON_REASONING).toEqual(["gpt-4o-mini"]);
  });

  it("keeps a stored non-reasoning tier when the stored config never wrote the flag", () => {
    // A hand-written config that names the tier: the flag is inferred from the stored pool, so an
    // edit made for an unrelated reason cannot silently turn the tier off.
    const stored: Record<string, unknown> = {
      ...STORED_ALL_MANAGED,
      classifier_type: "llm",
      classifier_llm_config: { model: "haiku-classifier" },
      heuristic_first_max_tier: undefined,
      tiers: { ...(STORED_ALL_MANAGED.tiers as object), NON_REASONING: ["gpt-4o-mini"] },
    };
    const saved = buildUpdatedComplexityRouterConfig(stored, hydrateComplexityRouterConfig(stored, undefined));

    expect(saved.enable_non_reasoning_tier).toBe(true);
    expect((saved.tiers as Record<string, string[]>).NON_REASONING).toEqual(["gpt-4o-mini"]);
  });

  it("leaves the tier and its flag out of a saved config that never had it on", () => {
    const saved = buildUpdatedComplexityRouterConfig(
      STORED_ALL_MANAGED,
      hydrateComplexityRouterConfig(STORED_ALL_MANAGED, undefined),
    );

    expect(saved).not.toHaveProperty("enable_non_reasoning_tier");
    expect(saved.tiers).not.toHaveProperty("NON_REASONING");
  });

  it("carries the stall-escalation keys through their own round trip", () => {
    const stored: Record<string, unknown> = {
      ...STORED_ALL_MANAGED,
      session_affinity: false,
      classification_mode: "every_request",
      stall_escalation_enabled: true,
      stall_escalation_window: 8,
      stall_escalation_repeat_threshold: 4,
    };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    const saved = buildUpdatedComplexityRouterConfig(stored, hydrated);

    expect(saved.stall_escalation_enabled).toBe(true);
    expect(saved.stall_escalation_window).toBe(8);
    expect(saved.stall_escalation_repeat_threshold).toBe(4);
  });

  it("leaves the stall keys out of a saved config that never had them on", () => {
    const stored: Record<string, unknown> = {
      ...STORED_ALL_MANAGED,
      session_affinity: false,
      classification_mode: "every_request",
    };
    const hydrated = hydrateComplexityRouterConfig(stored, undefined);
    const saved = buildUpdatedComplexityRouterConfig(stored, hydrated);

    expect(saved).not.toHaveProperty("stall_escalation_enabled");
  });

  it("drops a stored local-scorer threshold when the operator converts the router to custom tiers", () => {
    const hydrated = hydrateComplexityRouterConfig(STORED_ALL_MANAGED, undefined);
    const converted = {
      ...hydrated,
      custom_tier_set: {
        tiers: [
          { id: "a", name: "CASUAL", definition: "small talk", models: ["gpt-4o-mini"] },
          { id: "b", name: "AUDIT", definition: "security review", models: ["o1"] },
        ],
        fallback_tier_id: "a",
      },
    };
    const saved = buildUpdatedComplexityRouterConfig(STORED_ALL_MANAGED, converted);

    expect(saved.heuristic_first_max_tier).toBeUndefined();
    expect(saved.classifier_type).toBe("llm");
    expect(saved.tier_definitions).toHaveLength(2);
  });

  it("carries the custom-tier keys through their own round trip", () => {
    const storedCustom = storedCustomConfig();
    const hydrated = hydrateComplexityRouterConfig(storedCustom, undefined);
    const saved = buildUpdatedComplexityRouterConfig(storedCustom, hydrated);

    expect(saved.tier_definitions).toEqual(storedCustom.tier_definitions);
    expect(saved.fallback_tier).toBe("CASUAL");
    expect(saved.tiers).toEqual(storedCustom.tiers);
  });

  it("clears a stored classification_prompt when the operator resets it, rather than preserving it as an unowned key", () => {
    const storedCustom = storedCustomConfig({ classification_prompt: "Route for a payments team." });
    const hydrated = hydrateComplexityRouterConfig(storedCustom, undefined);
    const reset = { ...hydrated, classification_prompt: undefined };

    expect(buildUpdatedComplexityRouterConfig(storedCustom, reset)).not.toHaveProperty("classification_prompt");
  });

  it("round-trips stored instructions and examples without merging their separate sections", () => {
    const storedCustom = storedCustomConfig({
      classification_prompt: "Route for a payments team.",
      classification_examples: "- refund status -> CASUAL",
    });
    const hydrated = hydrateComplexityRouterConfig(storedCustom, undefined);
    const saved = buildUpdatedComplexityRouterConfig(storedCustom, hydrated);

    expect(hydrated.classification_prompt).toBe(storedCustom.classification_prompt);
    expect(hydrated.classification_examples).toBe(storedCustom.classification_examples);
    expect(saved.classification_prompt).toBe(storedCustom.classification_prompt);
    expect(saved.classification_examples).toBe(storedCustom.classification_examples);
  });

  it("clears a built-in router's stored instructions and examples when the operator resets them", () => {
    const hydrated = hydrateComplexityRouterConfig(STORED_ALL_MANAGED, undefined);
    expect(hydrated.classification_prompt).toBe("Route for a payments team.");
    expect(hydrated.classification_examples).toBe("- refund status -> SIMPLE");

    const reset = { ...hydrated, classification_prompt: undefined, classification_examples: undefined };
    const saved = buildUpdatedComplexityRouterConfig(STORED_ALL_MANAGED, reset);
    expect(saved).not.toHaveProperty("classification_prompt");
    expect(saved).not.toHaveProperty("classification_examples");
  });

  it("round-trips a hybrid router's margin, which save requires and the backend rejects without", () => {
    const storedHybrid: Record<string, unknown> = {
      ...STORED_ALL_MANAGED,
      classifier_type: "hybrid",
      hybrid_boundary_margin: 0.05,
    };
    delete storedHybrid.heuristic_first_max_tier;
    const hydrated = hydrateComplexityRouterConfig(storedHybrid, undefined);
    expect(hydrated.hybrid_boundary_margin).toBe(0.05);
    expect(buildUpdatedComplexityRouterConfig(storedHybrid, hydrated).hybrid_boundary_margin).toBe(0.05);
  });

  it("round-trips the heuristic_first threshold, which save requires and the backend rejects without", () => {
    const hydrated = hydrateComplexityRouterConfig(STORED_ALL_MANAGED, undefined);
    expect(hydrated.heuristic_first_max_tier).toBe("SIMPLE");
    expect(buildUpdatedComplexityRouterConfig(STORED_ALL_MANAGED, hydrated).heuristic_first_max_tier).toBe("SIMPLE");
  });
});

describe("LLM V2 configuration preservation", () => {
  const v2Config = {
    efficient_profile: "Efficient coding model",
    capable_profile: "Capable coding model",
    harness: "Shell access, one attempt",
    max_quality_gap: 0.03,
    response_format: "json_object",
    calibration: {
      version: "pair-v1",
      prompt_version: "llm-v2-1",
      efficient: { slope: 1.2, intercept: -0.3 },
      capable: { slope: 0.9, intercept: 0.1 },
    },
  };
  const stored = {
    tiers: { SIMPLE: ["efficient"], REASONING: ["capable"] },
    classifier_type: "llm_v2" as const,
    classifier_llm_config: { model: "judge", timeout_ms: 15000 },
    llm_v2_config: v2Config,
    classification_mode: "user_turn" as const,
    adaptive: false,
  };

  it("preserves profiles and the judge when saving an existing V2 router", () => {
    const value = hydrateComplexityRouterConfig(stored, undefined);
    const saved = buildUpdatedComplexityRouterConfig(stored, value);
    expect(saved.classifier_type).toBe("llm_v2");
    expect(saved.classifier_llm_config).toMatchObject(stored.classifier_llm_config);
    expect(saved.llm_v2_config).toEqual(v2Config);
    expect(saved.classification_mode).toBe("user_turn");
    expect(saved).not.toHaveProperty("classification_prompt");
    expect(saved).not.toHaveProperty("dimension_weights");
  });

  it("drops V2 settings when switching to a different classifier", () => {
    const value = hydrateComplexityRouterConfig(stored, undefined);
    const saved = buildUpdatedComplexityRouterConfig(stored, { ...value, classifier_type: "heuristic" });
    expect(saved).not.toHaveProperty("llm_v2_config");
    expect(saved).not.toHaveProperty("classifier_llm_config");
  });
});

describe("untouched save round trip", () => {
  const STORED_PRE_MANAGED_BOOLEANS: Record<string, unknown> = {
    tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["gpt-4o"], COMPLEX: ["opus"], REASONING: ["o1"] },
    tier_model_configs: { REASONING: [{ model_name: "o1", litellm_params: { reasoning_effort: "high" } }] },
    default_model: "gpt-4o",
    plan_mode_min_tier: "COMPLEX",
    tier_labels: { SIMPLE: "Cheap" },
    classifier_type: "heuristic_first",
    heuristic_v2_success_threshold: 0.89,
    heuristic_first_max_tier: "SIMPLE",
    classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000, reasoning_effort: "low" },
    classifier_context_window_size: 5,
    classifier_context_budget_chars: 4000,
    classifier_context_include_assistant_turns: true,
    classifier_fallback: "default_model",
    classification_prompt: "Route for a payments team.",
    classification_examples: "- refund status -> SIMPLE",
    classification_mode: "user_turn",
    session_affinity: true,
    session_affinity_ttl_seconds: 300,
    modality_routing: true,
    modality_pin_override: true,
    deployment_affinity: false,
    adaptive: true,
    adaptive_weights: { quality: 0.4, cost: 0.6 },
    tier_distance_penalty: 0.25,
    adaptive_eligible: "all",
    return_raw_model_name: true,
    tier_boundaries: { simple_medium: 0.2, medium_complex: 0.4, complex_reasoning: 0.7 },
    token_thresholds: { simple: 20, complex: 500 },
    dimension_weights: { tokenCount: 0.1 },
    custom_dimensions: [{ name: "domain", weight: 0.9, keywords: ["orbitmesh"] }],
    reasoning_override_min_score: 0.3,
    enable_context_window_escalation: false,
    context_window_escalation_buffer: 0.9,
    code_keywords: ["async", "await"],
    reasoning_keywords: ["prove"],
    technical_keywords: ["api"],
    simple_keywords: ["hello"],
    plan_mode_patterns: ["plan now"],
    route_housekeeping_to_cheapest_tier: true,
    housekeeping_patterns: ["conversation title"],
    reminder_markers: [{ open: "<System-Reminder>", close: "</System-Reminder>" }],
    max_tokens_from_tier_model: true,
  };

  it("returns the stored config unchanged when nothing was edited", () => {
    const hydrated = hydrateComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, undefined);
    expect(buildUpdatedComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, hydrated)).toEqual(
      STORED_PRE_MANAGED_BOOLEANS,
    );
  });

  it("keeps both housekeeping and max-token booleans stored as true", () => {
    const hydrated = hydrateComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, undefined);
    const saved = buildUpdatedComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, hydrated);
    expect(saved.route_housekeeping_to_cheapest_tier).toBe(true);
    expect(saved.max_tokens_from_tier_model).toBe(true);
  });

  it("keeps the stored reminder marker casing", () => {
    const hydrated = hydrateComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, undefined);
    const saved = buildUpdatedComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, hydrated);
    expect(saved.reminder_markers).toEqual(STORED_PRE_MANAGED_BOOLEANS.reminder_markers);
  });

  it("lets an edited toggle win over the stored value", () => {
    const hydrated = hydrateComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, undefined);
    const edited = {
      ...hydrated,
      route_housekeeping_to_cheapest_tier: false,
      max_tokens_from_tier_model: false,
    };
    const saved = buildUpdatedComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, edited);
    expect(saved.route_housekeeping_to_cheapest_tier).toBe(false);
    expect(saved.max_tokens_from_tier_model).toBe(false);

    const storedDisabled: Record<string, unknown> = {
      ...STORED_PRE_MANAGED_BOOLEANS,
      route_housekeeping_to_cheapest_tier: false,
      max_tokens_from_tier_model: false,
    };
    const enabled = {
      ...hydrateComplexityRouterConfig(storedDisabled, undefined),
      route_housekeeping_to_cheapest_tier: true,
      max_tokens_from_tier_model: true,
    };
    const resaved = buildUpdatedComplexityRouterConfig(storedDisabled, enabled);
    expect(resaved).not.toHaveProperty("route_housekeeping_to_cheapest_tier");
    expect(resaved).not.toHaveProperty("max_tokens_from_tier_model");
  });

  it("lowercases reminder markers the user edited", () => {
    const hydrated = hydrateComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, undefined);
    const saved = buildUpdatedComplexityRouterConfig(STORED_PRE_MANAGED_BOOLEANS, {
      ...hydrated,
      reminder_markers: [{ open: "<Other>", close: "</Other>" }],
    });
    expect(saved.reminder_markers).toEqual([{ open: "<other>", close: "</other>" }]);
  });
});

it("edits and clears the stored heuristic-first conversation limit", () => {
  const stored = {
    tiers: { SIMPLE: ["simple"], MEDIUM: ["medium"] },
    classifier_type: "heuristic_first",
    heuristic_first_max_tier: "SIMPLE",
    classifier_llm_config: { model: "judge" },
    heuristic_first_max_context_tokens: 8000,
  };
  const hydrated = hydrateComplexityRouterConfig(stored, undefined);
  expect(hydrated.heuristic_first_max_context_tokens).toBe(8000);
  expect(
    buildUpdatedComplexityRouterConfig(stored, { ...hydrated, heuristic_first_max_context_tokens: 12000 })
      .heuristic_first_max_context_tokens,
  ).toBe(12000);
  expect(
    buildUpdatedComplexityRouterConfig(stored, { ...hydrated, heuristic_first_max_context_tokens: undefined }),
  ).not.toHaveProperty("heuristic_first_max_context_tokens");
});
