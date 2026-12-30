import { afterEach, describe, expect, it } from "vitest";

import type { GuardrailProviderParamsMap } from "./guardrailFormValidation";
import { populateGuardrailProviderMap } from "./guardrail_info_helpers";
import {
  buildGuardrailUpdatePayload,
  guardrailInfoToFormValues,
  withLatestOptionalParams,
} from "./guardrailInfoMapper";

type StoredGuardrail = { guardrail_name: string; litellm_params: Record<string, unknown> };

const storedTwice = (guardrail: string, setting: string, topLevel: unknown, nested: unknown): StoredGuardrail => ({
  guardrail_name: "stored-twice",
  litellm_params: { guardrail, [setting]: topLevel, optional_params: { [setting]: nested, untouched: "kept" } },
});

type Descriptor = GuardrailProviderParamsMap[string][string];

const field = (type: string, fields?: Record<string, Descriptor>): Descriptor => ({
  param: "",
  description: "",
  required: false,
  type,
  ...(fields ? { fields } : {}),
});

const saveForm = (
  stored: StoredGuardrail,
  setting: string,
  edits: Record<string, unknown>,
  { tier = "optional", type = "number" }: { tier?: "optional" | "provider"; type?: string } = {},
) => {
  const guardrail = String(stored.litellm_params.guardrail);
  const fields = { [setting]: field(type) };
  const providerParams: GuardrailProviderParamsMap = {
    [guardrail]: tier === "provider" ? fields : { optional_params: field("nested", fields) },
  };
  populateGuardrailProviderMap({ [guardrail]: { ui_friendly_name: guardrail } });
  const updateParams = {
    values: { ...guardrailInfoToFormValues(stored), ...edits },
    guardrailData: stored,
    selectedPiiEntities: [],
    selectedPiiActions: {},
    hasUnsavedContentFilterChanges: false,
    contentFilterData: { patterns: [], blockedWords: [], categories: [] },
    toolPermissionConfig: { rules: [], default_action: "deny", on_disallowed_action: "block" },
    toolPermissionDirty: false,
    guardrailProviderSpecificParams: providerParams,
  } satisfies Parameters<typeof buildGuardrailUpdatePayload>[0];
  const payload = buildGuardrailUpdatePayload(updateParams);
  return { ...stored.litellm_params, ...payload?.litellm_params };
};

const shownValue = (stored: StoredGuardrail, setting: string) =>
  (guardrailInfoToFormValues(stored).optional_params as Record<string, unknown>)[setting];

describe("a guardrail with optional_params", () => {
  afterEach(() => populateGuardrailProviderMap({}));

  describe.each([
    { guardrail: "zscaler_ai_guard", setting: "streaming_sampling_rate", topLevel: 7, nested: 2 },
    { guardrail: "generic_guardrail_api", setting: "num_retries", topLevel: 7, nested: 2 },
    { guardrail: "generic_guardrail_api", setting: "streaming_sampling_rate", topLevel: 2, nested: 7 },
    { guardrail: "cisco_ai_defense", setting: "timeout", topLevel: 2, nested: 7 },
    { guardrail: "crowdstrike_aidr", setting: "streaming_sampling_rate", topLevel: 2, nested: 7 },
  ])("$guardrail with $setting stored twice and running 7", ({ guardrail, setting, topLevel, nested }) => {
    const stored = storedTwice(guardrail, setting, topLevel, nested);

    it("shows the running value and keeps it when another field is saved", () => {
      expect(shownValue(stored, setting)).toBe(7);
      expect(saveForm(stored, setting, { guardrail_name: "renamed" })).toMatchObject({
        [setting]: 7,
        optional_params: { [setting]: 7, untouched: "kept" },
      });
    });

    it.each([2, 5])("saves an edit to %i at both levels", (edited) => {
      expect(saveForm(stored, setting, { optional_params: { [setting]: edited } })).toMatchObject({
        [setting]: edited,
        optional_params: { [setting]: edited, untouched: "kept" },
      });
    });

    it("clears both levels", () => {
      const saved = saveForm(stored, setting, { optional_params: { [setting]: "" } });
      expect(saved[setting]).toBeNull();
      expect(saved.optional_params).toEqual({ untouched: "kept" });
    });
  });

  it.each([
    { guardrail: "cisco_ai_defense", setting: "timeout", running: 7 },
    { guardrail: "crowdstrike_aidr", setting: "streaming_sampling_rate", running: null },
    { guardrail: "realmlabs", setting: "streaming_sampling_rate", running: null },
    { guardrail: "ibm_guardrails", setting: "score_threshold", running: null },
    { guardrail: "typesafe", setting: "relevance_threshold", running: null },
  ])("a blank nested $setting on $guardrail shows and keeps $running", ({ guardrail, setting, running }) => {
    const stored = storedTwice(guardrail, setting, 7, null);
    expect(shownValue(stored, setting)).toBe(running);
    expect(saveForm(stored, setting, { guardrail_name: "renamed" })).toMatchObject({
      [setting]: running,
      optional_params: { [setting]: running, untouched: "kept" },
    });
  });

  it("shows and keeps a value saved only at the top level when optional_params holds other settings", () => {
    const litellmParams = {
      guardrail: "zscaler_ai_guard",
      streaming_sampling_rate: 7,
      optional_params: { untouched: "kept" },
    };
    const stored = { guardrail_name: "top-level-only", litellm_params: litellmParams };
    expect(shownValue(stored, "streaming_sampling_rate")).toBe(7);
    expect(saveForm(stored, "streaming_sampling_rate", { guardrail_name: "renamed" })).toEqual(litellmParams);
  });

  it("keeps the running value of a provider field that optional_params overrides", () => {
    const stored = storedTwice("openai_moderation", "streaming_sampling_rate", 2, 7);
    expect(guardrailInfoToFormValues(stored).streaming_sampling_rate).toBe(7);
    expect(saveForm(stored, "streaming_sampling_rate", {}, { tier: "provider" })).toMatchObject({
      streaming_sampling_rate: 7,
      optional_params: { streaming_sampling_rate: 7 },
    });
  });

  it("saves a number typed into a provider field as a number at both levels", () => {
    const stored = storedTwice("openai_moderation", "streaming_sampling_rate", 2, 7);
    const edits = { streaming_sampling_rate: "9" };
    expect(saveForm(stored, "streaming_sampling_rate", edits, { tier: "provider" })).toMatchObject({
      streaming_sampling_rate: 9,
      optional_params: { streaming_sampling_rate: 9 },
    });
  });

  it("clears a provider field without falling back to the optional_params copy", () => {
    const stored = storedTwice("zscaler_ai_guard", "timeout", 30, 10);
    expect(saveForm(stored, "timeout", { timeout: "" }, { tier: "provider" })).toMatchObject({
      timeout: null,
      optional_params: { timeout: 10 },
    });
  });

  it.each([
    { guardrail: "cisco_ai_defense", setting: "enabled_rules", type: "array", nested: [{ rule_name: "PII" }] },
    { guardrail: "compresr", setting: "compression_params", type: "dict", nested: { a: 1 } },
  ])(
    "leaves the stored $setting alone when its text box is typed in or erased",
    ({ guardrail, setting, type, nested }) => {
      const stored = storedTwice(guardrail, setting, null, nested);
      const nestedAfter = (text: string) =>
        saveForm(stored, setting, { optional_params: { [setting]: text } }, { type }).optional_params;
      expect(nestedAfter("")).toEqual({ [setting]: nested, untouched: "kept" });
      expect(nestedAfter("abc")).toEqual({ [setting]: nested, untouched: "kept" });
    },
  );

  describe("saved while someone else changed optional_params", () => {
    const guardrailProviderSpecificParams: GuardrailProviderParamsMap = {
      zscaler_ai_guard: {
        timeout: field("number"),
        optional_params: field("nested", { rate: field("number"), other: field("number"), rules: field("array") }),
      },
    };
    const guardrailData = {
      guardrail_name: "open-in-two-tabs",
      litellm_params: {
        guardrail: "zscaler_ai_guard",
        timeout: 30,
        rate: 7,
        optional_params: { rate: 2, other: 3 } as Record<string, unknown>,
      },
    };
    const merge = (edits: Record<string, unknown>, saved: Record<string, unknown>, latest: Record<string, unknown>) => {
      const shown = guardrailInfoToFormValues(guardrailData);
      const values = { ...shown, timeout: 30, optional_params: { ...(shown.optional_params as object), ...edits } };
      const form = { values, guardrailData, guardrailProviderSpecificParams };
      const updateData = { litellm_params: { optional_params: saved } };
      return withLatestOptionalParams(form, updateData, { litellm_params: { optional_params: latest } }).litellm_params
        .optional_params;
    };

    it("keeps their change to a setting the admin did not touch", () => {
      expect(merge({ other: 5 }, { rate: 7, other: 5 }, { rate: 4, other: 3, added: 1 })).toEqual({
        rate: 4,
        other: 5,
        added: 1,
      });
    });

    it("keeps their change to a setting this form never writes to optional_params", () => {
      const latest = { rate: 2, other: 3, timeout: 20, rules: ["new"] };
      expect(merge({ other: 5, rules: "" }, { rate: 7, other: 5 }, latest)).toEqual({
        rate: 7,
        other: 5,
        timeout: 20,
        rules: ["new"],
      });
    });

    it("keeps the admin's edit even when it equals the old optional_params copy", () => {
      expect(merge({ rate: 2 }, { rate: 2, other: 3 }, { rate: 4, other: 3 })).toEqual({ rate: 2, other: 3 });
    });

    it("still brings a stale copy in line when nobody changed it", () => {
      expect(merge({}, { rate: 7, other: 3 }, { rate: 2, other: 3 })).toEqual({ rate: 7, other: 3 });
    });

    it("keeps a setting the admin cleared or they removed out of the block", () => {
      expect(merge({ rate: "" }, { other: 3 }, { rate: 2 })).toEqual({});
    });
  });
});
