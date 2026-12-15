import { describe, expect, it } from "vitest";
import { buildGuardrailUpdatePayload, guardrailInfoToFormValues } from "./guardrailInfoMapper";

const guardrailData = {
  guardrail_name: "filter",
  litellm_params: {
    guardrail: "litellm_content_filter",
    mode: ["pre_call", "post_call"],
    blocked_words_file: "words.txt",
  },
};
const update = {
  guardrailData,
  values: guardrailInfoToFormValues(guardrailData),
  editedFields: new Set<string>(),
  selectedPiiEntities: [],
  selectedPiiActions: {},
  hasUnsavedContentFilterChanges: false,
  contentFilterData: { patterns: [], blockedWords: [], categories: [] },
  toolPermissionConfig: { rules: [], default_action: "deny", on_disallowed_action: "block" },
  toolPermissionDirty: false,
  guardrailProviderSpecificParams: null,
} satisfies Parameters<typeof buildGuardrailUpdatePayload>[0];

describe("guardrail mode updates", () => {
  it("skips a reordered selection and ignores edits to an inactive logging mode", () => {
    const values = { ...update.values, mode: ["post_call", "pre_call"], logging_only_scope_choice: "output" as const };
    expect(buildGuardrailUpdatePayload({ ...update, values })).toBeNull();
  });

  it("sends a single mode without clearing hidden fields or writing provider defaults", () => {
    const values = { ...update.values, mode: ["post_call"], timeout: 15 };
    const guardrailProviderSpecificParams = {
      litellm_content_filter: {
        blocked_words_file: { param: "blocked_words_file", description: "Blocked words", required: false },
        timeout: { param: "timeout", description: "Timeout", required: false, default_value: "15" },
      },
    };
    expect(buildGuardrailUpdatePayload({ ...update, values, guardrailProviderSpecificParams })).toEqual({
      litellm_params: { mode: "post_call" },
    });
  });

  it("saves the name and selected modes without sending the removed mode's scope", () => {
    const values = {
      ...update.values,
      guardrail_name: "renamed",
      mode: ["post_call", "logging_only"],
      stream_scope_by_mode: { pre_call: "streaming", post_call: "non_streaming" },
    };
    expect(buildGuardrailUpdatePayload({ ...update, values })).toEqual({
      guardrail_name: "renamed",
      litellm_params: { mode: ["post_call", "logging_only"], stream_scope: { post_call: "non_streaming" } },
    });
  });
});
