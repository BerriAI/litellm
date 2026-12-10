import { describe, expect, it, vi } from "vitest";
import { buildGuardrailUpdatePayload, guardrailInfoToFormValues } from "./guardrailInfoMapper";
import type { GuardrailFormValues } from "./GuardrailFormField";

vi.mock("./content_filter/ContentFilterManager", () => ({ formatContentFilterDataForAPI: vi.fn() }));

function edit(mode: unknown, changes: GuardrailFormValues, params: Record<string, unknown> = {}) {
  const guardrailData = {
    guardrail_name: "example",
    guardrail_info: null,
    litellm_params: { guardrail: "bedrock", mode, ...params },
  };
  const update: Parameters<typeof buildGuardrailUpdatePayload>[0] = {
    guardrailData,
    dirtyFields: {},
    values: { ...guardrailInfoToFormValues(guardrailData), ...changes },
    selectedPiiEntities: [],
    selectedPiiActions: {},
    hasUnsavedContentFilterChanges: false,
    contentFilterData: { patterns: [], blockedWords: [], categories: [] },
    toolPermissionConfig: { rules: [], default_action: "deny", on_disallowed_action: "block" },
    toolPermissionDirty: false,
    guardrailProviderSpecificParams: null,
  };
  return buildGuardrailUpdatePayload(update);
}

describe("editing guardrail modes", () => {
  it("writes only the selected mode and preserves an inherited streaming restriction", () => {
    expect(edit(["pre_call", "during_call"], { mode: ["post_call"] }, { stream_scope: "streaming" })).toEqual({
      litellm_params: { mode: "post_call" },
    });
  });

  it("saves multiple modes with other intentional changes", () => {
    expect(edit("pre_call", { guardrail_name: "renamed", mode: ["pre_call", "post_call"] })).toEqual({
      guardrail_name: "renamed",
      litellm_params: { mode: ["pre_call", "post_call"] },
    });
  });

  it("leaves equivalent single selections, reordered modes, and tag rules untouched", () => {
    expect(edit("pre_mcp_call", { mode: ["pre_mcp_call"] })).toBeNull();
    expect(edit(["pre_call", "post_call"], { mode: ["post_call", "pre_call"] })).toBeNull();
    expect(edit({ tags: { reports: "post_call" }, default: "pre_call" }, { guardrail_name: "renamed" })).toEqual({
      guardrail_name: "renamed",
    });
  });

  it("keeps inactive and per-mode scopes when the administrator also edits a scope", () => {
    expect(
      edit(
        "pre_call",
        { mode: ["post_call"], stream_scope_by_mode: { post_call: "streaming" } },
        { stream_scope: { pre_call: "streaming" } },
      ),
    ).toEqual({
      litellm_params: { mode: "post_call", stream_scope: { pre_call: "streaming", post_call: "streaming" } },
    });
  });

  it("lets the server clear logging settings after the last logging mode is removed", () => {
    expect(
      edit(
        "logging_only",
        { mode: ["pre_call"], logging_only_scope_choice: "output" },
        { logging_only_scope: "input" },
      ),
    ).toEqual({ litellm_params: { mode: "pre_call" } });
  });
});
