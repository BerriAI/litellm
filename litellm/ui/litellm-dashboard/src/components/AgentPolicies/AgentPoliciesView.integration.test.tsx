import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import AgentPoliciesView from "./AgentPoliciesView";
import * as api from "./agentPolicyApi";

const mockSearchParams = { current: new URLSearchParams() };

vi.mock("next/navigation", () => ({
  useSearchParams: () => mockSearchParams.current,
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userRole: "Admin" }),
}));

vi.mock("@/app/(dashboard)/hooks/useCan", () => ({
  default: () => true,
}));

vi.mock("@/components/networking", () => ({
  teamListCall: vi
    .fn()
    .mockResolvedValue([{ team_id: "team-platform", team_alias: "Platform Eng", organization_id: "org-1" }]),
}));

vi.mock("@/lib/toast", () => ({
  toast: {
    success: vi.fn(),
    error: vi.fn(),
  },
}));

describe("AgentPoliciesView", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockSearchParams.current = new URLSearchParams();
  });

  it("renders import-first empty state when no policies exist and legacy global is active", async () => {
    vi.spyOn(api, "listAgentPolicies").mockResolvedValue([]);
    vi.spyOn(api, "fetchEffectiveAgentPolicy").mockResolvedValue({
      effective_config: { claude_code: { allowManagedMcpServersOnly: true } },
      provenance: { "claude_code.allowManagedMcpServersOnly": { set_by: "legacy_global", locked_by: null } },
      layers_applied: ["legacy_global"],
      locked_keys: [],
    });
    const upsertSpy = vi.spyOn(api, "upsertAgentPolicy").mockResolvedValue({
      policy_id: "p1",
      scope_type: "global",
      scope_id: "",
      config: { claude_code: { allowManagedMcpServersOnly: true } },
      locked_keys: [],
    });

    render(<AgentPoliciesView embedded />);

    const importBtn = await screen.findByRole("button", { name: /Import existing global Claude Code settings/i });
    fireEvent.click(importBtn);

    await waitFor(() => {
      expect(upsertSpy).toHaveBeenCalledWith(
        "test-token",
        expect.objectContaining({
          scope_type: "global",
          scope_id: "",
          config: { claude_code: { allowManagedMcpServersOnly: true } },
        }),
      );
    });
  });

  it("renders plain-language rule summaries with inline exceptions and supports in-place editing", async () => {
    vi.spyOn(api, "listAgentPolicies").mockResolvedValue([
      {
        policy_id: "p-global",
        scope_type: "global",
        scope_id: "",
        config: {
          claude_code: {
            allowManagedMcpServersOnly: true,
            hooks: { PreToolUse: [] },
          },
        },
        locked_keys: [],
      },
      {
        policy_id: "p-team",
        scope_type: "team",
        scope_id: "team-platform",
        config: {
          claude_code: {
            allowManagedMcpServersOnly: false,
          },
        },
        locked_keys: [],
      },
    ]);
    vi.spyOn(api, "fetchEffectiveAgentPolicy").mockResolvedValue({
      effective_config: { claude_code: { allowManagedMcpServersOnly: true } },
      provenance: {},
      layers_applied: ["global"],
      locked_keys: [],
    });
    const upsertSpy = vi.spyOn(api, "upsertAgentPolicy").mockResolvedValue({
      policy_id: "p-global",
      scope_type: "global",
      scope_id: "",
      config: { claude_code: { allowManagedMcpServersOnly: true, hooks: { PreToolUse: [] } } },
      locked_keys: ["claude_code.allowManagedMcpServersOnly"],
    });

    render(<AgentPoliciesView embedded />);

    expect(await screen.findByText("Only MCP servers on the LiteLLM gateway.")).toBeInTheDocument();
    expect(screen.getByText("Except Platform Eng allows local MCP servers")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Additional custom keys in Native config/i })).toBeInTheDocument();

    const editButtons = screen.getAllByRole("button", { name: "Edit" });
    fireEvent.click(editButtons[0]);

    const saveButton = await screen.findByRole("button", { name: "Save rule" });
    fireEvent.click(saveButton);

    await waitFor(() => {
      expect(upsertSpy).toHaveBeenCalledWith(
        "test-token",
        expect.objectContaining({
          scope_type: "global",
          config: expect.objectContaining({
            claude_code: expect.objectContaining({
              allowManagedMcpServersOnly: true,
              hooks: { PreToolUse: [] },
            }),
          }),
        }),
      );
    });
  });

  it("activates View as team automatically when deep-linked with team_id", async () => {
    mockSearchParams.current = new URLSearchParams("tab=coding-agents&team_id=team-platform");
    vi.spyOn(api, "listAgentPolicies").mockResolvedValue([
      {
        policy_id: "p-global",
        scope_type: "global",
        scope_id: "",
        config: { claude_code: { allowManagedMcpServersOnly: true } },
        locked_keys: [],
      },
    ]);
    const effectiveSpy = vi.spyOn(api, "fetchEffectiveAgentPolicy").mockResolvedValue({
      effective_config: { claude_code: { allowManagedMcpServersOnly: false } },
      provenance: { "claude_code.allowManagedMcpServersOnly": { set_by: "team", locked_by: null } },
      layers_applied: ["global", "team"],
      locked_keys: [],
    });

    render(<AgentPoliciesView embedded />);

    expect(await screen.findByText(/Showing effective policy for/i)).toBeInTheDocument();
    expect(screen.getByText("Team exception")).toBeInTheDocument();
    expect(effectiveSpy).toHaveBeenCalledWith(
      "test-token",
      expect.objectContaining({ team_id: "team-platform", harness: "claude_code" }),
    );
  });
});
