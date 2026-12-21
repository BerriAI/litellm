import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import AgentPoliciesView from "./AgentPoliciesView";

const mockReplace = vi.fn();
const mockSearchParams = new URLSearchParams();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: mockReplace }),
  useSearchParams: () => mockSearchParams,
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({
    accessToken: "test-token",
    userRole: "Admin",
  }),
}));

vi.mock("@/app/(dashboard)/hooks/useCan", () => ({
  default: () => true,
}));

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "http://localhost:4000",
  teamListCall: vi.fn().mockResolvedValue([{ team_id: "team-payments", team_alias: "Payments" }]),
}));

const mockListAgentPolicies = vi.fn();
const mockUpsertAgentPolicy = vi.fn();
const mockDeleteAgentPolicy = vi.fn();
const mockFetchEffectiveAgentPolicy = vi.fn();

vi.mock("./agentPolicyApi", () => ({
  listAgentPolicies: (...args: unknown[]) => mockListAgentPolicies(...args),
  upsertAgentPolicy: (...args: unknown[]) => mockUpsertAgentPolicy(...args),
  deleteAgentPolicy: (...args: unknown[]) => mockDeleteAgentPolicy(...args),
  fetchEffectiveAgentPolicy: (...args: unknown[]) => mockFetchEffectiveAgentPolicy(...args),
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
    mockListAgentPolicies.mockResolvedValue([
      {
        policy_id: "pol-global",
        scope_type: "global",
        scope_id: "",
        config: {
          claude_code: {
            permissions: { disableBypassPermissionsMode: "disable" },
          },
        },
        locked_keys: ["claude_code.permissions.disableBypassPermissionsMode"],
      },
    ]);
    mockUpsertAgentPolicy.mockResolvedValue({
      policy_id: "pol-global",
      scope_type: "global",
      scope_id: "",
      config: {},
      locked_keys: [],
    });
    mockFetchEffectiveAgentPolicy.mockResolvedValue({
      layers_applied: ["global"],
      effective_config: {
        claude_code: {
          permissions: { disableBypassPermissionsMode: "disable" },
        },
      },
      provenance: {
        "claude_code.permissions.disableBypassPermissionsMode": {
          set_by: "global",
          locked_by: "global",
        },
      },
      locked_keys: ["claude_code.permissions.disableBypassPermissionsMode"],
      harness_output: {
        permissions: { disableBypassPermissionsMode: "disable" },
      },
    });
  });

  it("loads stored policies, toggles MCP governance, and saves via PUT /agent_policies", async () => {
    render(<AgentPoliciesView />);

    expect(await screen.findByText("global")).toBeInTheDocument();

    const mcpToggle = screen.getByRole("switch", { name: /Block local MCPs/i });
    fireEvent.click(mcpToggle);

    const saveButton = screen.getByRole("button", { name: "Save Policy" });
    fireEvent.click(saveButton);

    await waitFor(() => {
      expect(mockUpsertAgentPolicy).toHaveBeenCalledWith(
        "test-token",
        expect.objectContaining({
          scope_type: "global",
          scope_id: "",
          config: expect.objectContaining({
            claude_code: expect.objectContaining({
              allowManagedMcpServersOnly: true,
              deniedMcpServers: [{ serverName: "*" }],
            }),
          }),
        }),
      );
    });
  });
});
