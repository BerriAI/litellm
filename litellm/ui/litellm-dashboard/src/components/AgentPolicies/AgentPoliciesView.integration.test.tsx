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

const mockAuthState = {
  accessToken: "test-token",
  userRole: "Admin",
  isViewOnly: false,
};

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => mockAuthState,
}));

vi.mock("@/app/(dashboard)/hooks/useCan", () => ({
  default: () => true,
}));

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "http://localhost:4000",
  teamListCall: vi
    .fn()
    .mockResolvedValue([{ team_id: "team-payments", team_alias: "Payments", organization_id: "org-fintech" }]),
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
    mockAuthState.userRole = "Admin";
    mockAuthState.isViewOnly = false;

    const storedPolicy = {
      policy_id: "pol-global",
      scope_type: "global",
      scope_id: "",
      config: {
        claude_code: {
          permissions: { disableBypassPermissionsMode: "disable" },
        },
      },
      locked_keys: ["claude_code.permissions.disableBypassPermissionsMode"],
    };
    mockListAgentPolicies.mockResolvedValue([storedPolicy]);

    const upsertResult = {
      policy_id: "pol-global",
      scope_type: "global",
      scope_id: "",
      config: {},
      locked_keys: [],
    };
    mockUpsertAgentPolicy.mockResolvedValue(upsertResult);

    const effectiveResult = {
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
    };
    mockFetchEffectiveAgentPolicy.mockResolvedValue(effectiveResult);
  });

  it("loads stored policies, toggles MCP governance, preserves multiline input, and saves via PUT /agent_policies", async () => {
    render(<AgentPoliciesView />);

    expect(await screen.findByText("global")).toBeInTheDocument();

    const mcpToggle = screen.getByRole("switch", { name: /Block local MCPs/i });
    fireEvent.click(mcpToggle);

    const deniedToolsInput = screen.getByRole("textbox", { name: /Denied Tool Rules/i });
    fireEvent.change(deniedToolsInput, { target: { value: "Bash(rm -rf:*)\n" } });
    expect(deniedToolsInput).toHaveValue("Bash(rm -rf:*)\n");

    const saveButton = screen.getByRole("button", { name: "Save Policy" });
    fireEvent.click(saveButton);

    const expectedPayload = expect.objectContaining({
      scope_type: "global",
      scope_id: "",
      config: expect.objectContaining({
        claude_code: expect.objectContaining({
          allowManagedMcpServersOnly: true,
          allowedMcpServers: [],
        }),
      }),
    });

    await waitFor(() => {
      expect(mockUpsertAgentPolicy).toHaveBeenCalledWith("test-token", expectedPayload);
    });
  });

  it("disables edit controls for read-only proxy admins", async () => {
    mockAuthState.isViewOnly = true;
    render(<AgentPoliciesView />);

    expect(await screen.findByText("global")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save Policy" })).not.toBeInTheDocument();
    expect(screen.getByRole("switch", { name: /Block local MCPs/i })).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByRole("textbox", { name: /Denied Tool Rules/i })).toBeDisabled();
  });
});
