import React from "react";
import { act, screen, waitFor, within } from "@testing-library/react";
import { renderWithProviders as render } from "@/../tests/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import AgentsPanel from "./AgentsPanel";
import * as networking from "@/components/networking";
import type { Agent, AgentsResponse } from "@/components/agents/types";

const registration: Agent = {
  agent_id: "new",
  agent_name: "New registration",
  enabled: true,
  execution_mode: "autonomous",
  identity_managed: false,
  jwt_auth_configured: false,
  agent_card_params: {},
  object_permission: null,
  litellm_params: {},
  spend: 0,
  keys: [],
};
const offline: Agent = { ...registration, agent_id: "offline", agent_name: "Offline Agent" };

const uiConfig = vi.hoisted(() => ({ agent_discovery_enabled: false }));
vi.mock("@/app/(dashboard)/hooks/uiConfig/useUIConfig", () => ({
  useUIConfig: () => ({ data: uiConfig }),
}));

vi.mock("./DiscoveredAgents", () => ({
  DiscoveredAgents: ({ canWrite }: { canWrite: boolean }) => (
    <div>{canWrite ? "Cloud inventory" : "Read-only cloud inventory"}</div>
  ),
}));

vi.mock("@/components/networking", () => ({
  getAgentsList: vi.fn().mockResolvedValue({ agents: [] }),
  deleteAgentCall: vi.fn().mockResolvedValue({}),
}));

vi.mock("./add_agent_form", () => ({
  default: () => <div data-testid="add-agent-form" />,
}));

vi.mock("./agent_info", () => ({
  default: () => <div data-testid="agent-info" />,
}));

describe("AgentsPanel", () => {
  beforeEach(() => {
    uiConfig.agent_discovery_enabled = false;
    // mockReset (not mockClear) so an unconsumed *Once queue cannot leak into the next test
    vi.mocked(networking.getAgentsList).mockReset().mockResolvedValue({ agents: [] });
    vi.mocked(networking.deleteAgentCall).mockReset().mockResolvedValue({});
  });

  it("opens read-only inventory for a viewer with the effective Admin role", async () => {
    uiConfig.agent_discovery_enabled = true;
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" isViewOnly />);
    await user.click(await screen.findByRole("button", { name: "Discovered" }));
    expect(await screen.findByText("Read-only cloud inventory")).toBeVisible();
  });

  it("keeps unreachable agents filtered out when returning from discovery", async () => {
    uiConfig.agent_discovery_enabled = true;
    const user = userEvent.setup();
    vi.mocked(networking.getAgentsList).mockImplementation(async (_, check) => ({ agents: check ? [] : [offline] }));
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />);
    expect(await screen.findByText("Offline Agent")).toBeVisible();
    await user.click(screen.getByRole("switch"));
    expect(await screen.findByText("No agents yet")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Discovered" }));
    await user.click(await screen.findByRole("button", { name: "Registered" }));
    expect(await screen.findByRole("switch")).toBeChecked();
    expect(await screen.findByText("No agents yet")).toBeVisible();
    expect(screen.queryByText("Offline Agent")).not.toBeInTheDocument();
  });

  it("ignores a previous health check that finishes after returning from discovery", async () => {
    uiConfig.agent_discovery_enabled = true;
    const user = userEvent.setup();
    let finish!: (value: { agents: [] }) => void;
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [] })
      .mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)))
      .mockResolvedValueOnce({ agents: [registration] });
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />);
    await user.click(await screen.findByRole("switch"));
    await user.click(screen.getByRole("button", { name: "Discovered" }));
    await user.click(await screen.findByRole("button", { name: "Registered" }));
    expect(await screen.findByText("New registration")).toBeVisible();
    await act(async () => finish({ agents: [] }));
    expect(screen.getByText("New registration")).toBeVisible();
    expect(screen.getByRole("switch")).toBeChecked();
  });

  it.each([true, false])("keeps Health Check at %s when the earlier Registered load finishes last", async (checked) => {
    uiConfig.agent_discovery_enabled = true;
    const user = userEvent.setup();
    const list = vi.mocked(networking.getAgentsList);
    list.mockImplementation(async (_, check) => ({ agents: check ? [] : [offline] }));
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />);
    expect(await screen.findByText("Offline Agent")).toBeVisible();
    if (!checked) {
      await user.click(screen.getByRole("switch"));
      expect(await screen.findByText("No agents yet")).toBeVisible();
    }
    await user.click(screen.getByRole("button", { name: "Discovered" }));
    let finish!: (response: AgentsResponse) => void;
    list.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)));
    await user.click(await screen.findByRole("button", { name: "Registered" }));
    await user.click(await screen.findByRole("switch"));
    expect(list).toHaveBeenLastCalledWith("test-token", checked);
    await act(async () => finish({ agents: checked ? [offline] : [] }));
    expect(await screen.findByText(checked ? "No agents yet" : "Offline Agent")).toBeVisible();
    expect(screen.getByRole("switch")).toBeEnabled();
  });

  it("sees a new registration when returning from discovery", async () => {
    uiConfig.agent_discovery_enabled = true;
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />);
    await user.click(await screen.findByRole("button", { name: "Discovered" }));
    expect(await screen.findByText("Cloud inventory")).toBeVisible();
    vi.mocked(networking.getAgentsList).mockResolvedValue({
      agents: [registration],
    });
    await user.click(screen.getByRole("button", { name: "Registered" }));
    expect(await screen.findByText("New registration")).toBeVisible();
  });

  it("should render the Agents panel title", () => {
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(screen.getByText("Agents")).toBeInTheDocument();
  });

  it("should show Add New Agent button for admin users", () => {
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(screen.getByText("Add New Agent")).toBeInTheDocument();
  });

  it("should show Add New Agent button for proxy_admin users", () => {
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />);
    expect(screen.getByText("Add New Agent")).toBeInTheDocument();
  });

  it("should not show Add New Agent button for internal_user role", () => {
    render(<AgentsPanel accessToken="test-token" userRole="Internal User" />);
    expect(screen.queryByText("Add New Agent")).not.toBeInTheDocument();
  });

  it("should not show Add New Agent button for internal_user_viewer role", () => {
    render(<AgentsPanel accessToken="test-token" userRole="Internal Viewer" />);
    expect(screen.queryByText("Add New Agent")).not.toBeInTheDocument();
  });

  it("should show the Actions column for admin role", async () => {
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(await screen.findByRole("columnheader", { name: /actions/i })).toBeInTheDocument();
  });

  it("should not show the Actions column for internal user role", async () => {
    render(<AgentsPanel accessToken="test-token" userRole="Internal User" />);
    await waitFor(() => {
      expect(screen.queryByRole("columnheader", { name: /actions/i })).not.toBeInTheDocument();
      expect(screen.getByRole("table")).toBeInTheDocument();
    });
  });

  it("should render the Health Check toggle for admins and non-admins", () => {
    const { unmount } = render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(screen.getByText("Health Check")).toBeInTheDocument();
    unmount();

    render(<AgentsPanel accessToken="test-token" userRole="Internal User" />);
    expect(screen.getByText("Health Check")).toBeInTheDocument();
  });

  it("should call getAgentsList with health_check=false on initial load", async () => {
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    await waitFor(() => {
      expect(networking.getAgentsList).toHaveBeenCalledWith("test-token", false);
    });
  });

  it("should show Active when an agent has keys and Needs Setup when it has none", async () => {
    vi.mocked(networking.getAgentsList).mockResolvedValue({
      agents: [
        {
          agent_id: "agent-with-key",
          agent_name: "Keyed Agent",
          litellm_params: { model: "gpt-4" },
          spend: 0,
          keys: [{ token: "hash-aaa", key_alias: "primary", key_name: "sk-...aaa" }],
        },
        {
          agent_id: "agent-no-key",
          agent_name: "Keyless Agent",
          litellm_params: { model: "gpt-4" },
          spend: 0,
          keys: [],
        },
      ],
    });

    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    const keyedRow = (await screen.findByText("Keyed Agent")).closest("tr")!;
    const keylessRow = screen.getByText("Keyless Agent").closest("tr")!;
    expect(within(keyedRow).getByText("Active")).toBeInTheDocument();
    expect(within(keylessRow).getByText("Needs Setup")).toBeInTheDocument();
  });

  it("should refetch with health_check=true when the toggle is enabled", async () => {
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    await waitFor(() => {
      expect(networking.getAgentsList).toHaveBeenCalledWith("test-token", false);
    });

    await user.click(screen.getByRole("switch"));

    await waitFor(() => {
      expect(networking.getAgentsList).toHaveBeenCalledWith("test-token", true);
    });
  });

  it("should delete an agent through the ⋯ menu and confirm modal, then refetch", async () => {
    const user = userEvent.setup();
    vi.mocked(networking.getAgentsList).mockResolvedValue({
      agents: [
        {
          agent_id: "agent-9",
          agent_name: "Doomed Agent",
          litellm_params: { model: "gpt-4" },
          spend: 0,
          keys: [],
        },
      ],
    });

    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    await user.click(await screen.findByTestId("agent-actions-agent-9"));
    await user.click(await screen.findByTestId("agent-action-delete"));

    const confirmPrompt = await screen.findByText(/are you sure you want to delete agent: Doomed Agent\?/i);
    const confirmDialog = confirmPrompt.closest('[role="dialog"],[role="alertdialog"]') as HTMLElement;
    await user.click(within(confirmDialog).getByRole("button", { name: /^delete$/i }));

    await waitFor(() => {
      expect(networking.deleteAgentCall).toHaveBeenCalledWith("test-token", "agent-9");
    });
    // one initial load + one post-delete refetch
    await waitFor(() => {
      expect(vi.mocked(networking.getAgentsList).mock.calls.length).toBeGreaterThanOrEqual(2);
    });
  });

  it("should show a loading skeleton on initial load and clear it once agents arrive", async () => {
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(screen.getAllByTestId("skeleton-row").length).toBeGreaterThan(0);
    await waitFor(() => {
      expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument();
    });
  });

  it.each([null, ""])("keeps Health Check interactive without a token (%s)", async (token) => {
    const user = userEvent.setup();
    render(<AgentsPanel accessToken={token} userRole="Admin" />);
    const toggle = screen.getByRole("switch");
    await user.click(toggle);
    expect(toggle).toBeChecked();
    await user.click(toggle);
    expect(toggle).not.toBeChecked();
    expect(networking.getAgentsList).not.toHaveBeenCalled();
  });

  it("should clear the loading state when there is no access token rather than skeleton forever", async () => {
    render(<AgentsPanel accessToken={null} userRole="Admin" />);
    await waitFor(() => {
      expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument();
    });
    expect(screen.getByText("No agents yet")).toBeInTheDocument();
    expect(networking.getAgentsList).not.toHaveBeenCalled();
  });

  it("should not show rows fetched with a previous access token after the token changes", async () => {
    const agentFor = (name: string) => ({
      agent_id: `id-${name}`,
      agent_name: name,
      litellm_params: { model: "gpt-4" },
      spend: 0,
      keys: [],
    });
    let resolveSecond: (value: { agents: ReturnType<typeof agentFor>[] }) => void = () => {};
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [agentFor("first-token-agent")] })
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveSecond = resolve;
          }),
      );

    const { rerender } = render(<AgentsPanel accessToken="token-a" userRole="Admin" />);
    expect(await screen.findByText("first-token-agent")).toBeInTheDocument();

    rerender(<AgentsPanel accessToken="token-b" userRole="Admin" />);

    // the previous token's rows must not linger while the new token loads
    expect(screen.queryByText("first-token-agent")).not.toBeInTheDocument();
    expect(screen.getAllByTestId("skeleton-row").length).toBeGreaterThan(0);

    await act(async () => {
      resolveSecond({ agents: [agentFor("second-token-agent")] });
    });
    expect(await screen.findByText("second-token-agent")).toBeInTheDocument();
  });

  it("should drop previous rows when the fetch for a new token fails", async () => {
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({
        agents: [
          { agent_id: "stale", agent_name: "Stale Agent", litellm_params: { model: "gpt-4" }, spend: 0, keys: [] },
        ],
      })
      .mockRejectedValueOnce(new Error("unauthorized"));

    const { rerender } = render(<AgentsPanel accessToken="token-a" userRole="Admin" />);
    expect(await screen.findByText("Stale Agent")).toBeInTheDocument();

    rerender(<AgentsPanel accessToken="token-b" userRole="Admin" />);

    await waitFor(() => {
      expect(screen.getByText("No agents yet")).toBeInTheDocument();
    });
    expect(screen.queryByText("Stale Agent")).not.toBeInTheDocument();
  });

  it("should ignore a superseded response so it cannot overwrite the current token's rows", async () => {
    let resolveFirst: (value: {
      agents: { agent_id: string; agent_name: string; litellm_params: { model: string }; spend: number; keys: [] }[];
    }) => void = () => {};
    vi.mocked(networking.getAgentsList)
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveFirst = resolve;
          }),
      )
      .mockResolvedValueOnce({
        agents: [
          { agent_id: "current", agent_name: "Current Agent", litellm_params: { model: "gpt-4" }, spend: 0, keys: [] },
        ],
      });

    const { rerender } = render(<AgentsPanel accessToken="token-a" userRole="Admin" />);
    rerender(<AgentsPanel accessToken="token-b" userRole="Admin" />);

    expect(await screen.findByText("Current Agent")).toBeInTheDocument();

    // the slow token-a response lands last and must be discarded
    await act(async () => {
      resolveFirst({
        agents: [
          { agent_id: "stale", agent_name: "Superseded Agent", litellm_params: { model: "gpt-4" }, spend: 0, keys: [] },
        ],
      });
    });

    expect(screen.queryByText("Superseded Agent")).not.toBeInTheDocument();
    expect(screen.getByText("Current Agent")).toBeInTheDocument();
  });

  it("should keep rows visible during a health-check refetch instead of re-showing the skeleton", async () => {
    const user = userEvent.setup();
    const agents = [
      {
        agent_id: "agent-1",
        agent_name: "Stable Agent",
        litellm_params: { model: "gpt-4" },
        spend: 0,
        keys: [],
      },
    ];
    let resolveRefetch: (value: { agents: typeof agents }) => void = () => {};
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents })
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveRefetch = resolve;
          }),
      );

    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(await screen.findByText("Stable Agent")).toBeInTheDocument();

    await user.click(screen.getByRole("switch"));

    expect(screen.getByText("Stable Agent")).toBeInTheDocument();
    expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument();

    await act(async () => {
      resolveRefetch({ agents });
    });
  });
});
