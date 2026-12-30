import React from "react";
import { act, screen, waitFor, within } from "@testing-library/react";
import { renderWithProviders } from "@/../tests/test-utils";
import userEvent from "@testing-library/user-event";
import type { OnUrlUpdateFunction } from "nuqs/adapters/testing";
import { describe, it, expect, vi, beforeEach } from "vitest";
import AgentsPanel from "./AgentsPanel";
import { toAgent } from "@/components/agents/types";
import * as networking from "@/components/networking";

// The adapter's reset also runs on later renders, where it can drop a filter change.
const render: typeof renderWithProviders = (ui, options) =>
  renderWithProviders(ui, { resetUrlUpdateQueueOnMount: false, ...options });

const uiConfig = vi.hoisted(() => ({ agent_discovery_enabled: false }));
const configLoading = vi.hoisted(() => ({ current: false }));
vi.mock("@/app/(dashboard)/hooks/uiConfig/useUIConfig", () => ({
  useUIConfig: () => ({ data: configLoading.current ? undefined : uiConfig, isLoading: configLoading.current }),
}));

type DiscoveredProps = {
  canWrite: boolean;
  agents: { agent_name: string }[];
  onOpenAgent: (agentId: string) => void;
};

vi.mock("./DiscoveredAgents", () => ({
  DiscoveredAgents: ({ canWrite, agents, onOpenAgent }: DiscoveredProps) => (
    <>
      <div>{canWrite ? "Cloud inventory" : "Read-only cloud inventory"}</div>
      <div>Linkable: {agents.map((a) => a.agent_name).join()}</div>
      <button onClick={() => onOpenAgent("agent-1")}>Open match</button>
    </>
  ),
}));

vi.mock("@/components/networking", () => ({
  getAgentsList: vi.fn().mockResolvedValue({ agents: [] }),
  deleteAgentCall: vi.fn().mockResolvedValue({}),
}));

vi.mock("./add_agent_form", () => ({
  default: () => <div data-testid="add-agent-form" />,
}));

vi.mock("./AgentChanges", () => ({
  default: ({ onDeployed }: { onDeployed: (agentId: string) => void }) => (
    <button onClick={() => onDeployed("agent-1")}>Deploy</button>
  ),
}));

vi.mock("./agent_info", () => ({
  default: () => <div data-testid="agent-info" />,
}));

describe("AgentsPanel", () => {
  beforeEach(() => {
    uiConfig.agent_discovery_enabled = false;
    configLoading.current = false;
    // mockReset (not mockClear) so an unconsumed *Once queue cannot leak into the next test
    vi.mocked(networking.getAgentsList).mockReset().mockResolvedValue({ agents: [] });
    vi.mocked(networking.deleteAgentCall).mockReset().mockResolvedValue({});
  });

  it.each([
    ["proxy_admin", false, "Cloud inventory"],
    ["Admin", true, "Read-only cloud inventory"],
  ])(
    "switches %s (view only: %s) between registered and discovered agents",
    async (userRole, isViewOnly, inventory) => {
      uiConfig.agent_discovery_enabled = true;
      const user = userEvent.setup();
      render(<AgentsPanel accessToken="test-token" userRole={userRole} isViewOnly={isViewOnly} />);
      await user.click(await screen.findByRole("tab", { name: /^Discovered/ }));
      expect(await screen.findByText(inventory)).toBeVisible();
      expect(screen.queryByRole("switch")).not.toBeInTheDocument();
      await user.click(screen.getByRole("tab", { name: "Registered" }));
      expect(await screen.findByRole("switch")).toBeVisible();
    },
  );

  it("still links agents the health check hid", async () => {
    uiConfig.agent_discovery_enabled = true;
    const fields = {
      agent_id: "agent-1",
      agent_name: "billing-assistant",
      litellm_params: {},
      agent_card_params: {},
      enabled: true,
      execution_mode: "autonomous",
      identity_managed: false,
      jwt_auth_configured: false,
    } as const;
    const billing = toAgent(fields);
    vi.mocked(networking.getAgentsList).mockImplementation(async (_, healthCheck) => ({
      agents: healthCheck ? [] : [billing],
    }));
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />);
    await user.click(await screen.findByRole("switch"));
    await waitFor(() => expect(screen.queryByText("billing-assistant")).not.toBeInTheDocument());
    await user.click(screen.getByRole("tab", { name: /^Discovered/ }));
    expect(await screen.findByText("Linkable: billing-assistant")).toBeVisible();
  });

  it("keeps change requests on the registered view when discovery is on too", async () => {
    uiConfig.agent_discovery_enabled = true;
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" proposerId="sam" />);
    expect(await screen.findByRole("button", { name: "Deploy" })).toBeVisible();
    await user.click(screen.getByRole("tab", { name: /^Discovered/ }));
    expect(await screen.findByText("Cloud inventory")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Deploy" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Registered" }));
    expect(await screen.findByRole("button", { name: "Deploy" })).toBeVisible();
  });

  it("opens a discovered link without showing the registered agents first", async () => {
    uiConfig.agent_discovery_enabled = true;
    configLoading.current = true;
    const panel = <AgentsPanel accessToken="test-token" userRole="proxy_admin" />;
    const { rerender } = render(panel, { searchParams: "?discovered=true" });
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenCalled());
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(screen.queryByText("Add New Agent")).not.toBeInTheDocument();
    configLoading.current = false;
    rerender(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />);
    expect(await screen.findByText("Cloud inventory")).toBeVisible();
  });

  it("returns to the agent list after leaving an open agent for the discovered view", async () => {
    uiConfig.agent_discovery_enabled = true;
    const billing: Parameters<typeof toAgent>[0] = {
      agent_id: "agent-1",
      agent_name: "Billing",
      litellm_params: { model: "gpt-4" },
      agent_card_params: {},
      enabled: true,
      execution_mode: "autonomous",
      identity_managed: false,
      jwt_auth_configured: false,
    };
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [toAgent(billing)] });
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />);
    await user.click(await screen.findByRole("button", { name: "agent-1" }));
    expect(await screen.findByTestId("agent-info")).toBeVisible();
    await user.click(screen.getByRole("tab", { name: /^Discovered/ }));
    await user.click(await screen.findByRole("tab", { name: "Registered" }));
    expect(await screen.findByRole("table")).toBeVisible();
    expect(screen.queryByTestId("agent-info")).not.toBeInTheDocument();
  });

  it.each([
    ["the flag is off", false, "proxy_admin"],
    ["the user is not an administrator", true, "internal_user"],
  ])("hides discovery when %s", async (_, enabled, userRole) => {
    uiConfig.agent_discovery_enabled = enabled;
    render(<AgentsPanel accessToken="test-token" userRole={userRole} />, { searchParams: "?discovered=true" });
    expect(await screen.findByRole("switch")).toBeVisible();
    expect(screen.queryByRole("tab")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Discovered|Registered/ })).not.toBeInTheDocument();
    expect(screen.queryByText("Cloud inventory")).not.toBeInTheDocument();
  });

  it("opens a matched agent on the Registered tab", async () => {
    uiConfig.agent_discovery_enabled = true;
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />, { searchParams: "?discovered=true" });
    await user.click(await screen.findByRole("button", { name: "Open match" }));
    expect(await screen.findByTestId("agent-info")).toBeVisible();
    expect(screen.getByRole("tab", { name: "Registered" })).toHaveAttribute("aria-selected", "true");
  });

  it("keeps the chosen tab in the URL", async () => {
    uiConfig.agent_discovery_enabled = true;
    const user = userEvent.setup();
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />, { onUrlUpdate });
    expect(screen.getByRole("tab", { name: "Registered" })).toHaveAttribute("aria-selected", "true");
    await user.click(screen.getByRole("tab", { name: /^Discovered/ }));
    expect(onUrlUpdate.mock.lastCall?.[0].queryString).toBe("?discovered=true");
    expect(screen.getByRole("tab", { name: /^Discovered.*Beta$/ })).toHaveAttribute("aria-selected", "true");
    await user.click(screen.getByRole("tab", { name: "Registered" }));
    expect(onUrlUpdate.mock.lastCall?.[0].queryString).toBe("");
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

  it("closes the page of an agent once a change to it is deployed", async () => {
    vi.mocked(networking.getAgentsList).mockResolvedValue({
      agents: [{ agent_id: "agent-1", agent_name: "Invoice reader", litellm_params: {} }],
    } as never);
    render(<AgentsPanel accessToken="test-token" userRole="Admin" proposerId="sam" />);
    await userEvent.click(await screen.findByText("agent-1"));

    await userEvent.click(screen.getByRole("button", { name: "Deploy" }));

    expect(screen.queryByTestId("agent-info")).not.toBeInTheDocument();
  });
});
