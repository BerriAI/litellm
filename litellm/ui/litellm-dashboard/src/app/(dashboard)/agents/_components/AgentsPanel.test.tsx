import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { effectiveSessionRole, isViewOnlySessionRole } from "@/utils/roles";
import { act, render as renderBare, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import AgentsPanel from "./AgentsPanel";
import * as networking from "@/components/networking";

vi.mock("@/components/networking", () => ({
  getAgentsList: vi.fn().mockResolvedValue({ agents: [] }),
  deleteAgentCall: vi.fn().mockResolvedValue({}),
  listChangeRequestsCall: vi.fn().mockResolvedValue(null),
  decideChangeRequestCall: vi.fn().mockResolvedValue({}),
}));

vi.mock("./add_agent_form", () => ({
  default: () => <div data-testid="add-agent-form" />,
}));

vi.mock("./agent_info", () => ({
  default: () => <div data-testid="agent-info" />,
}));

const render = (ui: React.ReactElement) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return renderBare(ui, {
    wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  });
};

describe("AgentsPanel", () => {
  beforeEach(() => {
    // mockReset (not mockClear) so an unconsumed *Once queue cannot leak into the next test
    vi.mocked(networking.getAgentsList).mockReset().mockResolvedValue({ agents: [] });
    vi.mocked(networking.deleteAgentCall).mockReset().mockResolvedValue({});
    vi.mocked(networking.listChangeRequestsCall).mockReset().mockResolvedValue(null);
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

  describe("health check and the approver queue", () => {
    const refundBot = { agent_id: "agent-1", agent_name: "refund-bot", litellm_params: {}, spend: 0, keys: [] };
    const renameProposal = {
      id: "cr-1",
      resource_type: "agent",
      resource_id: "agent-1",
      made_from: 1,
      out_of_date: false,
      status: "proposed" as const,
      version: null,
      config: { agent_name: "refund-bot-v2" },
      team_id: "team-1",
      created_by: "alice",
      decided_by: null,
      note: null,
      created_at: "2026-12-01T10:00:00Z",
      decided_at: null,
    };

    it("keeps calling a proposed change to an unreachable agent an update while health check is on", async () => {
      vi.mocked(networking.getAgentsList).mockImplementation(async (_token, healthCheck) => ({
        agents: healthCheck ? [] : [refundBot],
      }));
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([renameProposal]);
      const user = userEvent.setup();
      render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
      expect(await screen.findByText("Update")).toBeInTheDocument();

      await user.click(screen.getByRole("switch"));

      expect(await screen.findByText("No agents yet")).toBeInTheDocument();
      expect(screen.getByText("Update")).toBeInTheDocument();
      expect(screen.queryByText("New agent")).not.toBeInTheDocument();
    });

    it("tells an update from a new agent once a refetch succeeds after the first load failed", async () => {
      vi.mocked(networking.getAgentsList)
        .mockRejectedValueOnce(new Error("agents are down"))
        .mockResolvedValue({ agents: [refundBot] });
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([renameProposal]);
      vi.spyOn(console, "error").mockImplementation(() => undefined);
      const user = userEvent.setup();
      render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
      expect(await screen.findByText("refund-bot-v2")).toBeInTheDocument();
      await waitFor(() => expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument());
      expect(screen.queryByText("Update")).not.toBeInTheDocument();

      await user.click(screen.getByRole("switch"));

      expect(await screen.findByText("Update")).toBeInTheDocument();
    });

    it("ignores a health check that finishes after the session changes", async () => {
      const pending = Promise.withResolvers<{ agents: (typeof refundBot)[] }>();
      vi.mocked(networking.getAgentsList).mockImplementation(async (token, healthCheck) => {
        if (healthCheck) return pending.promise;
        return { agents: token === "token-a" ? [refundBot] : [] };
      });
      const user = userEvent.setup();
      const { rerender } = render(<AgentsPanel accessToken="token-a" userRole="Admin" />);
      expect(await screen.findByText("refund-bot")).toBeInTheDocument();
      await user.click(screen.getByRole("switch"));
      await waitFor(() => expect(networking.getAgentsList).toHaveBeenCalledWith("token-a", true));

      rerender(<AgentsPanel accessToken="token-b" userRole="Admin" />);
      expect(await screen.findByText("No agents yet")).toBeInTheDocument();
      await act(async () => pending.resolve({ agents: [refundBot] }));

      expect(screen.queryByText("refund-bot")).not.toBeInTheDocument();
    });

    it("drops the health-checked rows of a previous token when the token changes", async () => {
      const otherBot = { ...refundBot, agent_id: "agent-2", agent_name: "invoice-bot" };
      vi.mocked(networking.getAgentsList).mockImplementation(async (token, healthCheck) => {
        if (token === "token-b") return { agents: [otherBot] };
        return { agents: healthCheck ? [] : [refundBot] };
      });
      const user = userEvent.setup();
      const { rerender } = render(<AgentsPanel accessToken="token-a" userRole="Admin" />);
      expect(await screen.findByText("refund-bot")).toBeInTheDocument();
      await user.click(screen.getByRole("switch"));
      expect(await screen.findByText("No agents yet")).toBeInTheDocument();

      rerender(<AgentsPanel accessToken="token-b" userRole="Admin" />);

      expect(await screen.findByText("invoice-bot")).toBeInTheDocument();
    });
  });

  it("should list the proposed agent changes for an admin when change requests are on", async () => {
    const proposal = (id: string, name: string, createdBy: string) => ({
      id,
      resource_type: "agent",
      resource_id: `agent-${id}`,
      made_from: 0,
      out_of_date: false,
      status: "proposed" as const,
      version: null,
      config: { agent_name: name },
      team_id: "team-1",
      created_by: createdBy,
      decided_by: null,
      note: null,
      created_at: "2026-12-01T10:00:00Z",
      decided_at: null,
    });
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([
      proposal("one", "refund-bot", "alice"),
      proposal("two", "invoice-bot", "bob"),
    ]);

    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    expect(await screen.findByText("Proposed agent changes")).toBeInTheDocument();
    expect(screen.getByText("refund-bot")).toBeInTheDocument();
    expect(screen.getByText("invoice-bot")).toBeInTheDocument();
    expect(networking.listChangeRequestsCall).toHaveBeenCalledWith("test-token", "proposed");
  });

  describe("deciding a proposal", () => {
    const proposalBy = (createdBy: string) => ({
      id: "cr-1",
      resource_type: "agent",
      resource_id: "agent-1",
      made_from: 1,
      out_of_date: false,
      status: "proposed" as const,
      version: null,
      config: { agent_name: "refund-bot" },
      team_id: "team-1",
      created_by: createdBy,
      decided_by: null,
      note: null,
      created_at: "2026-12-01T10:00:00Z",
      decided_at: null,
    });
    const review = async (userRole: string, createdBy = "alice", userId = "admin-1") => {
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([proposalBy(createdBy)]);
      const user = userEvent.setup();
      render(<AgentsPanel accessToken="test-token" userRole={userRole} userId={userId} />);
      await user.click(await screen.findByRole("button", { name: "Review refund-bot" }));
      return user;
    };

    it.each(["proxy_admin", "Admin"])("offers Deploy and Reject to the %s on someone else's proposal", async (role) => {
      await review(role);

      expect(screen.getByRole("button", { name: "Deploy" })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Reject" })).toBeInTheDocument();
    });

    it("lets a proxy_admin_viewer session review but never decide", async () => {
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([proposalBy("alice")]);
      const user = userEvent.setup();
      render(
        <AgentsPanel
          accessToken="test-token"
          userRole={effectiveSessionRole("proxy_admin_viewer")}
          isViewOnly={isViewOnlySessionRole("proxy_admin_viewer")}
          userId="viewer-1"
        />,
      );
      await user.click(await screen.findByRole("button", { name: "Review refund-bot" }));

      expect(screen.getByText("agent_name")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Deploy" })).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();
    });

    it("never offers an admin a decision on their own proposal", async () => {
      await review("proxy_admin", "admin-1");

      expect(screen.getByText("agent_name")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Deploy" })).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();
    });

    it("reloads the queue and the agents after a decision", async () => {
      const user = await review("proxy_admin");
      const queueLoads = vi.mocked(networking.listChangeRequestsCall).mock.calls.length;
      const agentLoads = vi.mocked(networking.getAgentsList).mock.calls.length;
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);

      await user.click(screen.getByRole("button", { name: "Deploy" }));

      expect(networking.decideChangeRequestCall).toHaveBeenCalledWith("test-token", "cr-1", {
        deploy: true,
        note: undefined,
      });
      expect(await screen.findByText("No proposed changes.")).toBeInTheDocument();
      expect(vi.mocked(networking.listChangeRequestsCall).mock.calls.length).toBeGreaterThan(queueLoads);
      expect(vi.mocked(networking.getAgentsList).mock.calls.length).toBeGreaterThan(agentLoads);
    });
  });

  it("should render no change-request controls when the proxy answers 404", async () => {
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    await waitFor(() => {
      expect(networking.listChangeRequestsCall).toHaveBeenCalled();
    });
    expect(screen.queryByText("Proposed agent changes")).not.toBeInTheDocument();
  });

  it("should not ask for change requests on behalf of a view-only user", () => {
    render(<AgentsPanel accessToken="test-token" userRole="Internal Viewer" />);

    expect(networking.listChangeRequestsCall).not.toHaveBeenCalled();
  });
});
