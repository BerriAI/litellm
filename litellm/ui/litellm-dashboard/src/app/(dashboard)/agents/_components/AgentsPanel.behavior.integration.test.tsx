import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { effectiveSessionRole, isViewOnlySessionRole } from "@/utils/roles";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { jsonResponse } from "../../../../../tests/test-utils";
import { act, fireEvent, render as renderBare, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import AgentsPanel from "./AgentsPanel";
import type { Agent } from "@/components/agents/types";
import * as networking from "@/components/networking";
import type { Team } from "@/components/key_team_helpers/key_list";

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  getAgentInfo: vi.fn(),
  getAgentCreateMetadata: vi.fn().mockResolvedValue([]),
  getAgentsList: vi.fn().mockResolvedValue({ agents: [] }),
  patchAgentCall: vi.fn(),
  deleteAgentCall: vi.fn().mockResolvedValue({}),
  listChangeRequestsCall: vi.fn().mockResolvedValue(null),
  proposeAgentChangeCall: vi.fn(),
  withdrawChangeRequestCall: vi.fn(),
  getGuardrailsList: vi.fn(async () => ({ guardrails: [] })),
  decideChangeRequestCall: vi.fn().mockResolvedValue({}),
}));

const team = { team_id: "team-1", team_alias: "Platform" } as Team;

const render = (ui: React.ReactElement) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return renderBare(ui, {
    wrapper: ({ children }) => (
      <NuqsTestingAdapter>
        <QueryClientProvider client={client}>{children}</QueryClientProvider>
      </NuqsTestingAdapter>
    ),
  });
};

const refundBot: Agent = {
  agent_id: "agent-1",
  agent_name: "refund-bot",
  agent_card_params: {},
  litellm_params: {},
  enabled: true,
  execution_mode: "autonomous",
  identity_managed: false,
  jwt_auth_configured: false,
  object_permission: null,
  spend: 0,
  keys: [],
};

describe("AgentsPanel", () => {
  beforeEach(() => {
    // mockReset (not mockClear) so an unconsumed *Once queue cannot leak into the next test
    vi.mocked(networking.getAgentsList).mockReset().mockResolvedValue({ agents: [] });
    vi.mocked(networking.patchAgentCall).mockReset();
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
          ...refundBot,
          agent_id: "agent-with-key",
          agent_name: "Keyed Agent",
          litellm_params: { model: "gpt-4" },
          spend: 0,
          keys: [{ token: "hash-aaa", key_alias: "primary", key_name: "test-key" }],
        },
        {
          ...refundBot,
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

  it("restores the full list when disabling Health Check even if the refresh fails", async () => {
    const user = userEvent.setup();
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [refundBot] })
      .mockResolvedValueOnce({ agents: [] })
      .mockRejectedValueOnce(new Error("unavailable"));
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(await screen.findByText(refundBot.agent_name)).toBeVisible();

    await user.click(screen.getByRole("switch"));
    expect(await screen.findByText("No agents yet")).toBeVisible();
    await user.click(screen.getByRole("switch"));

    expect(screen.getByRole("switch")).not.toBeChecked();
    expect(await screen.findByText(refundBot.agent_name)).toBeVisible();
    expect(networking.getAgentsList).toHaveBeenLastCalledWith("test-token", false);
  });

  it("requests one list per health toggle when change requests are off", async () => {
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    await waitFor(() => {
      expect(networking.getAgentsList).toHaveBeenCalledWith("test-token", false);
    });

    await user.click(screen.getByRole("switch"));

    await waitFor(() => {
      expect(networking.getAgentsList).toHaveBeenLastCalledWith("test-token", true);
    });
    await user.click(screen.getByRole("switch"));
    expect(vi.mocked(networking.getAgentsList).mock.calls.map(([, health]) => health)).toEqual([false, true, false]);
    expect(networking.listChangeRequestsCall).toHaveBeenCalledTimes(1);
  });

  it.each([false, true])("filters loaded rows by ID when old names reappear with queue enabled %s", async (enabled) => {
    if (enabled) vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);
    const user = userEvent.setup();
    const offline = { ...refundBot, agent_id: "offline", agent_name: "offline-bot" };
    const removed = { ...refundBot, agent_id: "removed", agent_name: "removed-bot" };
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [refundBot, offline] })
      .mockResolvedValue({ agents: [{ ...refundBot, agent_name: "old-name" }, removed] });
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(await screen.findByText("offline-bot")).toBeVisible();

    await user.click(screen.getByRole("switch"));
    await waitFor(() => expect(screen.queryByText("offline-bot")).not.toBeInTheDocument());
    expect(screen.getByText("refund-bot")).toBeVisible();
    expect(screen.queryByText("removed-bot")).not.toBeInTheDocument();
    expect(screen.queryByText("old-name")).not.toBeInTheDocument();
  });

  it("refreshes the full list before filtering after a delete with health checks on", async () => {
    const user = userEvent.setup();
    const added = { ...refundBot, agent_id: "added", agent_name: "new-bot" };
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [refundBot] })
      .mockResolvedValueOnce({ agents: [refundBot] })
      .mockImplementation(async (_, healthy) => ({ agents: healthy ? [refundBot, added] : [added] }));
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(await screen.findByText("refund-bot")).toBeVisible();

    await user.click(screen.getByRole("switch"));
    await user.click(screen.getByTestId("agent-actions-agent-1"));
    await user.click(await screen.findByTestId("agent-action-delete"));
    await user.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: /^delete$/i }));

    expect(await screen.findByText("new-bot")).toBeVisible();
    expect(screen.queryByText("refund-bot")).not.toBeInTheDocument();
    expect(screen.getByRole("switch")).toBeChecked();
  });

  it("keeps a saved name when Health Check overlaps the save refresh", async () => {
    vi.stubGlobal("fetch", async () => jsonResponse([]));
    try {
      const user = userEvent.setup();
      const saved = { ...refundBot, agent_name: "saved-bot" };
      const refresh = Promise.withResolvers<{ agents: Agent[] }>();
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);
      vi.mocked(networking.getAgentInfo).mockResolvedValue(refundBot);
      vi.mocked(networking.patchAgentCall).mockResolvedValue(saved);
      vi.mocked(networking.getAgentsList)
        .mockResolvedValueOnce({ agents: [refundBot] })
        .mockReturnValueOnce(refresh.promise)
        .mockResolvedValue({ agents: [refundBot] });
      render(<AgentsPanel accessToken="test-token" userRole="proxy_admin" />);
      await user.click(await screen.findByRole("button", { name: "agent-1" }));
      await user.click(await screen.findByRole("tab", { name: "Settings" }));
      await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
      fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "saved-bot" } });
      await user.click(screen.getByRole("button", { name: "Save Changes" }));
      await user.click(await screen.findByRole("button", { name: "Back to Agents" }));
      await user.click(screen.getByRole("switch"));
      await act(async () => refresh.resolve({ agents: [saved] }));
      expect(await screen.findByText("saved-bot")).toBeVisible();
      expect(screen.queryByText("refund-bot")).not.toBeInTheDocument();
      const toggle = screen.getByRole("switch");
      await user.click(toggle);
      expect(toggle).toBeChecked();
      expect(screen.getByText("saved-bot")).toBeVisible();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("keeps loaded agents visible while the first health result is pending", async () => {
    const health = Promise.withResolvers<{ agents: Agent[] }>();
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [refundBot] })
      .mockReturnValueOnce(health.promise);
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(await screen.findByText("refund-bot")).toBeInTheDocument();

    await user.click(screen.getByRole("switch"));
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenLastCalledWith("test-token", true));
    expect(networking.getAgentsList).toHaveBeenCalledTimes(2);
    expect(screen.getByText("refund-bot")).toBeInTheDocument();

    await act(async () => health.resolve({ agents: [refundBot] }));
  });

  it("keeps loaded agents visible when another refresh replaces the pending health read", async () => {
    const firstHealth = Promise.withResolvers<{ agents: Agent[] }>();
    const nextHealth = Promise.withResolvers<{ agents: Agent[] }>();
    const doomed = { ...refundBot, agent_id: "doomed", agent_name: "doomed-bot" };
    const other = { ...refundBot, agent_id: "other", agent_name: "other-bot" };
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [doomed, other] })
      .mockReturnValueOnce(firstHealth.promise)
      .mockResolvedValueOnce({ agents: [other] })
      .mockReturnValueOnce(nextHealth.promise);
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
    expect(await screen.findByText("other-bot")).toBeInTheDocument();

    await user.click(screen.getByRole("switch"));
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenLastCalledWith("test-token", true));
    await user.click(screen.getByTestId("agent-actions-doomed"));
    await user.click(await screen.findByTestId("agent-action-delete"));
    await screen.findByText(/are you sure you want to delete agent: doomed-bot\?/i);
    await user.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: /^delete$/i }));
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenLastCalledWith("test-token", true));
    expect(vi.mocked(networking.getAgentsList).mock.calls.map(([, health]) => health)).toEqual([
      false,
      true,
      false,
      true,
    ]);
    expect(screen.getByText("other-bot")).toBeInTheDocument();

    await act(async () => {
      nextHealth.resolve({ agents: [other] });
      firstHealth.resolve({ agents: [doomed, other] });
    });
    expect(screen.queryByText("doomed-bot")).not.toBeInTheDocument();
  });

  it("shows the full list after health check is disabled even when its refresh fails", async () => {
    const other = { ...refundBot, agent_id: "agent-2", agent_name: "other-bot" };
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [refundBot, other] })
      .mockResolvedValueOnce({ agents: [refundBot] })
      .mockRejectedValueOnce(new Error("Unavailable"));
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    expect(await screen.findByText("other-bot")).toBeInTheDocument();
    await user.click(screen.getByRole("switch"));
    await waitFor(() => expect(screen.queryByText("other-bot")).not.toBeInTheDocument());
    await user.click(screen.getByRole("switch"));
    expect(await screen.findByText("other-bot")).toBeInTheDocument();
  });

  it("turns health check off without hiding agents when the health read fails", async () => {
    const other = { ...refundBot, agent_id: "agent-2", agent_name: "other-bot" };
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [refundBot, other] })
      .mockRejectedValueOnce(new Error("Unavailable"));
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    expect(await screen.findByText("other-bot")).toBeInTheDocument();
    const healthCheck = screen.getByRole("switch");
    await user.click(healthCheck);
    await waitFor(() => expect(healthCheck).not.toBeChecked());
    expect(screen.getByText("other-bot")).toBeInTheDocument();
  });

  it("uses the health result when the first full refresh fails", async () => {
    const initial = Promise.withResolvers<{ agents: Agent[] }>();
    const other = { ...refundBot, agent_id: "agent-2", agent_name: "other-bot" };
    const stale = { ...refundBot, agent_name: "old-name" };
    const removed = { ...refundBot, agent_id: "removed", agent_name: "removed-bot" };
    vi.mocked(networking.getAgentsList)
      .mockReturnValueOnce(initial.promise)
      .mockRejectedValueOnce(new Error("Unavailable"))
      .mockResolvedValueOnce({ agents: [stale, removed] });
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    await user.click(screen.getByRole("switch"));
    await waitFor(() =>
      expect(vi.mocked(networking.getAgentsList).mock.calls.map(([, healthy]) => healthy)).toEqual([
        false,
        false,
        true,
      ]),
    );
    await act(async () => initial.resolve({ agents: [refundBot, other] }));
    expect(await screen.findByText("refund-bot")).toBeInTheDocument();
    expect(screen.queryByText("old-name")).not.toBeInTheDocument();
    expect(screen.queryByText("removed-bot")).not.toBeInTheDocument();
    expect(screen.queryByText("other-bot")).not.toBeInTheDocument();
  });

  it("keeps agents hidden until the first health result arrives", async () => {
    const initial = Promise.withResolvers<{ agents: Agent[] }>();
    const health = Promise.withResolvers<{ agents: Agent[] }>();
    const other = { ...refundBot, agent_id: "agent-2", agent_name: "other-bot" };
    vi.mocked(networking.getAgentsList)
      .mockReturnValueOnce(initial.promise)
      .mockResolvedValueOnce({ agents: [refundBot, other] })
      .mockReturnValueOnce(health.promise);
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    await user.click(screen.getByRole("switch"));
    await waitFor(() =>
      expect(vi.mocked(networking.getAgentsList).mock.calls.map(([, healthy]) => healthy)).toEqual([
        false,
        false,
        true,
      ]),
    );
    await act(async () => initial.resolve({ agents: [refundBot, other] }));
    expect(screen.queryByText("refund-bot")).not.toBeInTheDocument();
    expect(screen.queryByText("other-bot")).not.toBeInTheDocument();

    await act(async () => health.resolve({ agents: [refundBot] }));
    expect(await screen.findByText("refund-bot")).toBeInTheDocument();
    expect(screen.queryByText("other-bot")).not.toBeInTheDocument();
  });

  it("keeps health fallback rows visible while the full list is unavailable", async () => {
    const initial = Promise.withResolvers<{ agents: Agent[] }>();
    vi.mocked(networking.getAgentsList)
      .mockReturnValueOnce(initial.promise)
      .mockRejectedValueOnce(new Error("Unavailable"))
      .mockResolvedValueOnce({ agents: [refundBot] })
      .mockRejectedValueOnce(new Error("Unavailable"))
      .mockRejectedValueOnce(new Error("Unavailable"))
      .mockRejectedValueOnce(new Error("Unavailable"));
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    const healthCheck = screen.getByRole("switch");
    await user.click(healthCheck);
    await waitFor(() =>
      expect(vi.mocked(networking.getAgentsList).mock.calls.map(([, healthy]) => healthy)).toEqual([
        false,
        false,
        true,
      ]),
    );
    await act(async () => initial.reject(new Error("Unavailable")));
    expect(await screen.findByText("refund-bot")).toBeInTheDocument();
    await user.click(healthCheck);
    await waitFor(() =>
      expect(vi.mocked(networking.getAgentsList).mock.calls.map(([, healthy]) => healthy)).toEqual([
        false,
        false,
        true,
        false,
      ]),
    );
    expect(screen.getByText("refund-bot")).toBeInTheDocument();

    await user.click(healthCheck);
    await waitFor(() => expect(healthCheck).not.toBeChecked());
    await waitFor(() =>
      expect(vi.mocked(networking.getAgentsList).mock.calls.map(([, healthy]) => healthy)).toEqual([
        false,
        false,
        true,
        false,
        false,
        true,
      ]),
    );
    expect(screen.getByText("refund-bot")).toBeInTheDocument();
  });

  it("shows a late full list after health filtering is disabled", async () => {
    const initial = Promise.withResolvers<{ agents: Agent[] }>();
    const refreshedHealth = Promise.withResolvers<{ agents: Agent[] }>();
    const other = { ...refundBot, agent_id: "agent-2", agent_name: "other-bot" };
    vi.mocked(networking.getAgentsList)
      .mockReturnValueOnce(initial.promise)
      .mockRejectedValueOnce(new Error("Unavailable"))
      .mockResolvedValueOnce({ agents: [refundBot] })
      .mockRejectedValueOnce(new Error("Unavailable"))
      .mockReturnValueOnce(refreshedHealth.promise);
    const user = userEvent.setup();
    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    const healthCheck = screen.getByRole("switch");
    await user.click(healthCheck);
    await waitFor(() => expect(healthCheck).toBeChecked());
    await user.click(healthCheck);
    await waitFor(() => expect(healthCheck).not.toBeChecked());
    await act(async () => initial.resolve({ agents: [refundBot, other] }));

    expect(await screen.findByText("other-bot")).toBeInTheDocument();
    await user.click(healthCheck);
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenLastCalledWith("test-token", true));
    expect(screen.getByText("other-bot")).toBeInTheDocument();

    await act(async () => refreshedHealth.resolve({ agents: [refundBot] }));
    await waitFor(() => expect(screen.queryByText("other-bot")).not.toBeInTheDocument());
  });

  it("should delete an agent through the ⋯ menu and confirm modal, then refetch", async () => {
    const user = userEvent.setup();
    vi.mocked(networking.getAgentsList).mockResolvedValue({
      agents: [
        {
          ...refundBot,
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

  it("does not start a health refresh without an access token", async () => {
    const user = userEvent.setup();
    render(<AgentsPanel accessToken={null} userRole="Admin" />);
    const toggle = await screen.findByRole("switch");
    await user.click(toggle);

    expect(toggle).not.toBeChecked();
    expect(toggle).toBeEnabled();
    expect(networking.getAgentsList).not.toHaveBeenCalled();
  });

  it("should not show rows fetched with a previous access token after the token changes", async () => {
    const agentFor = (name: string): Agent => ({
      ...refundBot,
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
          {
            ...refundBot,
            agent_id: "stale",
            agent_name: "Stale Agent",
            litellm_params: { model: "gpt-4" },
            spend: 0,
            keys: [],
          },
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
    let resolveFirst: (value: { agents: Agent[] }) => void = () => {};
    vi.mocked(networking.getAgentsList)
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveFirst = resolve;
          }),
      )
      .mockResolvedValueOnce({
        agents: [
          {
            ...refundBot,
            agent_id: "current",
            agent_name: "Current Agent",
            litellm_params: { model: "gpt-4" },
            spend: 0,
            keys: [],
          },
        ],
      });

    const { rerender } = render(<AgentsPanel accessToken="token-a" userRole="Admin" />);
    rerender(<AgentsPanel accessToken="token-b" userRole="Admin" />);

    expect(await screen.findByText("Current Agent")).toBeInTheDocument();

    // the slow token-a response lands last and must be discarded
    await act(async () => {
      resolveFirst({
        agents: [
          {
            ...refundBot,
            agent_id: "stale",
            agent_name: "Superseded Agent",
            litellm_params: { model: "gpt-4" },
            spend: 0,
            keys: [],
          },
        ],
      });
    });

    expect(screen.queryByText("Superseded Agent")).not.toBeInTheDocument();
    expect(screen.getByText("Current Agent")).toBeInTheDocument();
  });

  it("should keep rows visible during a health-check refetch instead of re-showing the skeleton", async () => {
    const user = userEvent.setup();
    const agents: Agent[] = [
      {
        ...refundBot,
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
    const renameProposal = {
      id: "cr-1",
      resource_type: "agent",
      resource_id: "agent-1",
      made_from: 1,
      is_create: false,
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

    it("identifies updates from the proposal even while the agent list is unavailable", async () => {
      vi.mocked(networking.getAgentsList)
        .mockRejectedValueOnce(new Error("agents are down"))
        .mockResolvedValue({ agents: [refundBot] });
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([renameProposal]);
      vi.spyOn(console, "error").mockImplementation(() => undefined);
      const user = userEvent.setup();
      render(<AgentsPanel accessToken="test-token" userRole="Admin" />);
      expect(await screen.findByText("refund-bot-v2")).toBeInTheDocument();
      await waitFor(() => expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument());
      expect(screen.getByText("Update")).toBeInTheDocument();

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

  const proposal = (id: string, name: string, createdBy: string) => ({
    id,
    resource_type: "agent",
    resource_id: `agent-${id}`,
    made_from: 0,
    is_create: true,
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

  it("should list the proposed agent changes for an admin when change requests are on", async () => {
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([
      proposal("one", "refund-bot", "alice"),
      proposal("two", "invoice-bot", "bob"),
    ]);

    render(<AgentsPanel accessToken="test-token" userRole="Admin" />);

    expect(await screen.findByText("Proposed agent changes")).toBeInTheDocument();
    expect(screen.getByText("refund-bot")).toBeInTheDocument();
    expect(screen.getByText("invoice-bot")).toBeInTheDocument();
    expect(networking.listChangeRequestsCall).toHaveBeenCalledWith("test-token", "proposed", false);
  });

  describe("team admin review", () => {
    const reviewer = { ...team, members_with_roles: [{ user_id: "ben", role: "admin" }] };
    const create = proposal("one", "support", "alice");
    const own = proposal("two", "refund", "ben");
    const show = () =>
      render(<AgentsPanel accessToken="tok" userRole="Internal User" userId="ben" teams={[reviewer]} />);

    it("keeps the current health filter when a pending withdrawal completes", async () => {
      const user = userEvent.setup();
      const withdrawal = Promise.withResolvers<networking.ChangeRequest>();
      vi.mocked(networking.withdrawChangeRequestCall).mockReturnValueOnce(withdrawal.promise);
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([own]);
      vi.mocked(networking.getAgentsList).mockImplementation(async (_, healthy) => ({
        agents: healthy ? [] : [refundBot],
      }));

      show();
      await user.click(await screen.findByRole("button", { name: "Withdraw the change to refund" }));
      await user.click(screen.getByRole("switch"));
      await waitFor(() => expect(screen.queryByText("refund-bot")).not.toBeInTheDocument());
      await act(async () => withdrawal.resolve({ ...own, status: "withdrawn" }));

      expect(screen.getByRole("switch")).toBeChecked();
      expect(screen.queryByText("refund-bot")).not.toBeInTheDocument();
    });

    it("offers only new agents from other members of the team and shows the destination", async () => {
      const user = userEvent.setup();
      const url = "https://support.example.com";
      const requests = [
        { ...create, config: { ...create.config, agent_card_params: { url } } },
        own,
        { ...proposal("three", "foreign", "alice"), team_id: "team-2" },
        { ...proposal("four", "edit", "alice"), is_create: false },
      ];
      vi.mocked(networking.listChangeRequestsCall).mockImplementation(async (_, status, mine) => {
        if (mine) return [own];
        return status === "proposed" ? requests : [];
      });

      show();
      await user.click(await screen.findByRole("button", { name: "Review support" }));

      expect(screen.getByText(/https:\/\/support.example.com/)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Deploy" })).toBeEnabled();
      expect(screen.getByRole("button", { name: "Reject" })).toBeEnabled();
      expect(screen.getByRole("button", { name: "Withdraw the change to refund" })).toBeEnabled();
      expect(screen.queryByRole("button", { name: /Review (refund|foreign|edit)/ })).not.toBeInTheDocument();
    });

    it("hides the review queue when the proxy only returns the admin's own requests", async () => {
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([own]);
      show();
      expect(await screen.findByText("refund")).toBeInTheDocument();
      expect(screen.queryByText("Proposed agent changes")).not.toBeInTheDocument();
    });

    it("allows rejection but requires a proxy admin to deploy a hidden destination", async () => {
      const user = userEvent.setup();
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([
        { ...create, config: { ...create.config, agent_card_params: { url: "REDACTED_BY_LITELM" } } },
      ]);
      show();
      await user.click(await screen.findByRole("button", { name: "Review support" }));
      expect(screen.getByRole("button", { name: "Deploy" })).toBeDisabled();
      expect(screen.getByRole("button", { name: "Reject" })).toBeEnabled();
      expect(screen.getByText(/Only a proxy admin/)).toBeInTheDocument();
    });
  });

  describe("deciding a proposal", () => {
    const liveAgent = { ...refundBot, agent_name: "billing-bot" };
    const proposalBy = (createdBy: string) => ({
      id: "cr-1",
      resource_type: "agent",
      resource_id: "agent-1",
      made_from: 1,
      is_create: false,
      out_of_date: false,
      status: "proposed" as const,
      version: null,
      config: { agent_name: "refund-bot" },
      live_config: liveAgent,
      team_id: "team-1",
      created_by: createdBy,
      decided_by: null,
      note: null,
      created_at: "2026-12-01T10:00:00Z",
      decided_at: null,
    });
    const review = async (userRole: string, createdBy = "alice", userId = "admin-1") => {
      vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [liveAgent] });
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
      vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [liveAgent] });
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

    describe("refresh after deploy", () => {
      beforeEach(() => {
        vi.mocked(networking.decideChangeRequestCall).mockClear();
        return () => {
          vi.useRealTimers();
        };
      });

      const openReview = async (
        isCreate = true,
        config: networking.ChangeRequest["config"] = { agent_name: "refund-bot" },
      ) => {
        const proposal = {
          ...proposalBy("alice"),
          is_create: isCreate,
          made_from: 0,
          config,
          live_config: isCreate ? null : refundBot,
        };
        vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([proposal]);
        const { unmount } = render(<AgentsPanel accessToken="test-token" userRole="Admin" userId="admin-1" />);
        await userEvent.click(await screen.findByRole("button", { name: "Review refund-bot" }));
        vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);
        const list = vi.mocked(networking.getAgentsList).mockClear();
        vi.useFakeTimers({ shouldAdvanceTime: true });
        const user = userEvent.setup();
        const deploy = () => user.click(screen.getByRole("button", { name: "Deploy" }));
        return { list, deploy, user, unmount };
      };

      const advance = async (ms = 60_000) => {
        await act(async () => {
          await vi.advanceTimersByTimeAsync(ms);
        });
      };

      const openCreates = async (count: number) => {
        const agents = Array.from({ length: count }, (_, i) => ({
          ...refundBot,
          agent_id: `agent-${i}`,
          agent_name: `bot-${i}`,
        }));
        const proposals = agents.map((agent) => ({
          ...proposalBy("alice"),
          id: `cr-${agent.agent_id}`,
          resource_id: agent.agent_id,
          is_create: true,
          made_from: 0,
          config: { agent_name: agent.agent_name },
          live_config: null,
        }));
        const queue = vi.mocked(networking.listChangeRequestsCall).mockResolvedValue(proposals);
        const view = render(<AgentsPanel accessToken="test-token" userRole="Admin" userId="admin-1" />);
        await screen.findByRole("button", { name: "Review bot-0" });
        const list = vi.mocked(networking.getAgentsList).mockClear();
        vi.useFakeTimers({ shouldAdvanceTime: true });
        const user = userEvent.setup();
        const click = (name: string) => user.click(screen.getByRole("button", { name }));
        const decide = async (index: number, deploy = true) => {
          await click(`Review bot-${index}`);
          queue.mockResolvedValue(proposals.slice(index + 1));
          await click(deploy ? "Deploy" : "Reject");
          if (!deploy) await click("Confirm rejection");
          await advance(1);
        };
        return { agents, list, decide, user, view };
      };

      it("keeps retrying a missing deployment when another proposal is rejected", async () => {
        const { agents, list, decide } = await openCreates(2);
        list
          .mockResolvedValueOnce({ agents: [] })
          .mockResolvedValueOnce({ agents: [] })
          .mockResolvedValue({ agents: [agents[0]] });
        await decide(0);
        await decide(1, false);
        await advance();

        expect(screen.getByRole("cell", { name: "bot-0" })).toBeInTheDocument();
        expect(list).toHaveBeenCalledTimes(3);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(2);
      });

      it("waits for all eight deployments when the latest worker sees only two", async () => {
        const { agents, list, decide } = await openCreates(8);
        const delayed = Promise.withResolvers<{ agents: Agent[] }>();
        list.mockReturnValue(delayed.promise);
        for (let i = 0; i < 7; i++) {
          await decide(i);
        }
        list.mockResolvedValueOnce({ agents: agents.slice(6) }).mockResolvedValue({ agents });
        await decide(7);
        await advance();
        await act(async () => delayed.resolve({ agents: [agents[0]] }));

        expect(screen.getAllByRole("cell", { name: /^bot-/ })).toHaveLength(8);
        expect(list).toHaveBeenCalledTimes(9);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(8);
      });

      it("shows confirmed deployments while another deployment still needs a retry", async () => {
        const { agents, list, decide } = await openCreates(2);
        list.mockResolvedValueOnce({ agents: [] }).mockResolvedValue({ agents: [agents[0]] });
        await decide(0);
        await decide(1);
        expect(screen.getByRole("cell", { name: "bot-0" })).toBeInTheDocument();
        expect(screen.queryByRole("cell", { name: "bot-1" })).not.toBeInTheDocument();
        expect(list).toHaveBeenCalledTimes(2);
      });

      it("keeps the remaining retry budget across rejection and a failed list read", async () => {
        const { list, decide } = await openCreates(2);
        await decide(0);
        await advance(2100);
        expect(list).toHaveBeenCalledTimes(3);
        list.mockRejectedValueOnce(new Error("list unavailable"));
        await decide(1, false);
        await advance();

        expect(list).toHaveBeenCalledTimes(6);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(2);
      });

      it("keeps confirmed rows when the next deployment reaches a stale worker", async () => {
        const { agents, list, decide } = await openCreates(2);
        list.mockResolvedValueOnce({ agents: [agents[0]] }).mockResolvedValue({ agents: [agents[1]] });
        await decide(0);
        await decide(1);
        await advance();

        expect(screen.getAllByRole("cell", { name: /^bot-/ })).toHaveLength(2);
        expect(list.mock.calls.length).toBeLessThanOrEqual(6);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(2);
      });

      it("keeps a confirmed agent through the last retry for another missing deployment", async () => {
        const { agents, list, decide, user } = await openCreates(2);
        list.mockResolvedValueOnce({ agents: [agents[0]] });
        await decide(0);
        await decide(1);
        await advance();

        expect(screen.getByRole("cell", { name: "bot-0" })).toBeInTheDocument();
        expect(list).toHaveBeenCalledTimes(6);
        await user.click(screen.getByRole("switch"));
        await advance();
        await user.click(screen.getByRole("switch"));
        await advance();
        expect(screen.queryByRole("cell", { name: "bot-0" })).not.toBeInTheDocument();
      });

      it("keeps unfiltered rows pending while waiting for the first health read", async () => {
        vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [refundBot] });
        const { list, decide, user } = await openCreates(1);
        await decide(0);
        const toggle = screen.getByRole("switch");
        await user.click(toggle);

        expect(toggle).toHaveAttribute("aria-disabled", "true");
        expect(screen.getByText("refund-bot")).toBeInTheDocument();
        list.mockImplementation(async (_, healthy) => ({ agents: healthy ? [] : [refundBot] }));
        await advance();
        expect(toggle).not.toHaveAttribute("aria-disabled", "true");
        expect(screen.queryByText("refund-bot")).not.toBeInTheDocument();
      });

      it("keeps pending health through a subsequent decision", async () => {
        vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [refundBot] });
        const { list, decide, user } = await openCreates(2);
        await decide(0);
        await user.click(screen.getByRole("switch"));
        await decide(1, false);

        expect(screen.getByText("refund-bot")).toBeInTheDocument();
        list.mockImplementation(async (_, healthy) => ({ agents: healthy ? [] : [refundBot] }));
        await advance();
        expect(screen.queryByText("refund-bot")).not.toBeInTheDocument();
      });

      it("uses the latest rows for the final health read when deployment retries fail", async () => {
        vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [refundBot] });
        const { list, decide, user } = await openCreates(1);
        await user.click(screen.getByRole("switch"));
        list.mockResolvedValueOnce({ agents: [{ ...refundBot, agent_name: "updated-bot" }] });
        list.mockImplementation(async (_, healthy) => {
          if (healthy) return { agents: [refundBot] };
          throw new Error("list unavailable");
        });
        await decide(0);
        expect(screen.getByText("updated-bot")).toBeInTheDocument();
        await advance();

        expect(list).toHaveBeenLastCalledWith("test-token", true);
        expect(screen.getByText("updated-bot")).toBeInTheDocument();
        expect(screen.queryByText("refund-bot")).not.toBeInTheDocument();
      });

      it("does not redisplay a removed row from a lagging health worker after retry failure", async () => {
        const removed = { ...refundBot, agent_id: "gone", agent_name: "removed-bot" };
        vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [refundBot, removed] });
        const { list, decide, user } = await openCreates(1);
        await user.click(screen.getByRole("switch"));
        expect(screen.getByText("removed-bot")).toBeInTheDocument();
        list.mockResolvedValueOnce({ agents: [refundBot] });
        list.mockImplementation(async (_, healthy) => {
          if (healthy) return { agents: [refundBot, removed] };
          throw new Error("list unavailable");
        });
        await decide(0);
        expect(screen.queryByText("removed-bot")).not.toBeInTheDocument();
        await advance();

        expect(list).toHaveBeenLastCalledWith("test-token", true);
        expect(screen.getByText("refund-bot")).toBeInTheDocument();
        expect(screen.queryByText("removed-bot")).not.toBeInTheDocument();
      });

      it("keeps the health filter through a retry interrupted by another decision", async () => {
        const { agents, list, decide, user } = await openCreates(2);
        await decide(0);
        await user.click(screen.getByRole("switch"));
        await advance(1);
        await decide(1, false);
        list.mockImplementation(async (_, healthy) => ({
          agents: healthy ? [{ ...agents[0], agent_name: "stale-name" }] : agents,
        }));
        await advance();
        expect(screen.getByRole("cell", { name: "bot-0" })).toBeInTheDocument();
        expect(screen.queryByRole("cell", { name: "bot-1" })).not.toBeInTheDocument();
        expect(list).toHaveBeenLastCalledWith("test-token", true);
        expect(list.mock.calls.filter(([, healthy]) => healthy)).toHaveLength(1);
      });

      it("drops pending deployments and retries when the token changes", async () => {
        const { list, decide, view } = await openCreates(2);
        await decide(0);
        await decide(1);
        list.mockResolvedValue({ agents: [refundBot] });
        view.rerender(<AgentsPanel accessToken="other-token" userRole="Admin" userId="admin-2" />);
        await advance();
        expect(screen.getByRole("cell", { name: "refund-bot" })).toBeInTheDocument();
        expect(list).toHaveBeenCalledTimes(3);
      });

      it("shows the newly deployed ID when a later worker sees it without repeating the decision", async () => {
        const { list, deploy } = await openReview();
        list
          .mockResolvedValueOnce({ agents: [{ ...refundBot, agent_id: "other", agent_name: "other-bot" }] })
          .mockResolvedValue({ agents: [refundBot] });
        await deploy();
        expect(list).toHaveBeenCalledTimes(1);
        await advance();

        expect(screen.getByRole("cell", { name: "refund-bot" })).toBeInTheDocument();
        expect(list).toHaveBeenCalledTimes(2);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(1);
      });

      it("retries the previous name after a successful rename until the new name appears", async () => {
        const old = { ...refundBot, agent_name: "old-bot" };
        vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [old] });
        const { list, deploy } = await openReview(false);
        list.mockResolvedValueOnce({ agents: [old] }).mockResolvedValue({ agents: [refundBot] });
        await deploy();
        await advance();
        expect(screen.getByRole("cell", { name: "refund-bot" })).toBeInTheDocument();
        expect(list).toHaveBeenCalledTimes(2);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(1);
      });

      it("removes a deployed deletion when the first worker still lists the agent", async () => {
        vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [refundBot] });
        const { list, deploy } = await openReview(false, null);
        list.mockResolvedValueOnce({ agents: [refundBot] }).mockResolvedValue({ agents: [] });
        expect(screen.getAllByRole("cell", { name: "refund-bot" })).toHaveLength(2);
        await deploy();
        await advance();
        expect(screen.queryByRole("cell", { name: "refund-bot" })).not.toBeInTheDocument();
        expect(list).toHaveBeenCalledTimes(2);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(1);
      });

      it.each([
        ["missing params", undefined, true],
        ["empty params", {}, false],
        ["the same model", { model: "current" }, true],
        ["stored false", { model: "current", is_public: false }, true],
        ["stored true", { model: "current", is_public: true }, false],
      ] as const)("accepts the list visibility flag without retrying for %s", async (_, stored, listed) => {
        const config = { agent_name: refundBot.agent_name };
        const { list, deploy } = await openReview(false, stored ? { ...config, litellm_params: stored } : config);
        const agent = { ...refundBot, litellm_params: { ...stored, is_public: listed } };
        list.mockResolvedValue({ agents: [agent] });
        await deploy();
        await advance();

        expect(list).toHaveBeenCalledTimes(1);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(1);
      });

      it.each([true, false])("still retries a nested edit when the list reports is_public=%s", async (listed) => {
        const params = { model: "current", is_public: listed, extra_body: { is_public: !listed, retention: null } };
        const old = { ...refundBot, litellm_params: { ...params, extra_body: { is_public: listed, retention: null } } };
        const updated = { ...refundBot, litellm_params: params };
        vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [old] });
        const { list, deploy } = await openReview(false, {
          agent_name: old.agent_name,
          litellm_params: { ...params, is_public: !listed },
        });
        list.mockResolvedValueOnce({ agents: [old] }).mockResolvedValue({ agents: [updated] });
        await deploy();
        await advance();

        expect(list).toHaveBeenCalledTimes(2);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(1);
      });

      it("refreshes a same-name model edit when the first worker still lists the old model", async () => {
        const old = { ...refundBot, litellm_params: { model: "old-model", is_public: false } };
        const updated = { ...refundBot, litellm_params: { model: "new-model", is_public: false } };
        vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [old] });
        const { list, deploy } = await openReview(false, {
          agent_name: old.agent_name,
          litellm_params: { model: "new-model", is_public: true },
        });
        list.mockResolvedValueOnce({ agents: [old] }).mockResolvedValue({ agents: [updated] });
        await deploy();
        await advance();
        expect(screen.getByRole("cell", { name: "new-model" })).toBeInTheDocument();
        expect(list).toHaveBeenCalledTimes(2);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(1);
      });

      it("bounds reads when the created agent stays missing", async () => {
        const { list, deploy } = await openReview();
        await deploy();
        await advance();
        expect(list).toHaveBeenCalledTimes(5);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(1);
      });

      it("cancels the pending retry on unmount", async () => {
        const { list, deploy, unmount } = await openReview();
        await deploy();
        unmount();
        await advance();
        expect(list).toHaveBeenCalledTimes(1);
      });

      it("ignores a retry that finishes after a newer refresh", async () => {
        const { list, deploy, user } = await openReview();
        const delayed = Promise.withResolvers<{ agents: Agent[] }>();
        list
          .mockResolvedValueOnce({ agents: [] })
          .mockReturnValueOnce(delayed.promise)
          .mockResolvedValue({ agents: [{ ...refundBot, agent_name: "newer-bot" }] });
        await deploy();
        await advance();
        await user.click(screen.getByRole("switch"));
        await user.click(screen.getByRole("switch"));
        await act(async () => delayed.resolve({ agents: [refundBot] }));
        await advance();
        expect(screen.getByRole("cell", { name: "newer-bot" })).toBeInTheDocument();
        expect(list).toHaveBeenCalledTimes(5);
      });

      it("keeps rows from a successful save refresh when its next retry fails", async () => {
        vi.stubGlobal("fetch", async () => jsonResponse([]));
        try {
          vi.mocked(networking.getAgentInfo).mockResolvedValue(refundBot);
          const saved = { ...refundBot, agent_name: "saved-bot" };
          const other = { ...refundBot, agent_id: "other", agent_name: "other-bot" };
          vi.mocked(networking.patchAgentCall).mockResolvedValue(saved);
          vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [refundBot] });
          const { list, decide, user } = await openCreates(1);
          list
            .mockResolvedValueOnce({ agents: [refundBot] })
            .mockResolvedValueOnce({ agents: [saved, other] })
            .mockRejectedValueOnce(new Error("list unavailable"));
          await decide(0);

          await user.click(screen.getByRole("button", { name: "agent-1" }));
          await user.click(await screen.findByRole("tab", { name: "Settings" }));
          await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
          fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "saved-bot" } });
          await user.click(screen.getByRole("button", { name: "Save Changes" }));
          await user.click(await screen.findByRole("button", { name: "Back to Agents" }));
          expect(await screen.findByText("other-bot")).toBeInTheDocument();

          await advance(600);
          expect(screen.getByText("other-bot")).toBeInTheDocument();
        } finally {
          vi.unstubAllGlobals();
        }
      });

      it("uses the health result after the last deployment retry fails", async () => {
        const other = { ...refundBot, agent_id: "other", agent_name: "other-bot" };
        const { list, decide, user } = await openCreates(1);
        let fullReads = 0;
        list.mockImplementation(async (_, healthy) => {
          if (healthy) return { agents: [refundBot, other] };
          fullReads += 1;
          if (fullReads === 1) return { agents: [refundBot] };
          if (fullReads === 2) return { agents: [refundBot, other] };
          throw new Error("list unavailable");
        });

        await user.click(screen.getByRole("switch"));
        await decide(0);
        expect(screen.queryByText("other-bot")).not.toBeInTheDocument();

        await advance();
        expect(screen.getByText("other-bot")).toBeInTheDocument();
      });

      it.each(["update", "already visible", "failed create", "rejection"])("reads just once for %s", async (kind) => {
        if (kind === "update") vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [refundBot] });
        const { list, deploy, user } = await openReview(kind !== "update");
        if (kind === "already visible") list.mockResolvedValue({ agents: [refundBot] });
        if (kind === "failed create")
          vi.mocked(networking.decideChangeRequestCall).mockRejectedValueOnce(new Error("conflict"));
        if (kind === "rejection") {
          await user.click(screen.getByRole("button", { name: "Reject" }));
          await user.click(screen.getByRole("button", { name: "Confirm rejection" }));
        } else {
          await deploy();
        }
        await advance();
        expect(list).toHaveBeenCalledTimes(1);
        expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(1);
      });
    });

    it("prevents another decision after success while the queue refresh is pending", async () => {
      const user = await review("proxy_admin");
      const refresh = Promise.withResolvers<networking.ChangeRequest[]>();
      vi.mocked(networking.listChangeRequestsCall).mockReturnValue(refresh.promise);
      vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [refundBot] });
      vi.mocked(networking.decideChangeRequestCall).mockClear();

      await user.click(screen.getByRole("button", { name: "Deploy" }));
      await waitFor(() => expect(screen.getAllByRole("cell", { name: "refund-bot" })).toHaveLength(2));
      const toggle = screen.getByRole("button", { name: "Review refund-bot" });
      await user.click(toggle);
      await user.click(toggle);
      await user.click(screen.getByRole("button", { name: "Deploy" }));

      expect(networking.decideChangeRequestCall).toHaveBeenCalledTimes(1);
      expect(screen.getByRole("button", { name: "Reject" })).toBeDisabled();
      await act(async () => refresh.resolve([]));
      expect(await screen.findByText("No proposed changes.")).toBeInTheDocument();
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

  it.each([
    ["no teams", []],
    ["teams that have not loaded", null],
  ])("should not offer a team member without a team (%s) a proposal they cannot make", async (_name, teams) => {
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);

    render(<AgentsPanel accessToken="test-token" userRole="Internal User" teams={teams} />);

    await waitFor(() => {
      expect(networking.listChangeRequestsCall).toHaveBeenCalled();
    });
    expect(screen.queryByRole("button", { name: "Propose New Agent" })).not.toBeInTheDocument();
  });

  it("preserves the draft while team membership reloads", async () => {
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);
    const user = userEvent.setup();
    const panel = (teams: Team[] | null) => (
      <AgentsPanel accessToken="test-token" userRole="Internal User" teams={teams} />
    );
    const { rerender } = render(panel([team]));
    await user.click(await screen.findByRole("button", { name: "Propose New Agent" }));
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "draft" } });

    rerender(panel(null));
    rerender(panel([team]));
    expect(screen.getByLabelText("Agent Name")).toHaveValue("draft");
  });

  it("closes an open proposal when the member loses their last team", async () => {
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);
    const user = userEvent.setup();
    const { rerender } = render(<AgentsPanel accessToken="test-token" userRole="Internal User" teams={[team]} />);
    await user.click(await screen.findByRole("button", { name: "Propose New Agent" }));
    expect(await screen.findByRole("dialog", { name: "Propose New Agent" })).toBeInTheDocument();

    rerender(<AgentsPanel accessToken="test-token" userRole="Internal User" teams={[]} />);
    expect(screen.queryByRole("dialog", { name: "Propose New Agent" })).not.toBeInTheDocument();

    rerender(<AgentsPanel accessToken="test-token" userRole="Internal User" teams={[team]} />);
    expect(screen.queryByRole("dialog", { name: "Propose New Agent" })).not.toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Propose New Agent" })).toBeVisible();
  });

  it("keeps a new proposal open on Configure when the previous submission finishes", async () => {
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);
    const pending = Promise.withResolvers<networking.ChangeRequest>();
    vi.mocked(networking.proposeAgentChangeCall).mockReturnValueOnce(pending.promise);
    const user = userEvent.setup();
    const panel = (teams: Team[]) => <AgentsPanel accessToken="test-token" userRole="Internal User" teams={teams} />;
    const { rerender } = render(panel([team]));
    const open = await screen.findByRole("button", { name: "Propose New Agent" });
    await user.click(open);
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "first-agent" } });
    fireEvent.change(screen.getByLabelText("Display Name"), { target: { value: "First agent" } });
    fireEvent.change(screen.getByPlaceholderText("Describe what this agent does..."), {
      target: { value: "Example" },
    });
    await user.click(screen.getByRole("button", { name: /^Next/ }));
    await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));
    await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));

    rerender(panel([]));
    expect(screen.queryByRole("dialog", { name: "Propose New Agent" })).not.toBeInTheDocument();
    rerender(panel([team]));
    await user.click(await screen.findByRole("button", { name: "Propose New Agent" }));
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "second-agent" } });

    await act(async () => pending.resolve(proposal("one", "first-agent", "alice")));
    expect(screen.queryByText("Change Proposed")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Agent Name")).toHaveValue("second-agent");
  });

  it("should offer a team member the proposal controls when change requests are on", async () => {
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([]);

    render(<AgentsPanel accessToken="test-token" userRole="Internal User" teams={[team]} />);

    expect(await screen.findByRole("button", { name: "Propose New Agent" })).toBeInTheDocument();
    expect(screen.getByText("My agent change proposals")).toBeInTheDocument();
    expect(screen.queryByText("Add New Agent")).not.toBeInTheDocument();
    expect(networking.listChangeRequestsCall).toHaveBeenCalledWith("test-token", undefined, true);
  });

  it("should show a team member no proposal controls when the proxy answers 404", async () => {
    render(<AgentsPanel accessToken="test-token" userRole="Internal User" teams={[team]} />);

    await waitFor(() => {
      expect(networking.listChangeRequestsCall).toHaveBeenCalled();
    });
    expect(screen.queryByRole("button", { name: "Propose New Agent" })).not.toBeInTheDocument();
    expect(screen.queryByText("My agent change proposals")).not.toBeInTheDocument();
  });

  describe("proposing again", () => {
    afterEach(() => vi.unstubAllGlobals());
    const rejected = {
      id: "cr-1",
      resource_type: "agent",
      resource_id: "agent-1",
      made_from: 1,
      is_create: false,
      out_of_date: false,
      status: "rejected" as const,
      version: null,
      config: { agent_name: "refund-bot-v2" },
      team_id: "team-1",
      created_by: "alice",
      decided_by: "admin-1",
      note: "Use the shared model",
      created_at: "2026-12-01T10:00:00Z",
      decided_at: "2026-12-02T10:00:00Z",
    };
    const proposeAgain = async (
      agents: { agent_id: string; agent_name: string }[],
      proposal: networking.ChangeRequest = rejected,
    ) => {
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([proposal]);
      vi.mocked(networking.getAgentsList).mockResolvedValue({
        agents: agents.map((agent) => ({ ...refundBot, ...agent, litellm_params: { model: "gpt-4" } })),
      });
      const user = userEvent.setup();
      const teams = [{ team_id: "team-2", team_alias: "Support" } as Team, team];
      render(<AgentsPanel accessToken="test-token" userRole="Internal User" userId="alice" teams={teams} />);
      const button = await screen.findByRole("button", { name: "Propose the change to refund-bot-v2 again" });
      await waitFor(() => expect(networking.getAgentsList).toHaveBeenCalled());
      if (agents.length > 0) await screen.findByText(agents[0].agent_name);
      await user.click(button);
      return user;
    };

    it("keeps revision actions when health filtering starts before the first list arrives", async () => {
      const request = Promise.withResolvers<{ agents: Agent[] }>();
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([rejected]);
      vi.mocked(networking.getAgentsList)
        .mockReturnValueOnce(request.promise)
        .mockImplementation(async (_, healthy) => ({
          agents: healthy ? [] : [refundBot],
        }));
      render(<AgentsPanel accessToken="test-token" userRole="Internal User" userId="alice" teams={[team]} />);

      await userEvent.click(await screen.findByRole("switch"));
      await act(async () => request.resolve({ agents: [refundBot] }));
      expect(await screen.findByRole("button", { name: "Propose the change to refund-bot-v2 again" })).toBeVisible();
      expect(vi.mocked(networking.getAgentsList).mock.calls.map(([, healthy]) => healthy)).toEqual([
        false,
        false,
        true,
      ]);
    });

    it("offers no propose again to a team member on no team", async () => {
      vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([rejected]);
      vi.mocked(networking.getAgentsList).mockResolvedValue({
        agents: [refundBot],
      });

      render(<AgentsPanel accessToken="test-token" userRole="Internal User" userId="alice" teams={[]} />);

      expect(await screen.findByText("Update")).toBeInTheDocument();
      expect(
        screen.queryByRole("button", { name: "Propose the change to refund-bot-v2 again" }),
      ).not.toBeInTheDocument();
    });

    it("opens the settings of the agent when it is still live", async () => {
      vi.stubGlobal("fetch", async () => jsonResponse([]));
      vi.mocked(networking.getAgentInfo).mockResolvedValue(refundBot);
      const user = await proposeAgain([{ agent_id: "agent-1", agent_name: "refund-bot" }]);

      await user.click(await screen.findByRole("tab", { name: "Settings" }));
      await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
      expect(await screen.findByLabelText("Agent Name")).toHaveValue("refund-bot-v2");
      expect(screen.getByRole("combobox", { name: "Team" })).toHaveTextContent("Platform");
      expect(screen.queryByRole("dialog", { name: "Propose New Agent" })).not.toBeInTheDocument();
    });

    it("requires a replacement URL when revising a rejected remote create", async () => {
      const user = await proposeAgain([], {
        ...rejected,
        made_from: 0,
        is_create: true,
        config: {
          ...rejected.config,
          agent_card_params: { name: "Refund", description: "Refund orders", url: "https://proxy.example/a2a/old" },
        },
      });
      const url = await screen.findByLabelText("URL");
      expect(url).toHaveValue("");
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      expect(await screen.findByText("Please enter URL")).toBeVisible();
      expect(screen.queryByRole("button", { name: /Propose Agent/ })).not.toBeInTheDocument();
      fireEvent.change(url, { target: { value: "https://finance.example/refunds" } });
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      expect(await screen.findByRole("button", { name: /Propose Agent/ })).toBeVisible();
    });

    it("opens the new agent form for a rejected create", async () => {
      const rejectedCreate = {
        ...rejected,
        made_from: 0,
        is_create: true,
        config: { ...rejected.config, agent_card_params: { description: "Refund orders" } },
      };
      await proposeAgain([], rejectedCreate);
      expect(await screen.findByLabelText("Agent Name")).toHaveValue("refund-bot-v2");
      expect(screen.getByPlaceholderText("Describe what this agent does...")).toHaveValue("Refund orders");
      expect(screen.getByRole("combobox", { name: "Team" })).toHaveTextContent("Platform");

      expect(await screen.findByRole("dialog", { name: "Propose New Agent" })).toBeInTheDocument();
      expect(screen.queryByRole("tab", { name: "Settings" })).not.toBeInTheDocument();
    });
  });
});
