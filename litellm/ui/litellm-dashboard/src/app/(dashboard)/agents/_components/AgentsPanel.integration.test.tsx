import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Team } from "@/components/key_team_helpers/key_list";
import type { Agent } from "@/components/agents/types";
import * as networking from "@/components/networking";

import { jsonResponse, renderWithProviders as render } from "../../../../../tests/test-utils";
import AgentsPanel from "./AgentsPanel";

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  getAgentsList: vi.fn(),
  getAgentInfo: vi.fn(),
  withdrawChangeRequestCall: vi.fn(),
  patchAgentCall: vi.fn(),
  deleteAgentCall: vi.fn(),
}));

const proposal = (id: string, resourceId: string, name: string) => ({
  id,
  resource_type: "agent",
  resource_id: resourceId,
  made_from: 1,
  is_create: false,
  out_of_date: false,
  status: "proposed",
  version: null,
  config: { agent_name: name },
  team_id: "team-1",
  created_by: "alice",
  decided_by: null,
  note: null,
  created_at: "2026-12-01T10:00:00Z",
  decided_at: null,
});

const platform = { team_id: "team-1", team_alias: "Platform" } as Team;

describe("AgentsPanel over HTTP", () => {
  const fetchMock = vi.fn();

  const renderPanel = (userRole: string, teams: Team[] = []) =>
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <AgentsPanel accessToken="tok" userRole={userRole} userId="alice" teams={teams} />
      </QueryClientProvider>,
    );
  const asked = () => waitFor(() => expect(fetchMock).toHaveBeenCalled());

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(input instanceof Request ? input.url : input.toString(), window.location.origin);
      if (url.pathname === "/v1/change_requests") return fetchMock(init);
      return jsonResponse([]);
    });
    vi.mocked(networking.getAgentInfo).mockReset();
    vi.mocked(networking.getAgentsList).mockReset().mockResolvedValue({ agents: [] });
  });
  afterEach(() => vi.unstubAllGlobals());

  it.each([
    ["a 404", jsonResponse({ detail: "Not Found" }, 404)],
    ["a 500", jsonResponse({ detail: "boom" }, 500)],
  ])("hides the approver queue when the proxy answers %s", async (_name, response) => {
    fetchMock.mockResolvedValue(response);

    renderPanel("proxy_admin");

    await asked();
    await waitFor(() => expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument());
    expect(screen.queryByText("Proposed agent changes")).not.toBeInTheDocument();
  });

  it("retries a failed proposal load without showing a stale decision", async () => {
    const user = userEvent.setup();
    fetchMock.mockResolvedValueOnce(jsonResponse({}, 500)).mockResolvedValue(jsonResponse([]));
    renderPanel("Internal User", [platform]);
    await user.click(await screen.findByRole("button", { name: /load agent proposals.*Retry/ }));
    expect(await screen.findByText("My agent change proposals")).toBeInTheDocument();
  });

  it("offers a team member with a team the proposal controls when the proxy lists their proposals", async () => {
    fetchMock.mockResolvedValue(jsonResponse([]));

    renderPanel("Internal User", [platform]);

    expect(await screen.findByRole("button", { name: "Propose New Agent" })).toBeInTheDocument();
    expect(screen.getByText("My agent change proposals")).toBeInTheDocument();
  });

  it.each([
    ["a 404", jsonResponse({ detail: "Not Found" }, 404)],
    ["a 500", jsonResponse({ detail: "boom" }, 500)],
  ])("hides every proposal control from a team member when the proxy answers %s", async (_name, response) => {
    fetchMock.mockResolvedValue(response);

    renderPanel("Internal User", [platform]);

    await asked();
    await waitFor(() => expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument());
    expect(screen.queryByRole("button", { name: "Propose New Agent" })).not.toBeInTheDocument();
    expect(screen.queryByText("My agent change proposals")).not.toBeInTheDocument();
  });

  it("shows only the author's proposals when the list includes team review requests", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse([
        { ...proposal("two", "agent-2", "invoice-bot"), created_by: "bob" },
        proposal("one", "agent-1", "refund-bot"),
      ]),
    );

    renderPanel("Internal User", [platform]);

    expect(await screen.findByRole("button", { name: "Withdraw the change to refund-bot" })).toBeInTheDocument();
    expect(screen.queryByText("invoice-bot")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Withdraw the change to invoice-bot" })).not.toBeInTheDocument();
  });

  it("never calls a team member's rejected update a new agent while the live agents fail to load", async () => {
    fetchMock.mockResolvedValue(jsonResponse([{ ...proposal("one", "agent-1", "refund-bot"), status: "rejected" }]));
    vi.mocked(networking.getAgentsList).mockRejectedValue(new Error("agents are down"));
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    renderPanel("Internal User", [platform]);

    expect(await screen.findByText("refund-bot")).toBeInTheDocument();
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenCalled());
    expect(screen.queryByText("New agent")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Propose the change to refund-bot again" })).not.toBeInTheDocument();
  });

  it("shows the change kind and Review action when the agent list fails", async () => {
    fetchMock.mockResolvedValue(jsonResponse([proposal("one", "agent-1", "refund-bot")]));
    vi.mocked(networking.getAgentsList).mockRejectedValue(new Error("agents are down"));
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    renderPanel("proxy_admin");

    expect(await screen.findByText("refund-bot")).toBeInTheDocument();
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenCalled());
    expect(screen.queryByText("New agent")).not.toBeInTheDocument();
    expect(screen.getByText("Update")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Review refund-bot" })).toBeEnabled();
  });

  const live: Agent = {
    enabled: true,
    execution_mode: "autonomous",
    identity_managed: false,
    jwt_auth_configured: false,
    object_permission: null,
    agent_id: "agent-1",
    agent_name: "support-bot",
    agent_card_params: {
      name: "Support",
      description: "Support",
      url: "https://example.com",
      version: "1.0.0",
      skills: [],
    },
    litellm_params: { model: "gpt-4o" },
    spend: 0,
    keys: [],
  };

  it("keeps withdrawal disabled when returning from agent details during refresh", async () => {
    const user = userEvent.setup();
    const pending = proposal("one", "agent-1", "billing-bot");
    const withdrawn = { ...pending, status: "withdrawn" };
    let finish!: (response: Response) => void;
    const refresh = new Promise<Response>((resolve) => {
      finish = resolve;
    });
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [live] });
    vi.mocked(networking.getAgentInfo).mockResolvedValue(live);
    fetchMock.mockResolvedValueOnce(jsonResponse([pending])).mockReturnValueOnce(refresh);
    const withdraw = vi.mocked(networking.withdrawChangeRequestCall);
    withdraw.mockResolvedValue({ ...withdrawn, status: "withdrawn", resource_type: "agent" });
    renderPanel("Internal User", [platform]);
    const action = { name: "Withdraw the change to billing-bot" };
    await user.click(await screen.findByRole("button", action));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    await user.click(await screen.findByText("agent-1"));
    await user.click(await screen.findByRole("button", { name: "Back to Agents" }));
    const button = await screen.findByRole("button", action);
    await user.click(button);
    finish(jsonResponse([withdrawn]));
    expect(withdraw).toHaveBeenCalledOnce();
    expect(button).toBeDisabled();
    expect(await screen.findByText("Withdrawn")).toBeInTheDocument();
  });

  it.each(["proposed", "withdrawn", "rejected"])(
    "confirms a %s deletion for an agent available only by ID",
    async (status) => {
      const user = userEvent.setup();
      const deletion = {
        ...proposal("old", live.agent_id, ""),
        status,
        live_config: { agent_name: live.agent_name },
        config: null,
        out_of_date: status === "proposed",
      };
      fetchMock.mockResolvedValueOnce(jsonResponse([deletion]));

      renderPanel("Internal User", [platform]);
      await user.click(await screen.findByRole("button", { name: "Propose the change to support-bot again" }));

      const dialog = await screen.findByRole("alertdialog");
      expect(dialog).toHaveTextContent("support-bot");
      expect(dialog).toHaveTextContent("Platform");
      expect(fetchMock).toHaveBeenCalledTimes(1);
    },
  );

  it("opens settings for an unlisted edit and keeps a deleted edit out of the create form", async () => {
    const user = userEvent.setup();
    const edit = {
      ...proposal("old", live.agent_id, "new-name"),
      live_config: { agent_name: live.agent_name },
      out_of_date: true,
    };
    const gone = { ...proposal("gone", "removed", "deleted-bot"), live_config: null, status: "withdrawn" };
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [{ ...live, agent_id: "removed" }] });
    fetchMock.mockResolvedValueOnce(
      jsonResponse([gone, edit, { ...edit, id: "copy", config: { agent_name: "alternative" } }]),
    );
    vi.mocked(networking.getAgentInfo).mockImplementation(async (_token, id) => {
      if (id === live.agent_id) return live;
      throw new Error("Agent not found");
    });

    renderPanel("Internal User", [platform]);
    const again = await screen.findByRole("button", { name: "Propose the change to new-name again" });
    expect(networking.getAgentInfo).not.toHaveBeenCalled();
    expect(screen.getByRole("row", { name: /deleted-bot/ })).toHaveTextContent("Update");
    expect(screen.queryByRole("button", { name: "Propose the change to deleted-bot again" })).not.toBeInTheDocument();
    await user.click(again);

    expect(await screen.findByRole("tab", { name: "Settings" })).toBeInTheDocument();
    expect(networking.getAgentInfo).toHaveBeenCalledExactlyOnceWith("tok", live.agent_id);
    expect(screen.queryByRole("dialog", { name: "Propose New Agent" })).not.toBeInTheDocument();
  });

  it("loads 100 retry targets without a detail request per proposal", async () => {
    const edits = Array.from({ length: 100 }, (_, index) => ({
      ...proposal("proposal-" + index, "agent-" + index, "edit-" + index),
      status: "withdrawn",
      live_config: { agent_name: "current-" + index },
    }));
    fetchMock.mockResolvedValueOnce(jsonResponse(edits));
    vi.mocked(networking.getAgentInfo).mockRejectedValue(new Error("Not found"));
    renderPanel("Internal User", [platform]);

    expect(await screen.findByText("edit-99")).toBeVisible();
    expect(networking.getAgentInfo).not.toHaveBeenCalled();
    expect(screen.getAllByRole("button", { name: /again/ })).toHaveLength(100);
  });

  it("confirms a stale deletion for the original team and refreshes the pending proposal", async () => {
    const user = userEvent.setup();
    const stale = {
      ...proposal("old", live.agent_id, ""),
      config: null,
      live_config: { agent_name: "renamed-bot" },
      out_of_date: true,
    };
    const retry = { ...stale, id: "retry", out_of_date: false, made_from: 2 };
    fetchMock
      .mockResolvedValueOnce(jsonResponse([stale]))
      .mockResolvedValueOnce(jsonResponse(retry))
      .mockResolvedValueOnce(jsonResponse([retry, stale]));
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [live] });
    renderPanel("Internal User", [{ ...platform, team_id: "other", team_alias: "Other" }, platform]);

    const again = await screen.findByRole("button", { name: "Propose the change to renamed-bot again" });
    await user.click(again);
    const dialog = await screen.findByRole("alertdialog");
    expect(dialog).toHaveTextContent("renamed-bot");
    expect(dialog).toHaveTextContent("Platform");
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await user.click(again);
    await user.click(await screen.findByRole("button", { name: "Propose deletion" }));
    expect(await screen.findAllByText("Delete")).toHaveLength(2);
    const request: RequestInit = fetchMock.mock.calls[1][0];
    expect(request.method).toBe("POST");
    const expected = {
      resource_type: "agent",
      resource_id: live.agent_id,
      team_id: platform.team_id,
      change: null,
    };
    expect(JSON.parse(String(request.body))).toStrictEqual(expected);
    expect(networking.deleteAgentCall).not.toHaveBeenCalled();
  });

  const renderPendingEdit = async () => {
    const edit = proposal("one", "agent-1", "proposed-name");
    fetchMock
      .mockResolvedValueOnce(jsonResponse([edit]))
      .mockImplementation(() => jsonResponse([{ ...edit, out_of_date: true }]));
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [live] });
    renderPanel("Admin");
    expect(await screen.findByText("Update")).toBeInTheDocument();
    expect(screen.queryByText("Out of date")).not.toBeInTheDocument();
  };

  it("shows a pending edit as out of date after a direct admin delete", async () => {
    const user = userEvent.setup();
    await renderPendingEdit();
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [] });

    await user.click(await screen.findByTestId("agent-actions-agent-1"));
    await user.click(await screen.findByTestId("agent-action-delete"));
    await user.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Delete" }));

    expect(await screen.findByText("Out of date")).toBeInTheDocument();
    expect(screen.getByText("Update")).toBeInTheDocument();
    expect(screen.queryByTestId("agent-actions-agent-1")).not.toBeInTheDocument();
  });

  const refreshCases = ["off", "on", "failed list", "failed health"];
  it.each(refreshCases)("refreshes the queue and live name after edits (%s)", async (healthCheck) => {
    const user = userEvent.setup();
    vi.mocked(networking.getAgentInfo).mockResolvedValue({ ...live, updated_at: "2026-01-01T00:00:00Z" });
    vi.mocked(networking.patchAgentCall).mockClear();
    await renderPendingEdit();

    if (healthCheck !== "off") {
      await user.click(screen.getByRole("switch"));
      vi.mocked(networking.getAgentsList).mockImplementation(async (_token, healthy) => {
        if (healthCheck === (healthy ? "failed health" : "failed list")) throw new Error("Unavailable");
        return { agents: healthy || healthCheck === "failed health" ? [live] : [] };
      });
    }
    await user.click(await screen.findByText("agent-1"));
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "renamed-bot" } });
    vi.mocked(networking.patchAgentCall).mockResolvedValue({
      ...live,
      agent_name: "renamed-bot",
      updated_at: "2026-01-02T00:00:00Z",
    });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(networking.patchAgentCall).toHaveBeenCalledOnce());
    expect(await screen.findByRole("heading", { name: "renamed-bot" })).toBeInTheDocument();
    await user.click(await screen.findByRole("button", { name: "Back to Agents" }));

    expect(await screen.findByText("Out of date")).toBeInTheDocument();
    expect(screen.getByText("renamed-bot")).toBeInTheDocument();

    await user.click(await screen.findByText("agent-1"));
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
    expect(await screen.findByLabelText("Agent Name")).toHaveValue("renamed-bot");
    expect(screen.getByRole("heading", { name: "renamed-bot" })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Back to Agents" }));
    vi.mocked(networking.getAgentInfo).mockResolvedValue({
      ...live,
      agent_name: "newer-bot",
      updated_at: "2026-01-03T00:00:00Z",
    });
    await user.click(await screen.findByText("agent-1"));
    expect(await screen.findByRole("heading", { name: "newer-bot" })).toBeInTheDocument();
  });

  it("names a proposal for a live agent an update and one for an unknown agent a new agent", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse([
        proposal("one", "agent-1", "refund-bot"),
        { ...proposal("two", "agent-9", "invoice-bot"), made_from: 0, is_create: true },
      ]),
    );
    vi.mocked(networking.getAgentsList).mockResolvedValue({
      agents: [{ ...live, agent_name: "refund-bot" }],
    });

    renderPanel("proxy_admin");

    expect(await screen.findByText("Update")).toBeInTheDocument();
    expect(screen.getByText("New agent")).toBeInTheDocument();
  });
});
