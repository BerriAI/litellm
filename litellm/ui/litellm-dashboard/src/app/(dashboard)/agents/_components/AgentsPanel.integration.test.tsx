import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as networking from "@/components/networking";

import { jsonResponse } from "../../../../../tests/test-utils";
import AgentsPanel from "./AgentsPanel";

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  getAgentsList: vi.fn(),
}));

vi.mock("./add_agent_form", () => ({ default: () => null }));
vi.mock("./agent_info", () => ({ default: () => null }));

const proposal = (id: string, resourceId: string, name: string) => ({
  id,
  resource_type: "agent",
  resource_id: resourceId,
  made_from: 1,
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

describe("AgentsPanel over HTTP", () => {
  const fetchMock = vi.fn();

  const renderPanel = (userRole: string) =>
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <AgentsPanel accessToken="tok" userRole={userRole} />
      </QueryClientProvider>,
    );
  const asked = () => waitFor(() => expect(fetchMock).toHaveBeenCalled());

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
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

  it("shows the queue, but not what each change is, while the live agents fail to load", async () => {
    fetchMock.mockResolvedValue(jsonResponse([proposal("one", "agent-1", "refund-bot")]));
    vi.mocked(networking.getAgentsList).mockRejectedValue(new Error("agents are down"));
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    renderPanel("proxy_admin");

    expect(await screen.findByText("refund-bot")).toBeInTheDocument();
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenCalled());
    expect(screen.queryByText("New agent")).not.toBeInTheDocument();
    expect(screen.queryByText("Update")).not.toBeInTheDocument();
  });

  it("names a proposal for a live agent an update and one for an unknown agent a new agent", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse([proposal("one", "agent-1", "refund-bot"), proposal("two", "agent-9", "invoice-bot")]),
    );
    vi.mocked(networking.getAgentsList).mockResolvedValue({
      agents: [{ agent_id: "agent-1", agent_name: "refund-bot", litellm_params: {}, spend: 0, keys: [] }],
    } as never);

    renderPanel("proxy_admin");

    expect(await screen.findByText("Update")).toBeInTheDocument();
    expect(screen.getByText("New agent")).toBeInTheDocument();
  });
});
