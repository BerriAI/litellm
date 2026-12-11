import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import * as networking from "@/components/networking";

import Agents from "./page";

vi.mock("@/components/networking", () => ({
  getAgentsList: vi.fn(),
  deleteAgentCall: vi.fn(),
  listChangeRequestsCall: vi.fn(),
  decideChangeRequestCall: vi.fn(),
}));

vi.mock("./_components/add_agent_form", () => ({ default: () => null }));
vi.mock("./_components/agent_info", () => ({ default: () => null }));
vi.mock("@/app/(dashboard)/hooks/teams/useTeams", () => ({ useTeams: () => ({ data: [] }) }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", async () => {
  const roles = await vi.importActual<typeof import("@/utils/roles")>("@/utils/roles");
  return {
    default: () => ({
      accessToken: "tok",
      userId: "viewer-1",
      userRole: roles.effectiveSessionRole("proxy_admin_viewer"),
      isViewOnly: roles.isViewOnlySessionRole("proxy_admin_viewer"),
    }),
  };
});

const proposal = {
  id: "cr-1",
  resource_type: "agent",
  resource_id: "agent-1",
  made_from: 1,
  out_of_date: false,
  status: "proposed" as const,
  version: null,
  config: { agent_name: "refund-bot" },
  team_id: "team-1",
  created_by: "alice",
  decided_by: null,
  note: null,
  created_at: "2026-12-01T10:00:00Z",
  decided_at: null,
};

describe("Agents page", () => {
  it("lets a proxy_admin_viewer session review a proposed change but never decide", async () => {
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [] });
    vi.mocked(networking.listChangeRequestsCall).mockResolvedValue([proposal]);
    const user = userEvent.setup();
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <Agents />
      </QueryClientProvider>,
    );

    await user.click(await screen.findByRole("button", { name: "Review refund-bot" }));

    expect(screen.getByText("agent_name")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Deploy" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();
  });
});
