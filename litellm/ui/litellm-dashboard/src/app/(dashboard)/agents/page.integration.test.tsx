import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { jsonResponse } from "../../../../tests/test-utils";

import Agents from "./page";

vi.unmock("@/app/(dashboard)/hooks/useAuthorized");
vi.mock("@/utils/jwtUtils", () => ({
  checkTokenValidity: () => true,
  decodeToken: () => ({ key: "test-token" }),
}));

const proposal = {
  id: "cr-1",
  resource_type: "agent",
  resource_id: "agent-1",
  made_from: 1,
  is_create: false,
  out_of_date: false,
  status: "proposed" as const,
  version: null,
  config: { agent_name: "refund-bot" },
  live_config: { agent_name: "billing-bot" },
  team_id: "team-1",
  created_by: "alice",
  decided_by: null,
  note: null,
  created_at: "2026-12-01T10:00:00Z",
  decided_at: null,
};

describe("Agents page", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("lets a proxy_admin_viewer session review a proposed change but never decide", async () => {
    vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
      const url = new URL(input instanceof Request ? input.url : input.toString(), window.location.origin);
      if (url.pathname === "/management/v1/users/me") {
        return jsonResponse({ user_id: "viewer-1", user_role: "proxy_admin_viewer" });
      }
      if (url.pathname === "/v1/agents") {
        return jsonResponse([{ agent_id: proposal.resource_id, agent_name: "obsolete-bot", agent_card_params: {} }]);
      }
      return jsonResponse(url.pathname === "/v1/change_requests" ? [proposal] : []);
    });
    const user = userEvent.setup();
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <Agents />
      </QueryClientProvider>,
    );

    await user.click(await screen.findByRole("button", { name: "Review refund-bot" }));

    expect(screen.getByText("agent_name")).toBeInTheDocument();
    expect(screen.getByText(/billing-bot/)).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "obsolete-bot" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Deploy" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();
  });
});
