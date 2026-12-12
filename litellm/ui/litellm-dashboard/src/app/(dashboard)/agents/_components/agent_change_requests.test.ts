import { describe, expect, it } from "vitest";

import type { ChangeRequest } from "@/components/networking";

import { proposalAgentName, proposalKind } from "./agent_change_requests";

const proposal = (overrides: Partial<ChangeRequest> = {}): ChangeRequest => ({
  id: "cr-1",
  resource_type: "agent",
  resource_id: "agent-1",
  made_from: 1,
  out_of_date: false,
  status: "proposed",
  version: null,
  config: { agent_name: "billing-bot" },
  team_id: "team-1",
  created_by: "alice",
  decided_by: null,
  note: null,
  created_at: "2026-12-01T10:00:00Z",
  decided_at: null,
  ...overrides,
});

describe("proposalKind", () => {
  const live = new Set(["agent-1"]);

  it("is a delete when the snapshot has no config", () => {
    expect(proposalKind(proposal({ config: null }), live)).toBe("delete");
  });

  it("is an update when the agent is live and a create when it is not", () => {
    expect(proposalKind(proposal(), live)).toBe("update");
    expect(proposalKind(proposal({ resource_id: "agent-2" }), live)).toBe("create");
  });
});

describe("proposalAgentName", () => {
  it("prefers the proposed name, then the live name, then the resource id", () => {
    expect(proposalAgentName(proposal({ config: { agent_name: "renamed" } }), { agent_name: "billing-bot" })).toBe(
      "renamed",
    );
    expect(proposalAgentName(proposal({ config: null }), { agent_name: "billing-bot" })).toBe("billing-bot");
    expect(proposalAgentName(proposal({ config: null }), undefined)).toBe("agent-1");
  });
});
