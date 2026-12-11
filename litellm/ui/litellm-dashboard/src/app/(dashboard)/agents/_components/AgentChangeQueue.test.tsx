import React from "react";
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { Agent } from "@/components/agents/types";
import type { ChangeRequest } from "@/components/networking";

import AgentChangeQueue from "./AgentChangeQueue";

const liveAgent = {
  agent_id: "agent-1",
  agent_name: "billing-bot",
  litellm_params: { model: "gpt-4o" },
  agent_card_params: { name: "Billing", description: "Answers billing questions" },
} as Agent;

const proposal = (overrides: Partial<ChangeRequest>): ChangeRequest => ({
  id: "cr-1",
  resource_type: "agent",
  resource_id: "agent-1",
  made_from: 1,
  out_of_date: false,
  status: "proposed",
  version: null,
  config: null,
  team_id: "team-1",
  created_by: "alice",
  decided_by: null,
  note: null,
  created_at: "2026-12-01T10:00:00Z",
  decided_at: null,
  ...overrides,
});

const update = proposal({
  id: "cr-update",
  config: {
    agent_name: "billing-bot",
    litellm_params: { model: "gpt-4o" },
    agent_card_params: { name: "Billing", description: "Answers billing and invoice questions" },
  },
});
const newAgent: Partial<ChangeRequest> = {
  id: "cr-create",
  resource_id: "agent-new",
  created_by: "bob",
  config: { agent_name: "support-bot", litellm_params: { model: "gpt-4o-mini" } },
};
const create = proposal(newAgent);

const queue = (proposals: ChangeRequest[], props: Partial<React.ComponentProps<typeof AgentChangeQueue>> = {}) => (
  <AgentChangeQueue proposals={proposals} agents={[liveAgent]} {...props} />
);

describe("AgentChangeQueue", () => {
  it("lists every proposal with its agent, kind, and proposer", () => {
    render(queue([update, create]));

    const updateRow = screen.getByRole("row", { name: /billing-bot/ });
    expect(within(updateRow).getByText("Update")).toBeInTheDocument();
    expect(within(updateRow).getByText("alice")).toBeInTheDocument();
    const createRow = screen.getByRole("row", { name: /support-bot/ });
    expect(within(createRow).getByText("New agent")).toBeInTheDocument();
    expect(within(createRow).getByText("bob")).toBeInTheDocument();
  });

  it("flags a proposal made from a version the agent has moved past", () => {
    render(queue([{ ...update, out_of_date: true }]));

    expect(screen.getByText("Out of date")).toBeInTheDocument();
  });

  it("shows no change kind until the live agents have loaded", () => {
    const { rerender } = render(queue([update, create], { agents: null }));

    expect(screen.getByText("billing-bot")).toBeInTheDocument();
    expect(screen.queryByText("Update")).not.toBeInTheDocument();
    expect(screen.queryByText("New agent")).not.toBeInTheDocument();

    rerender(queue([update, create]));
    expect(screen.getByText("Update")).toBeInTheDocument();
    expect(screen.getByText("New agent")).toBeInTheDocument();
  });

  it("says so when nothing is waiting", () => {
    render(queue([]));

    expect(screen.getByText("No proposed changes.")).toBeInTheDocument();
  });
});
