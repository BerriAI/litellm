import React from "react";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { Agent } from "@/components/agents/types";
import type { ChangeRequest } from "@/components/networking";

import AgentChangeQueue from "./AgentChangeQueue";

vi.mock("@/components/networking", () => ({
  decideChangeRequestCall: vi.fn(),
}));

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
  <AgentChangeQueue
    proposals={proposals}
    agents={[liveAgent]}
    accessToken="test-token"
    userId="admin-1"
    canDecide
    onDecided={vi.fn()}
    {...props}
  />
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

  it("shows the snapshot against the live agent for the changed fields only", async () => {
    const user = userEvent.setup();
    render(queue([update]));

    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));

    expect(screen.getByText("agent_card_params")).toBeInTheDocument();
    expect(screen.queryByText("litellm_params")).not.toBeInTheDocument();
    expect(screen.getByText(/Answers billing and invoice questions/)).toBeInTheDocument();
    expect(screen.getByText(/Answers billing questions/)).toBeInTheDocument();
  });

  it("diffs a new agent against nothing", async () => {
    const user = userEvent.setup();
    render(queue([create]));

    await user.click(screen.getByRole("button", { name: "Review support-bot" }));

    expect(screen.getAllByText("(none)")).toHaveLength(2);
  });

  it("offers no Review button until the live agents have loaded", () => {
    const { rerender } = render(queue([update], { agents: null }));

    expect(screen.queryByRole("button", { name: "Review billing-bot" })).not.toBeInTheDocument();

    rerender(queue([update]));
    expect(screen.getByRole("button", { name: "Review billing-bot" })).toBeInTheDocument();
  });

  it("says redacted values cannot be compared instead of claiming the proposal matches the live agent", async () => {
    const user = userEvent.setup();
    const params = { model: "gpt-4o", api_key: "REDACTED_BY_LITELM" };
    const sameAsLive = proposal({
      config: { agent_name: "billing-bot", agent_card_params: liveAgent.agent_card_params, litellm_params: params },
    });
    const live = { ...liveAgent, litellm_params: params } as Agent;
    render(queue([sameAsLive], { agents: [live] }));

    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));

    expect(screen.getByText("litellm_params")).toBeInTheDocument();
    expect(screen.getByText(/cannot be compared with the live agent/)).toBeInTheDocument();
    expect(screen.queryByText("This proposal matches the live agent.")).not.toBeInTheDocument();
  });

  it("still says the proposal matches the live agent when no secret is involved", async () => {
    const user = userEvent.setup();
    const sameAsLive = proposal({
      config: {
        agent_name: "billing-bot",
        agent_card_params: liveAgent.agent_card_params,
        litellm_params: { model: "gpt-4o" },
      },
    });
    render(queue([sameAsLive]));

    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));

    expect(screen.getByText("This proposal matches the live agent.")).toBeInTheDocument();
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

  it("offers deploy and reject on a proposal someone else made", async () => {
    const user = userEvent.setup();
    render(queue([update]));

    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));

    expect(screen.getByRole("button", { name: "Deploy" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reject" })).toBeInTheDocument();
  });

  it("offers no decision on the admin's own proposal or to a view-only admin", async () => {
    const user = userEvent.setup();
    const { rerender } = render(queue([update], { userId: "alice" }));
    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));
    expect(screen.queryByRole("button", { name: "Deploy" })).not.toBeInTheDocument();

    rerender(queue([update], { canDecide: false }));
    expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();
  });
});
