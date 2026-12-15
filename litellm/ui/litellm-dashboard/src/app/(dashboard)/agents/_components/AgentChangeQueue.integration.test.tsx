import React from "react";
import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders as render, testQueryClient } from "@/../tests/test-utils";

import type { Agent } from "@/components/agents/types";
import { decideChangeRequestCall, type ChangeRequest } from "@/components/networking";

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
  is_create: false,
  out_of_date: false,
  status: "proposed",
  version: null,
  config: null,
  live_config: liveAgent,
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
  made_from: 0,
  is_create: true,
  live_config: null,
  resource_id: "agent-new",
  created_by: "bob",
  config: { agent_name: "support-bot", litellm_params: { model: "gpt-4o-mini" } },
};
const create = proposal(newAgent);

const queue = (proposals: ChangeRequest[], props: Partial<React.ComponentProps<typeof AgentChangeQueue>> = {}) => (
  <AgentChangeQueue
    proposals={proposals}
    accessToken="test-token"
    userId="admin-1"
    canDecide
    onDecided={vi.fn()}
    {...props}
  />
);

describe("AgentChangeQueue", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.mocked(decideChangeRequestCall).mockReset();
  });

  it("uses the writer's name even if a different worker still lists the previous name", async () => {
    const user = userEvent.setup();
    const current = { ...liveAgent, agent_name: "latest-billing" };
    const rename = { ...update, config: { ...update.config, agent_name: "proposed-billing" } };
    render(queue([{ ...rename, live_config: current }]));
    await user.click(screen.getByRole("button", { name: "Review proposed-billing" }));
    expect(screen.getByText(/latest-billing/)).toBeInTheDocument();
    expect(screen.queryByText(/billing-bot/)).not.toBeInTheDocument();
  });

  it("lists every proposal with its agent, kind, and proposer", () => {
    render(queue([update, create]));

    const updateRow = screen.getByRole("row", { name: /billing-bot/ });
    expect(within(updateRow).getByText("Update")).toBeInTheDocument();
    expect(within(updateRow).getByText("alice")).toBeInTheDocument();
    const createRow = screen.getByRole("row", { name: /support-bot/ });
    expect(within(createRow).getByText("New agent")).toBeInTheDocument();
    expect(within(createRow).getByText("bob")).toBeInTheDocument();
  });

  it("distinguishes proposals for the same agent name and author by their team", () => {
    const other = { ...create, id: "cr-other", team_id: "team-2", resource_id: "agent-other" };
    render(queue([create, other]));

    for (const team of ["team-1", "team-2"]) {
      const row = screen.getByRole("row", { name: new RegExp(team) });
      expect(within(row).getByRole("button", { name: "Review support-bot" })).toBeEnabled();
    }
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

  it.each([update, proposal({})])("shows an unavailable live agent for $id until its row loads", async (request) => {
    const user = userEvent.setup();
    const { rerender } = render(queue([{ ...request, live_config: null }]));
    await user.click(screen.getByRole("button", { name: /^Review / }));
    expect(screen.getByText("Live agent unavailable")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Deploy" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reject" })).toBeEnabled();
    expect(screen.queryByText("(none)")).not.toBeInTheDocument();
    rerender(queue([request]));
    expect(screen.queryByText("Live agent unavailable")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Deploy" })).toBeEnabled();
  });

  it("diffs a new agent against nothing", async () => {
    const user = userEvent.setup();
    render(queue([create]));

    await user.click(screen.getByRole("button", { name: "Review support-bot" }));

    expect(screen.getAllByText("(none)")).toHaveLength(2);
  });

  it("reviews the proposal snapshot without a separate agent list", async () => {
    const user = userEvent.setup();
    render(queue([update]));
    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));
    expect(screen.getByRole("button", { name: "Deploy" })).toBeEnabled();
  });

  it("shows hidden changes alongside a rename without rendering their contents", async () => {
    const user = userEvent.setup();
    const request = proposal({
      config: { ...liveAgent, agent_name: "renamed", static_headers: null },
      live_config: { ...liveAgent, identity: { name: "fake-private" }, static_headers: null },
      hidden_changes: ["static_headers", "identity", "object_permission", "kill_switch"],
    });
    render(queue([request]));

    await user.click(screen.getByRole("button", { name: "Review renamed" }));

    expect(screen.getByText("agent_name")).toBeInTheDocument();
    expect(screen.getByText("Static headers changed. Values are hidden.")).toBeInTheDocument();
    expect(screen.getByText("Identity settings changed. Values are hidden.")).toBeInTheDocument();
    expect(screen.getByText("Permissions changed. Values are hidden.")).toBeInTheDocument();
    expect(screen.getByText("Kill switch settings changed. Values are hidden.")).toBeInTheDocument();
    expect(screen.queryByText(/fake-|\(none\)/)).not.toBeInTheDocument();
  });

  it("shows a hidden-only header change even when both snapshots omit the headers", async () => {
    const user = userEvent.setup();
    render(queue([proposal({ config: liveAgent, hidden_changes: ["static_headers"] })]));
    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));
    expect(screen.getByText("Static headers changed. Values are hidden.")).toBeInTheDocument();
    expect(screen.queryByText(/No visible differences/)).not.toBeInTheDocument();
  });

  it("shows a stale rate limit without rendering header values or nested secrets", async () => {
    const user = userEvent.setup();
    const config = {
      agent_name: "billing-bot",
      rpm_limit: 15,
      static_headers: { Authorization: "fake-proposal-header" },
      extra_headers: ["fake-header-name"],
      litellm_params: { extra_body: { retention: null, api_key: "fake-proposal-key" } },
      kill_switch: { auth: { token: "fake-kill-switch" } },
      identity: { secret: "fake-identity" },
    };
    const live = { ...liveAgent, rpm_limit: 30, static_headers: { Authorization: "fake-live-header" } };
    render(queue([proposal({ config, out_of_date: true, live_config: live })]));
    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));

    expect(screen.getByText("rpm_limit")).toBeInTheDocument();
    expect(screen.getByText("30")).toBeInTheDocument();
    expect(screen.getByText("15")).toBeInTheDocument();
    expect(screen.getByText(/"retention": null/)).toBeInTheDocument();
    expect(screen.queryAllByText(/fake-/)).toHaveLength(0);
  });

  it("says redacted values cannot be compared instead of claiming the proposal matches the live agent", async () => {
    const user = userEvent.setup();
    const params = { model: "gpt-4o", api_key: "REDACTED_BY_LITELM" };
    const sameAsLive = proposal({
      config: { agent_name: "billing-bot", agent_card_params: liveAgent.agent_card_params, litellm_params: params },
    });
    const live = { ...liveAgent, litellm_params: params } as Agent;
    render(queue([{ ...sameAsLive, live_config: live }]));

    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));

    expect(screen.getByText("litellm_params")).toBeInTheDocument();
    expect(screen.getByText(/cannot be compared with the live agent/)).toBeInTheDocument();
    expect(screen.queryByText("This proposal matches the live agent.")).not.toBeInTheDocument();
  });

  it.each([
    { scenario: "matching visible fields", fields: {} },
    {
      scenario: "omitted headers",
      fields: { static_headers: null, identity: null },
      liveHeaders: { "fake-header-name": "fake-header-value" },
    },
    {
      scenario: "private fields",
      fields: {
        identity: { name: "fake-identity" },
        kill_switch: { name: "fake-switch" },
        object_permission: { name: "fake-permission" },
        other: "fake-unknown",
      },
    },
  ])("limits the comparison to visible differences for $scenario", async ({ fields, liveHeaders }) => {
    const user = userEvent.setup();
    const request = proposal({
      config: {
        agent_name: "billing-bot",
        agent_card_params: liveAgent.agent_card_params,
        litellm_params: { model: "gpt-4o" },
        ...fields,
      },
    });
    const live = { ...liveAgent, static_headers: liveHeaders };
    render(queue([{ ...request, live_config: live }]));

    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));

    expect(
      screen.getByText("No visible differences. Hidden or omitted fields cannot be compared."),
    ).toBeInTheDocument();
    expect(screen.queryByText("(none)")).not.toBeInTheDocument();
    expect(
      screen.queryByText(/matches the live agent|fake-|identity|kill_switch|object_permission/),
    ).not.toBeInTheDocument();
  });

  it("flags an out-of-date proposal and lets the reviewer reject it but not deploy it", async () => {
    const user = userEvent.setup();
    render(queue([{ ...update, out_of_date: true }]));

    expect(screen.getByText("Out of date")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Review billing-bot" }));
    expect(screen.getByRole("button", { name: "Deploy" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reject" })).toBeEnabled();
  });

  it("keeps a stale edit labeled as an update after its agent is deleted", () => {
    render(queue([{ ...update, out_of_date: true, live_config: null }]));

    expect(screen.getByText("Update")).toBeInTheDocument();
    expect(screen.getByText("Out of date")).toBeInTheDocument();
    expect(screen.queryByText("New agent")).not.toBeInTheDocument();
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

  it("keeps a decision pending when the reviewer reopens the same proposal", async () => {
    const user = userEvent.setup();
    const response = Promise.withResolvers<ChangeRequest>();
    vi.mocked(decideChangeRequestCall).mockReturnValueOnce(response.promise);
    render(queue([update, create]));

    const review = (name: string) => screen.getByRole("button", { name: "Review " + name });
    await user.click(review("billing-bot"));
    await user.click(screen.getByRole("button", { name: "Deploy" }));
    await user.click(review("support-bot"));
    expect(screen.getByRole("button", { name: "Deploy" })).toBeEnabled();
    await user.click(review("billing-bot"));

    expect(screen.getByRole("button", { name: "Deploy" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reject" })).toBeDisabled();
    await act(async () => response.resolve({ ...update, status: "deployed" }));
    expect(decideChangeRequestCall).toHaveBeenCalledTimes(1);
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
