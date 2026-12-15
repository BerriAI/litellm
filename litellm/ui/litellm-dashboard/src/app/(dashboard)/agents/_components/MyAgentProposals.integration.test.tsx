import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { Agent } from "@/components/agents/types";
import type { Team } from "@/components/key_team_helpers/key_list";
import { proposeAgentChangeCall, withdrawChangeRequestCall, type ChangeRequest } from "@/components/networking";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";

import MyAgentProposals from "./MyAgentProposals";

vi.mock("@/components/networking", () => ({
  proposeAgentChangeCall: vi.fn(),
  withdrawChangeRequestCall: vi.fn(),
}));

const liveAgent = { agent_id: "agent-1", agent_name: "billing-bot" } as Agent;
const team = { team_id: "team-1", team_alias: "Platform" } as Team;

const proposal = (overrides: Partial<ChangeRequest>): ChangeRequest => ({
  id: "cr-1",
  resource_type: "agent",
  resource_id: "agent-1",
  made_from: 1,
  is_create: false,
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

const renderPanel = (proposals: ChangeRequest[], handlers = { onChanged: vi.fn(), onProposeAgain: vi.fn() }) => {
  render(<MyAgentProposals proposals={proposals} agents={[liveAgent]} accessToken="test-token" {...handlers} />);
  return handlers;
};

describe("MyAgentProposals", () => {
  beforeEach(() => {
    vi.mocked(proposeAgentChangeCall).mockReset();
    vi.mocked(withdrawChangeRequestCall)
      .mockReset()
      .mockResolvedValue(proposal({ status: "withdrawn" }));
    vi.mocked(toast.success).mockReset();
    vi.mocked(toast.error).mockReset();
  });

  it("shows each proposal's status and the admin's note", () => {
    const rejectedFaq: Partial<ChangeRequest> = {
      id: "cr-2",
      resource_id: "agent-2",
      config: { agent_name: "faq-bot" },
      status: "rejected",
      note: "Use the shared model",
    };
    renderPanel([proposal({ id: "cr-1" }), proposal(rejectedFaq)]);

    const waiting = screen.getByRole("row", { name: /billing-bot/ });
    expect(within(waiting).getByText("Waiting for review")).toBeInTheDocument();
    const rejected = screen.getByRole("row", { name: /faq-bot/ });
    expect(within(rejected).getByText("Rejected")).toBeInTheDocument();
    expect(within(rejected).getByText("Use the shared model")).toBeInTheDocument();
  });

  it("withdraws a proposal that is still waiting and reloads the list", async () => {
    const user = userEvent.setup();
    const { onChanged } = renderPanel([proposal({})]);

    await user.click(screen.getByRole("button", { name: "Withdraw the change to billing-bot" }));

    expect(withdrawChangeRequestCall).toHaveBeenCalledWith("test-token", "cr-1");
    expect(toast.success).toHaveBeenCalledWith("Withdrew the change to billing-bot");
    expect(onChanged).toHaveBeenCalledTimes(1);
  });

  it("blocks duplicate withdrawals during the request and while the list refreshes", async () => {
    const user = userEvent.setup();
    vi.mocked(withdrawChangeRequestCall).mockImplementationOnce(() => new Promise(() => {}));
    const { onChanged } = renderPanel([
      proposal({ id: "first" }),
      proposal({ id: "second", resource_id: "agent-2", config: { agent_name: "faq-bot" } }),
    ]);
    const first = screen.getByRole("button", { name: "Withdraw the change to billing-bot" });
    const second = screen.getByRole("button", { name: "Withdraw the change to faq-bot" });

    await user.click(first);
    await user.click(second);

    expect(onChanged).toHaveBeenCalledOnce();
    expect(second).toBeDisabled();
    expect(first).toBeDisabled();
    await user.click(second);
    await user.click(first);
    expect(withdrawChangeRequestCall).toHaveBeenCalledTimes(2);
  });

  it("submits only one withdrawal before disabled state renders", async () => {
    renderPanel([proposal({})]);
    const button = screen.getByRole("button", { name: "Withdraw the change to billing-bot" });
    await act(async () => {
      button.click();
      button.click();
    });
    expect(withdrawChangeRequestCall).toHaveBeenCalledTimes(1);
    expect(button).toBeDisabled();
  });

  it("submits only one deletion retry before disabled state renders", async () => {
    const user = userEvent.setup();
    vi.mocked(proposeAgentChangeCall).mockResolvedValue(proposal({ config: null }));
    render(
      <MyAgentProposals
        proposals={[proposal({ status: "rejected", config: null })]}
        agents={[liveAgent]}
        accessToken="test-token"
        teams={[team]}
        onChanged={vi.fn()}
      />,
    );
    await user.click(screen.getByRole("button", { name: /again/ }));
    const confirm = await screen.findByRole("button", { name: "Propose deletion" });
    await act(async () => {
      confirm.click();
      confirm.click();
    });
    expect(proposeAgentChangeCall).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: /again/ })).toBeDisabled();
  });

  it("lets the author retry a failed withdrawal", async () => {
    const user = userEvent.setup();
    vi.mocked(withdrawChangeRequestCall).mockRejectedValueOnce(new Error("Retry later"));
    renderPanel([proposal({})]);
    const button = screen.getByRole("button", { name: "Withdraw the change to billing-bot" });

    await user.click(button);
    expect(button).toBeEnabled();
    await user.click(button);
    expect(withdrawChangeRequestCall).toHaveBeenCalledTimes(2);
    expect(button).toBeDisabled();
  });

  it("shows the server's reason when the withdraw fails, such as a proposal an admin already decided", async () => {
    const user = userEvent.setup();
    vi.mocked(withdrawChangeRequestCall).mockRejectedValue(
      new ApiError("Change request cr-1 is already decided", 409, {}),
    );
    const { onChanged } = renderPanel([proposal({})]);

    await user.click(screen.getByRole("button", { name: "Withdraw the change to billing-bot" }));

    expect(toast.error).toHaveBeenCalledWith("Could not withdraw the change to billing-bot", {
      description: "Change request cr-1 is already decided",
    });
    expect(onChanged).toHaveBeenCalledTimes(1);
  });

  it("offers propose again once a proposal is out of date, rejected, or withdrawn, and not before", async () => {
    const user = userEvent.setup();
    const { onProposeAgain } = renderPanel([
      proposal({ id: "cr-waiting", resource_id: "agent-3", config: { agent_name: "fresh-bot" } }),
      proposal({ id: "cr-stale", out_of_date: true }),
    ]);

    expect(screen.queryByRole("button", { name: "Propose the change to fresh-bot again" })).not.toBeInTheDocument();
    expect(screen.getByText("Out of date")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Propose the change to billing-bot again" }));

    expect(onProposeAgain).toHaveBeenCalledWith(expect.objectContaining({ id: "cr-stale" }));
  });

  it("shows no change kind and offers no propose again until the live agents have loaded", () => {
    const rejected = proposal({ status: "rejected" });
    const handlers = { onChanged: vi.fn(), onProposeAgain: vi.fn() };
    const { rerender } = render(
      <MyAgentProposals proposals={[rejected]} agents={null} accessToken="test-token" {...handlers} />,
    );

    expect(screen.getByText("billing-bot")).toBeInTheDocument();
    expect(screen.queryByText("Update")).not.toBeInTheDocument();
    expect(screen.queryByText("New agent")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Propose the change to billing-bot again" })).not.toBeInTheDocument();

    rerender(<MyAgentProposals proposals={[rejected]} agents={[liveAgent]} accessToken="test-token" {...handlers} />);
    expect(screen.getByText("Update")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Propose the change to billing-bot again" })).toBeInTheDocument();
  });

  it("shows the deployed version without relabeling a new agent as an update", () => {
    const deployed = { status: "deployed", made_from: 0, is_create: true, version: 1 } as const;
    renderPanel([proposal(deployed)]);

    expect(screen.getByText("Version 1")).toBeInTheDocument();
    expect(screen.queryByText("Update")).not.toBeInTheDocument();
  });

  it("prevents a second deletion retry while refreshing and while its replacement is pending", async () => {
    const user = userEvent.setup();
    const previous = proposal({ status: "rejected", config: null });
    const pending = proposal({ id: "cr-2", config: null });
    vi.mocked(proposeAgentChangeCall).mockResolvedValue(pending);
    const props = { agents: [liveAgent], accessToken: "test-token", teams: [team], onChanged: vi.fn() };
    const { rerender } = render(<MyAgentProposals {...props} proposals={[previous]} />);

    await user.click(screen.getByRole("button", { name: /again/ }));
    await user.click(await screen.findByRole("button", { name: "Propose deletion" }));
    expect(props.onChanged).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: /again/ })).toBeDisabled();
    rerender(<MyAgentProposals {...props} proposals={[pending, previous]} />);
    expect(screen.queryByRole("button", { name: /again/ })).not.toBeInTheDocument();
    rerender(<MyAgentProposals {...props} proposals={[previous]} />);
    expect(screen.getByRole("button", { name: /again/ })).toBeEnabled();
    expect(proposeAgentChangeCall).toHaveBeenCalledTimes(1);
  });

  it("reloads a withdrawn deletion after the proxy refuses the retry", async () => {
    const user = userEvent.setup();
    const onChanged = vi.fn();
    const withdrawn = proposal({ status: "withdrawn", config: null, made_from: 0 });
    vi.mocked(proposeAgentChangeCall).mockRejectedValue(new ApiError("Agent no longer exists", 404, {}));
    render(
      <MyAgentProposals
        proposals={[withdrawn]}
        agents={[liveAgent]}
        accessToken="test-token"
        teams={[team]}
        onChanged={onChanged}
      />,
    );

    await user.click(screen.getByRole("button", { name: /again/ }));
    await user.click(await screen.findByRole("button", { name: "Propose deletion" }));
    const expectedDeletion = {
      resourceId: "agent-1",
      change: null,
      teamId: "team-1",
      expectedVersion: withdrawn.made_from,
    };
    expect(proposeAgentChangeCall).toHaveBeenCalledWith("test-token", expectedDeletion);
    expect(toast.error).toHaveBeenCalledWith("Failed to propose the change", { description: "Agent no longer exists" });
    expect(onChanged).toHaveBeenCalledTimes(1);
  });

  it.each<[string, { agents?: Agent[] | null; teams?: Team[]; proposals?: ChangeRequest[] }]>([
    ["the agent disappears", { agents: [] }],
    ["the live agent list becomes unavailable", { agents: null }],
    ["the user loses the original team", { teams: [{ ...team, team_id: "other" }] }],
    ["the proposal leaves the list", { proposals: [] }],
    ["the proposal lands", { proposals: [proposal({ status: "deployed", config: null })] }],
    ["the proposal is current", { proposals: [proposal({ config: null })] }],
  ])("dismisses a deletion confirmation when %s", async (_reason, changes) => {
    const user = userEvent.setup();
    const props = {
      proposals: [proposal({ out_of_date: true, config: null })],
      teams: [team],
      agents: [liveAgent],
      accessToken: "test-token",
      onChanged: vi.fn(),
      onProposeAgain: vi.fn(),
    };
    const { rerender } = render(<MyAgentProposals {...props} />);
    await user.click(screen.getByRole("button", { name: /again/ }));
    expect(await screen.findByRole("alertdialog")).toBeVisible();

    rerender(<MyAgentProposals {...props} {...changes} />);
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /again/ })).not.toBeInTheDocument();
    expect(props.onProposeAgain).not.toHaveBeenCalled();
    expect(proposeAgentChangeCall).not.toHaveBeenCalled();
  });

  it("requires a new confirmation if a stale deletion is rejected", async () => {
    const user = userEvent.setup();
    const props = { teams: [team], agents: [liveAgent], accessToken: "test-token", onChanged: vi.fn() };
    const deletion = proposal({ out_of_date: true, config: null });
    const { rerender } = render(<MyAgentProposals {...props} proposals={[deletion]} />);
    await user.click(screen.getByRole("button", { name: /again/ }));
    expect(await screen.findByRole("alertdialog")).toBeVisible();

    rerender(<MyAgentProposals {...props} proposals={[{ ...deletion, status: "rejected", out_of_date: false }]} />);
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(proposeAgentChangeCall).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: /again/ }));
    await user.click(await screen.findByRole("button", { name: "Propose deletion" }));
    const expectedDeletion = {
      resourceId: liveAgent.agent_id,
      teamId: team.team_id,
      expectedVersion: deletion.made_from,
      change: null,
    };
    expect(proposeAgentChangeCall).toHaveBeenCalledExactlyOnceWith("test-token", expectedDeletion);
  });

  it("keeps an edit for a missing agent in history without offering to create an agent", () => {
    renderPanel([proposal({ resource_id: "deleted", out_of_date: true })]);

    expect(screen.getByText("Update")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /again/ })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Withdraw the change to billing-bot" })).toBeInTheDocument();
  });

  it("offers no withdraw once a proposal is decided", () => {
    renderPanel([proposal({ status: "deployed" })]);

    expect(screen.queryByRole("button", { name: /Withdraw/ })).not.toBeInTheDocument();
  });
});
