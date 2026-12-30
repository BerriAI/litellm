import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "@/../tests/test-utils";
import AgentChanges from "./AgentChanges";

const network = vi.fn<typeof fetch>();
const agent = {
  agent_id: "agent-1",
  agent_name: "Invoice reader",
  version: 2,
  agent_card_params: { description: "Reads invoices", url: "https://proxy.example/a2a/agent-1", skills: [] },
  litellm_params: { model: "old-model" },
};
const team = (id: string, alias: string, member = "sam") => ({
  team_id: id,
  team_alias: alias,
  blocked: false,
  members_with_roles: [{ user_id: member, role: "user" }],
});
const stored = (extra: object = {}) => ({
  id: "p1",
  resource_id: "agent-1",
  team_id: "team-1",
  kind: "proposal_edit",
  made_from: 2,
  version: null,
  restored_from: null,
  status: "proposed",
  created_by: "sam",
  created_at: "2026-09-01T12:00:00Z",
  decided_by: null,
  note: null,
  config: { agent_name: "Invoice reader" },
  diff: null,
  suggested_change: null,
  current_version: 2,
  actions: ["withdraw"],
  ...extra,
});

const url = (input: unknown) => new URL(String(input), "http://localhost");
const sent = () =>
  network.mock.calls.filter(([, init]) => init?.method === "POST").map(([, init]) => JSON.parse(String(init?.body)));

type World = { teams: object[]; agents: (typeof agent)[]; change: ReturnType<typeof stored>; agentFailures: number };

/** Answers reads from `world`, and each write with the next of `writes`. */
function proxy(world: Partial<World>, ...writes: (() => Response)[]) {
  const state: World = {
    teams: [team("team-1", "Finance")],
    agents: [agent],
    change: stored(),
    agentFailures: 0,
    ...world,
  };
  const failures = Array.from({ length: world.agentFailures ?? 0 }, () => Response.error())[Symbol.iterator]();
  const queue = writes[Symbol.iterator]();
  network.mockImplementation(async (input, init) => {
    const { pathname } = url(input);
    if (init?.method === "POST") return (queue.next().value ?? (() => Response.error()))();
    if (pathname === "/team/list") return Response.json(state.teams);
    if (pathname === "/v1/change_requests/agents") return failures.next().value ?? Response.json(state.agents);
    if (pathname === "/v1/change_requests") return Response.json({ items: [], next_cursor: null });
    return Response.json(state.change);
  });
  return state;
}

const refusal = (status: number, code: string, field?: string) => () =>
  Response.json({ detail: { code, message: "Destination not allowed.", field } }, { status });

async function open(searchParams: Record<string, string> = { changes: "propose" }) {
  renderWithProviders(<AgentChanges admin={false} userId="sam" agents={[]} onDeployed={vi.fn()} />, { searchParams });
  return userEvent.setup();
}

const box = (name: string) => screen.getByRole("textbox", { name });
const write = (name: string, value: string) => fireEvent.change(box(name), { target: { value } });

async function choose(user: ReturnType<typeof userEvent.setup>, picker: HTMLElement, option: string) {
  await user.click(picker);
  await user.click(await screen.findByRole("option", { name: option }));
}

async function pickAgent(user: ReturnType<typeof userEvent.setup>) {
  await choose(user, await screen.findByRole("combobox", { name: "Agent" }), "Invoice reader");
}

beforeEach(() => {
  network.mockReset();
  vi.stubGlobal("fetch", network);
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
});

describe("proposing a change", () => {
  it("sends only what the member changed and then shows it waiting for review", async () => {
    proxy({}, () => Response.json(stored(), { status: 201 }));
    const user = await open({});

    await user.click(screen.getByRole("button", { name: "Propose a change" }));
    await pickAgent(user);
    expect(box("Description")).toHaveValue("Reads invoices");
    expect(screen.getByRole("button", { name: "Send for review" })).toBeDisabled();
    write("Model", "new-model");
    await user.click(screen.getByRole("button", { name: "Send for review" }));

    expect(await screen.findByRole("button", { name: "Withdraw" })).toBeInTheDocument();
    expect(sent()).toEqual([
      {
        resource_type: "agent",
        team_id: "team-1",
        resource_id: "agent-1",
        made_from: 2,
        change: { litellm_params: { model: "new-model" } },
      },
    ]);
  });

  it("asks which team when there is more than one, and offers only the member's own", async () => {
    proxy({ teams: [team("team-1", "Finance"), team("team-2", "Legal"), team("team-3", "Other", "alex")] });
    const user = await open();

    const teams = await screen.findByRole("combobox", { name: "Team" });
    await user.click(teams);
    expect((await screen.findAllByRole("option", { name: /Finance|Legal|Other/ })).map((o) => o.textContent)).toEqual([
      "Finance",
      "Legal",
    ]);
    await user.keyboard("{Escape}");
    expect(screen.getByRole("button", { name: "Send for review" })).toBeDisabled();
    expect(network.mock.calls.map(([input]) => url(input).pathname)).not.toContain("/v1/change_requests/agents");
    await choose(user, teams, "Legal");
    await waitFor(() => expect(url(network.mock.calls.at(-1)?.[0]).searchParams.get("team_id")).toBe("team-2"));
  });

  it("keeps a new agent's fields when the team changes, and drops the other team's refusal", async () => {
    proxy({ teams: [team("team-1", "Finance"), team("team-2", "Legal")] }, refusal(403, "membership_required"));
    const user = await open();
    const teams = await screen.findByRole("combobox", { name: "Team" });
    write("Name", "Claims bot");
    write("Agent URL", "https://claims.example");

    await choose(user, teams, "Finance");
    expect(box("Name")).toHaveValue("Claims bot");
    await user.click(screen.getByRole("button", { name: "Send for review" }));
    await screen.findByRole("alert");
    await choose(user, teams, "Legal");

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(box("Name")).toHaveValue("Claims bot");
    expect(screen.getByRole("button", { name: "Send for review" })).toBeEnabled();
  });

  it("starts the form over when another agent is picked", async () => {
    proxy({});
    const user = await open();
    await pickAgent(user);
    write("Model", "typed-model");

    await choose(user, screen.getByRole("combobox", { name: "Agent" }), "A new agent");

    expect(box("Model")).toHaveValue("");
  });

  it("keeps a new agent's draft when the team is set back to none", async () => {
    proxy({ teams: [team("team-1", "Finance"), team("team-2", "Legal")] });
    const user = await open();
    const teams = await screen.findByRole("combobox", { name: "Team" });
    await choose(user, teams, "Finance");
    write("Name", "Claims bot");

    await choose(user, teams, "Pick a team");

    expect(box("Name")).toHaveValue("Claims bot");
    expect(screen.getByRole("status")).toHaveTextContent("Check the field: Team.");
  });

  it("locks the pickers while sending, and after a lost answer sends nothing else until checked", async () => {
    proxy({ agents: [agent, { ...agent, agent_id: "agent-2", agent_name: "Claims bot" }] });
    const lost = Promise.withResolvers<Response>();
    const answer = network.getMockImplementation()!;
    network.mockImplementation(async (input, init) => (init?.method === "POST" ? lost.promise : answer(input, init)));
    const user = await open();
    await pickAgent(user);
    const agents = screen.getByRole("combobox", { name: "Agent" });
    const teams = screen.getByRole("combobox", { name: "Team" });
    write("Model", "new-model");
    await user.click(screen.getByRole("button", { name: "Send for review" }));

    await waitFor(() => expect(agents).toBeDisabled());
    expect(teams).toBeDisabled();
    lost.resolve(Response.error());
    await screen.findByRole("alert");
    await choose(user, agents, "Claims bot");
    write("Model", "new-model");

    expect(screen.getByRole("alert")).toHaveTextContent("No answer came back");
    expect(screen.getByRole("button", { name: "Send for review" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "I checked, send again" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Send for review" })).toBeEnabled());
    expect(sent()).toHaveLength(1);
  });

  it("tells someone without a team what to do", async () => {
    proxy({ teams: [] });
    await open();

    expect(await screen.findByRole("alert")).toHaveTextContent("Ask an admin to add you.");
  });

  it("says so when the picked team cannot edit the agent of an earlier proposal", async () => {
    const rejected = stored({ status: "rejected", actions: [], suggested_change: { litellm_params: { model: "m" } } });
    proxy({ change: rejected, agents: [] });
    const user = await open({ changes: "queue", changeId: "p1" });

    await user.click(await screen.findByRole("button", { name: "Edit and send again" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("This team cannot edit this agent.");
    expect(screen.getByRole("combobox", { name: "Agent" })).toHaveTextContent("agent-1");
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Send for review" })).not.toBeInTheDocument();
  });

  it("waits for the agents of an earlier proposal without warning", async () => {
    const rejected = stored({ status: "rejected", actions: [], suggested_change: { litellm_params: { model: "m" } } });
    proxy({ change: rejected });
    const answer = network.getMockImplementation()!;
    network.mockImplementation(async (input, init) =>
      url(input).pathname === "/v1/change_requests/agents" ? new Promise<Response>(() => {}) : answer(input, init),
    );
    const user = await open({ changes: "queue", changeId: "p1" });

    await user.click(await screen.findByRole("button", { name: "Edit and send again" }));

    expect(await screen.findByRole("status")).toHaveTextContent("Loading…");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("offers to try again when the agents could not be listed", async () => {
    proxy({ agentFailures: 1 });
    const user = await open();

    expect(await screen.findByRole("alert")).toHaveTextContent("This could not be loaded.");
    await user.click(screen.getByRole("button", { name: "Try again" }));

    await user.click(screen.getByRole("combobox", { name: "Agent" }));
    expect(await screen.findByRole("option", { name: "Invoice reader" })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("sends again only once the agent that moved on has been read again", async () => {
    const world = proxy({}, refusal(409, "stale_version"), () => Response.json(stored(), { status: 201 }));
    const user = await open();
    await pickAgent(user);
    write("Model", "new-model");
    await user.click(screen.getByRole("button", { name: "Send for review" }));
    const reload = await screen.findByRole("button", { name: "Reload" });
    const fresh = Promise.withResolvers<Response>();
    const answer = network.getMockImplementation()!;
    network.mockImplementation(async (input, init) =>
      url(input).pathname === "/v1/change_requests/agents" ? fresh.promise : answer(input, init),
    );

    await user.click(reload);
    expect(screen.getByRole("button", { name: "Send for review" })).toBeDisabled();
    world.agents = [{ ...agent, version: 3 }];
    fresh.resolve(Response.json(world.agents));
    await waitFor(() => expect(screen.getByRole("button", { name: "Send for review" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Send for review" }));

    await waitFor(() => expect(sent()).toHaveLength(2));
    expect(sent().map((body) => body.made_from)).toEqual([2, 3]);
  });

  it("lets the author edit a rejected proposal and send it again", async () => {
    const suggested_change = { litellm_params: { model: "big-model" } };
    const answer = { status: "rejected", note: "Use the smaller model", actions: [] };
    const rejected = stored({ ...answer, suggested_change });
    proxy({ change: rejected }, () => Response.json(stored({ id: "p2" }), { status: 201 }));
    const user = await open({ changes: "queue", changeId: "p1" });

    await user.click(await screen.findByRole("button", { name: "Edit and send again" }));
    expect(await screen.findByRole("textbox", { name: "Model" })).toHaveValue("big-model");
    expect(screen.getByText("Use the smaller model", { selector: "blockquote" })).toBeInTheDocument();
    write("Model", "small-model");
    await user.click(screen.getByRole("button", { name: "Send for review" }));

    await waitFor(() => expect(sent()).toHaveLength(1));
    expect(sent()[0]).toMatchObject({ resource_id: "agent-1", change: { litellm_params: { model: "small-model" } } });
  });
});
