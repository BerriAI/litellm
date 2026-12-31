import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, screen, testQueryClient, waitFor } from "@/../tests/test-utils";
import AgentChanges from "./AgentChanges";

const network = vi.fn<typeof fetch>();
const agents = [{ agent_id: "agent-1", agent_name: "Invoice reader" }] as const;
const change = (id: string, extra: object = {}) => ({
  id,
  resource_id: "agent-1",
  agent_name: "Invoice reader",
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
  actions: ["reject"],
  ...extra,
});
const saved = (version: number, extra: object = {}) => {
  const fields = { kind: "admin_edit", status: "deployed", version, actions: [], ...extra };
  return change(`v${version}`, fields);
};

const url = (input: unknown) => new URL(String(input), "http://localhost");
const listed = () =>
  network.mock.calls
    .map(([input]) => url(input))
    .filter((asked) => asked.pathname === "/v1/change_requests")
    .map((asked) => Object.fromEntries(asked.searchParams));

/** A proxy holding these changes, newest first. */
function proxy(rows: ReturnType<typeof change>[], restore?: () => Response) {
  const stored = [...rows];
  network.mockImplementation(async (input, init) => {
    const { pathname, searchParams } = url(input);
    if (init?.method === "POST") {
      const answer = restore?.() ?? Response.error();
      if (answer.ok) stored.unshift(await answer.clone().json());
      return answer;
    }
    if (pathname === "/v1/change_requests") {
      const status = searchParams.get("status");
      return Response.json({ items: stored.filter((row) => !status || row.status === status), next_cursor: null });
    }
    return Response.json(stored.find((row) => pathname.endsWith(`/${row.id}`)));
  });
}

const show = (admin = true, onDeployed = vi.fn(), searchParams?: Record<string, string>) =>
  renderWithProviders(<AgentChanges admin={admin} userId="sam" agents={agents} onDeployed={onDeployed} />, {
    searchParams,
  });

beforeEach(() => {
  network.mockReset();
  vi.stubGlobal("fetch", network);
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
});

describe("AgentChanges", () => {
  it("opens an admin on what waits for review and returns to the same row", async () => {
    proxy([change("p1"), change("p2", { status: "rejected" })]);
    show();
    const user = userEvent.setup();
    expect(network).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Change requests" }));
    const row = await screen.findByRole("button", { name: /Invoice reader.*Edit/ });
    expect(listed()).toEqual([{ status: "proposed" }]);
    await user.click(row);

    expect(await screen.findByRole("button", { name: "Reject" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Back to the list" }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Invoice reader.*Edit/ })).toHaveFocus());
  });

  it("shows a member their own changes in every state and no versions", async () => {
    proxy([change("p1"), change("p2", { status: "rejected" })]);
    show(false);
    const user = userEvent.setup();

    await user.click(screen.getByRole("button", { name: "My changes" }));

    expect(await screen.findAllByRole("button", { name: /Invoice reader.*Edit/ })).toHaveLength(2);
    expect(listed()).toEqual([{}]);
    expect(screen.queryByRole("tab", { name: "Versions" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("combobox", { name: "Show" }));
    await user.click(await screen.findByRole("option", { name: "Rejected" }));
    await waitFor(() => expect(listed().at(-1)).toEqual({ status: "rejected" }));
  });

  it("shows a deleted agent by its ID and lets none be picked", async () => {
    proxy([]);
    show(true, vi.fn(), { changes: "history", historyAgent: "agent-9" });
    const user = userEvent.setup();

    const picker = await screen.findByRole("combobox", { name: "Agent" });
    expect(picker).toHaveTextContent("agent-9");
    await user.click(picker);
    await user.click(await screen.findByRole("option", { name: "Pick an agent" }));

    expect(picker).toHaveTextContent("Pick an agent");
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("restores an older version on top of the newest one", async () => {
    const restored = saved(4, { kind: "rollback", restored_from: 2 });
    proxy([saved(3), saved(2)], () => Response.json(restored));
    const onDeployed = vi.fn();
    show(true, onDeployed, { changes: "history" });
    const user = userEvent.setup();

    await user.click(screen.getByRole("combobox", { name: "Agent" }));
    await user.click(await screen.findByRole("option", { name: "Invoice reader" }));
    expect(await screen.findByRole("row", { name: /Version 3.* Live / })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /Version 2.*Was live/ })).toBeInTheDocument();
    await user.click(await screen.findByRole("button", { name: /Version 2/ }));
    await user.click(await screen.findByRole("button", { name: "Restore this version" }));
    expect(screen.getByRole("alertdialog")).toHaveTextContent("Version 3 stays in the history.");
    await user.click(screen.getByRole("button", { name: "Restore" }));

    expect(await screen.findByText("Restored version 2")).toBeInTheDocument();
    const [input, init] = network.mock.calls.find(([, options]) => options?.method === "POST") ?? [];
    expect(url(input).pathname).toBe("/v1/agents/agent-1/rollback");
    expect(JSON.parse(String(init?.body))).toEqual({ version: 2, expected_version: 3 });
    expect(onDeployed).toHaveBeenCalledExactlyOnceWith("agent-1");
  });

  it("offers no restore for the newest version", async () => {
    proxy([saved(3), saved(2)]);
    show(true, vi.fn(), { changes: "history", historyAgent: "agent-1", changeId: "v3" });

    expect(await screen.findByText("Version 3")).toBeInTheDocument();
    await waitFor(() => expect(listed()).toHaveLength(1));
    expect(screen.queryByRole("button", { name: "Restore this version" })).not.toBeInTheDocument();
  });

  it("says what to do when a restore is refused", async () => {
    const refused = { detail: { code: "review_required", message: "Restoring would change protected values." } };
    proxy([saved(3), saved(2)], () => Response.json(refused, { status: 409 }));
    show(true, vi.fn(), { changes: "history", historyAgent: "agent-1", changeId: "v2" });
    const user = userEvent.setup();

    await user.click(await screen.findByRole("button", { name: "Restore this version" }));
    await user.click(screen.getByRole("button", { name: "Restore" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("This version cannot be restored as it is.");
    expect(alert).not.toHaveTextContent("Reject");
    expect(alert).toHaveTextContent("Restoring would change protected values.");
  });

  it("leaves focus alone when the list is shown again without going back", async () => {
    proxy([change("p1")]);
    show();
    const user = userEvent.setup();
    const row = () => screen.findByRole("button", { name: /Invoice reader.*Edit/ });
    await user.click(screen.getByRole("button", { name: "Change requests" }));
    await user.click(await row());
    await user.click(await screen.findByRole("button", { name: "Back to the list" }));
    await waitFor(async () => expect(await row()).toHaveFocus());

    await user.click(screen.getByRole("tab", { name: "Versions" }));
    await user.click(screen.getByRole("tab", { name: "Requests" }));
    expect(await row()).not.toHaveFocus();

    await user.click(await row());
    await user.click(await screen.findByRole("button", { name: "Back to the list" }));
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Change requests" }));
    expect(await row()).not.toHaveFocus();
  });
});
