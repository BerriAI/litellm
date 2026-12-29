import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "@/../tests/test-utils";
import { toast } from "@/lib/toast";
import { ChangeReview } from "./ChangeReview";

const network = vi.fn<typeof fetch>();
const agents = [{ agent_id: "agent-1", agent_name: "Invoice reader" }] as const;
const diff = {
  changed_public_fields: { "litellm_params.model": { old_json: '"old-model"', proposed_json: '"new-model"' } },
  destinations: {},
  header_names: {},
  protected_changes: [{ path: "litellm_params.api_key", change: "modified" }],
};
const change = (extra: object = {}) => ({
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
  config: { agent_name: "Invoice reader", litellm_params: { model: "new-model", api_key: "REDACTED" } },
  diff,
  suggested_change: null,
  current_version: 2,
  actions: ["deploy", "reject"],
  ...extra,
});
const refusal = (status: number, code: string) => Response.json({ detail: { code, message: "no" } }, { status });
const sent = () =>
  network.mock.calls
    .filter(([, init]) => init?.method === "POST")
    .map(([url, init]) => [new URL(String(url), "http://localhost").pathname, JSON.parse(String(init?.body))]);

/** Answers reads with `row` and each write with the next of `writes`. */
function proxy(row: object, ...writes: (() => Response | Promise<Response>)[]) {
  const queue = writes[Symbol.iterator]();
  network.mockImplementation(async (input, init) => {
    if (String(input).includes("/user/list")) return Response.json({ users: [] });
    if (init?.method !== "POST") return Response.json(row);
    return (queue.next().value ?? (() => Response.error()))();
  });
}

const show = (admin = true, onAgentChanged = vi.fn()) =>
  renderWithProviders(
    <ChangeReview
      id="p1"
      admin={admin}
      userId="alex"
      agents={agents}
      onAgentChanged={onAgentChanged}
      onOpen={vi.fn()}
      onEdit={vi.fn()}
    />,
  );

beforeEach(() => {
  network.mockReset();
  vi.stubGlobal("fetch", network);
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
});

describe("ChangeReview", () => {
  it("shows a reviewer both sides, marks a changed secret and approves once however often they click", async () => {
    const answer = Promise.withResolvers<Response>();
    proxy(change(), () => answer.promise);
    const onAgentChanged = vi.fn();
    show(true, onAgentChanged);

    const approve = await screen.findByRole("button", { name: "Approve" });
    expect(screen.getByText("old-model")).toBeInTheDocument();
    expect(screen.getByText("new-model")).toBeInTheDocument();
    expect(screen.getAllByRole("paragraph").map((line) => line.textContent)).toContain(
      "litellm_params.api_key Changed",
    );
    fireEvent.click(approve);
    fireEvent.click(approve);

    expect(await screen.findByRole("button", { name: "Sending…" })).toBeDisabled();
    expect(onAgentChanged).not.toHaveBeenCalled();
    const approved = { status: "deployed", version: 3, current_version: 3, actions: [], decided_by: "alex" };
    answer.resolve(Response.json(change(approved)));

    expect(await screen.findByText("Decided by alex")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
    expect(sent()).toEqual([["/v1/change_requests/p1/decide", { deploy: true }]]);
    expect(onAgentChanged).toHaveBeenCalledExactlyOnceWith("agent-1");
    expect(toast.success).toHaveBeenCalledWith("Approved. The change is live.");
    expect(screen.getByText("Live")).toBeInTheDocument();
  });

  it("shows the year of an old version", async () => {
    const old = { created_at: "2023-03-04T12:00:00Z", status: "deployed", version: 1, actions: [] };
    proxy(change(old));
    show();

    expect(await screen.findByText(/^sam, Mar 4, 2023, \d\d:\d\d:00 \(.+\)$/)).toBeInTheDocument();
  });

  it("names the team, and says a version that was replaced is no longer live", async () => {
    proxy(change({ status: "deployed", version: 1, actions: [] }));
    const teams = [{ team_id: "team-1", team_alias: "Finance" }];
    renderWithProviders(
      <ChangeReview
        id="p1"
        admin
        userId="alex"
        agents={agents}
        teams={teams}
        onAgentChanged={vi.fn()}
        onOpen={vi.fn()}
        onEdit={vi.fn()}
      />,
    );

    expect(await screen.findByText("Team Finance")).toBeInTheDocument();
    expect(screen.getByText("Was live")).toBeInTheDocument();
  });

  it.each([
    ["the newest version", 2, "Live"],
    ["an earlier version", 1, "Was live"],
  ])("says where an admin edit stands when it is %s", async (_, version, state) => {
    // The proxy sends no current version for a change that is not a proposal.
    const stored = { kind: "admin_edit", status: "deployed", version, current_version: null, actions: [] };
    const edit = change(stored);
    const list = { items: [change({ status: "deployed", version: 2, actions: [] })], next_cursor: null };
    network.mockImplementation(async (url) =>
      Response.json(new URL(String(url), "http://localhost").pathname === "/v1/change_requests" ? list : edit),
    );
    show();

    expect(await screen.findByText(state)).toBeInTheDocument();
  });

  it("claims neither where the versions are not listed", async () => {
    const removed = { kind: "admin_edit", status: "deployed", version: 1, current_version: null, config: null };
    proxy(change({ ...removed, actions: [] }));
    show();

    expect(await screen.findByText("Applied")).toBeInTheDocument();
  });

  it("shows an admin who wrote and who decided a change, by email", async () => {
    const users = [
      { user_id: "sam", user_email: "sam@example.com" },
      { user_id: "kim", user_email: "kim@example.com" },
    ];
    const row = change({ status: "rejected", decided_by: "kim", actions: [] });
    network.mockImplementation(async (input) => Response.json(String(input).includes("/user/list") ? { users } : row));
    show();

    expect(await screen.findByText("Decided by kim@example.com")).toBeInTheDocument();
    expect(screen.getByText(/^sam@example.com,/)).toBeInTheDocument();
  });

  it("tells a member an admin decided, without saying who", async () => {
    const mine = { status: "rejected", created_by: "alex", decided_by: "kim", diff: null, actions: [] };
    proxy(change(mine));
    show(false);

    expect(await screen.findByText("Decided by an admin")).toBeInTheDocument();
    expect(screen.getByText(/^You,/)).toBeInTheDocument();
    expect(network.mock.calls.map(([input]) => String(input)).join()).not.toContain("/user/list");
  });

  it("rejects only with a reason", async () => {
    proxy(change(), () => Response.json(change({ status: "rejected", note: "Wrong model", actions: [] })));
    const onAgentChanged = vi.fn();
    show(true, onAgentChanged);
    const user = userEvent.setup();

    const reject = await screen.findByRole("button", { name: "Reject" });
    expect(reject).toBeDisabled();
    fireEvent.change(screen.getByRole("textbox", { name: /Note to the author/ }), { target: { value: "Wrong model" } });
    await user.click(reject);

    expect(await screen.findByText("Wrong model", { selector: "blockquote" })).toBeInTheDocument();
    expect(sent()).toEqual([["/v1/change_requests/p1/decide", { deploy: false, note: "Wrong model" }]]);
    expect(onAgentChanged).not.toHaveBeenCalled();
  });

  it.each([
    ["a lost answer", () => Response.error(), "No answer came back"],
    ["a moved agent", () => refusal(409, "stale_version"), "The agent changed in the meantime."],
    ["a decision made elsewhere", () => refusal(409, "already_decided"), "Someone already decided this change."],
  ])("blocks another try after %s until the reviewer reloads", async (_, answer, sentence) => {
    proxy(change(), answer);
    const onAgentChanged = vi.fn();
    show(true, onAgentChanged);
    const user = userEvent.setup();

    await user.click(await screen.findByRole("button", { name: "Approve" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(sentence);
    expect(screen.getByRole("button", { name: "Approve" })).toBeDisabled();
    expect(onAgentChanged).toHaveBeenCalledExactlyOnceWith("agent-1");
    await user.click(screen.getByRole("button", { name: "Reload" }));

    expect(await screen.findByRole("button", { name: "Approve" })).toBeEnabled();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("lets a reviewer try again at once when the agent was only busy", async () => {
    proxy(change(), () => refusal(409, "retry_transaction"));
    show();

    await userEvent.setup().click(await screen.findByRole("button", { name: "Approve" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Wait a moment and try again.");
    expect(screen.getByRole("button", { name: "Approve" })).toBeEnabled();
  });

  it("offers only rejection once the agent has moved on", async () => {
    proxy(change({ current_version: 4, actions: ["reject"] }));
    show();

    expect(await screen.findByRole("alert")).toHaveTextContent("can no longer be approved");
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reject" })).toBeInTheDocument();
  });

  it("shows the author what they proposed and lets them withdraw it", async () => {
    const mine = change({ diff: null, actions: ["withdraw"] });
    proxy(mine, () => Response.json({ ...mine, status: "withdrawn", actions: [] }));
    show(false);
    const user = userEvent.setup();

    expect(await screen.findByText("What you proposed")).toBeInTheDocument();
    expect(screen.getByText(/"model": "new-model"/)).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Withdraw" }));

    expect(await screen.findByText("Withdrawn")).toBeInTheDocument();
    expect(sent()).toEqual([["/v1/change_requests/p1/withdraw", {}]]);
  });

  it("says why a change could not be loaded and tries again", async () => {
    network
      .mockResolvedValueOnce(Response.json({ detail: "Not Found" }, { status: 404 }))
      .mockResolvedValueOnce(Response.json(change()));
    show();

    expect(await screen.findByRole("alert")).toHaveTextContent("This is no longer available.");
    await userEvent.setup().click(screen.getByRole("button", { name: "Try again" }));

    expect(await screen.findByRole("button", { name: "Approve" })).toBeInTheDocument();
  });

  it("sends the newest version after a refused restore, and only once that list is read again", async () => {
    const versions = (version: number) =>
      Response.json({ items: [change({ status: "deployed", version, actions: [] })], next_cursor: null });
    const fresh = Promise.withResolvers<Response>();
    const lists = [() => versions(2), () => fresh.promise][Symbol.iterator]();
    network.mockImplementation(async (url, init) => {
      if (init?.method === "POST") return refusal(409, "stale_version");
      if (new URL(String(url), "http://localhost").pathname === "/v1/change_requests") {
        return (lists.next().value ?? (() => Response.error()))();
      }
      return Response.json(change({ status: "deployed", version: 1, actions: [] }));
    });
    const elsewhere = ["agentChanges", "list", "proposed", undefined];
    testQueryClient.setQueryData(elsewhere, { pages: [], pageParams: [] });
    show();
    const user = userEvent.setup();
    const restore = async () => {
      await user.click(await screen.findByRole("button", { name: "Restore this version" }));
      await user.click(await screen.findByRole("button", { name: "Restore" }));
    };

    await restore();
    await screen.findByRole("alert");
    expect(testQueryClient.getQueryData(elsewhere)).toBeUndefined();
    await user.click(screen.getByRole("button", { name: "Reload" }));
    await waitFor(() => expect(testQueryClient.isFetching()).toBe(1));
    expect(screen.getByRole("button", { name: "Restore this version" })).toBeDisabled();

    fresh.resolve(versions(3));
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
    await restore();

    expect(sent().map(([, body]) => body.expected_version)).toEqual([2, 3]);
  });

  it("stays blocked while the reload runs and when it fails", async () => {
    const second = Promise.withResolvers<Response>();
    const reads = [
      () => Response.json(change()),
      () => second.promise,
      () => Response.json(change({ current_version: 3 })),
    ][Symbol.iterator]();
    network.mockImplementation(async (input, init) => {
      if (String(input).includes("/user/list")) return Response.json({ users: [] });
      if (init?.method === "POST") return refusal(409, "stale_version");
      return (reads.next().value ?? (() => Response.error()))();
    });
    show();
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Approve" }));
    const reload = await screen.findByRole("button", { name: "Reload" });

    await user.click(reload);
    expect(screen.getByRole("button", { name: "Approve" })).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent("The agent changed in the meantime.");

    second.resolve(Response.error());
    await waitFor(() => expect(testQueryClient.isFetching()).toBe(0));
    expect(screen.getByRole("button", { name: "Approve" })).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent("The agent changed in the meantime.");

    await user.click(reload);
    expect(await screen.findByText("The agent changed after this was written", { exact: false })).toBeInTheDocument();
    expect(screen.queryByText("The agent changed in the meantime.", { exact: false })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Approve" })).toBeEnabled();
  });

  it("says when the versions could not be read, and offers Restore once they are", async () => {
    const saved = change({ status: "deployed", version: 2, actions: [] });
    const lookups = [() => Response.error(), () => Response.json({ items: [{ ...saved, version: 3 }] })][
      Symbol.iterator
    ]();
    network.mockImplementation(async (input) => {
      const { pathname } = new URL(String(input), "http://localhost");
      return pathname === "/v1/change_requests"
        ? (lookups.next().value ?? (() => Response.error()))()
        : Response.json(saved);
    });
    show();

    expect(await screen.findByRole("alert")).toHaveTextContent("This could not be loaded. Try again.");
    expect(screen.queryByRole("button", { name: "Restore this version" })).not.toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "Try again" }));

    expect(await screen.findByRole("button", { name: "Restore this version" })).toBeEnabled();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
