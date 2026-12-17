import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Team } from "@/components/key_team_helpers/key_list";
import { registerAuthTokenGetter, registerBaseUrlGetter } from "@/lib/http/runtime";
import { registerControlPlaneProxy } from "@/lib/http/controlPlaneProxy";
import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import AgentChanges from "./AgentChanges";
import type { ChangeDetail } from "./changeRequests";
import type { ManagedAgent } from "./proposalDraft";

const agent: ManagedAgent = {
  agent_name: "Catalog",
  agent_id: "a",
  agent_card_params: { description: "before", skills: [] },
  litellm_params: { cost_per_query: 1 },
  object_permission: null,
  identity_managed: false,
  jwt_auth_configured: false,
  enabled: true,
  execution_mode: "both",
  version: 3,
};

const team: Team = {
  team_id: "t",
  team_alias: "Engineers",
  members_with_roles: [{ role: "user", user_id: "member" }],
  created_at: "2026-01-01",
  models: [],
  keys: [],
  max_budget: null,
  budget_duration: null,
  rpm_limit: null,
  tpm_limit: null,
  organization_id: "org",
  spend: 0,
};

const row: ChangeDetail = {
  id: "p",
  resource_id: "a",
  team_id: "t",
  resource_type: "agent",
  kind: "proposal_edit",
  made_from: 3,
  version: null,
  current_version: 3,
  created_at: "2026-01-02T10:00:00Z",
  created_by: "member",
  status: "proposed",
  decided_at: null,
  decided_by: null,
  restored_from: null,
  actions: ["reject", "deploy"],
  note: null,
  config: { agent_name: "Catalog", agent_card_params: { description: "after" } },
  suggested_change: null,
  diff: {
    changed_public_fields: {
      "agent_card_params.description": {
        old: "before",
        proposed: "after",
        old_json: '"before"',
        proposed_json: '"after"',
      },
    },
    protected_changes: [{ path: "litellm_params.api_key", change: "modified" }],
    destinations: { "agent_card_params.url": { old: "/old", proposed: "/new", changed: true } },
    header_names: { static_headers: { added: ["X-Project"], removed: [], changed: [] } },
  },
};

const root = "/v1/change_requests";
const requested = vi.fn<(method: string, path: string, body: unknown) => Response>();
const posted = vi.fn<(body: string) => void>();
const reload = vi.fn();
const options = {
  admin: true,
  userId: "admin",
  scope: "one",
  teams: [team],
  agents: [agent],
  listFailed: false,
  teamsFailed: false,
  onReload: reload,
  retryTeams: vi.fn(),
};
const detail = { searchParams: { changes: "queue", changeId: "p" } };

function respond(value: Partial<ChangeDetail> = {}) {
  const deployed = { ...row, ...value, status: "deployed", version: 4, actions: [] };
  requested.mockImplementation((method, path) => {
    if (method !== "GET") return Response.json(deployed);
    if (path.includes(`${root}/p`)) return Response.json({ ...row, ...value });
    return Response.json({ items: [row], next_cursor: null });
  });
}

beforeEach(() => {
  registerAuthTokenGetter(() => "test-token");
  registerBaseUrlGetter(() => window.location.origin);
  vi.stubGlobal("fetch", async (url: RequestInfo | URL, init?: RequestInit) => {
    const request = new Request(url, init);
    const { pathname, search } = new URL(request.url);
    const body = await request.text();
    if (request.method === "POST") posted(body);
    return requested(request.method, pathname + search, body ? JSON.parse(body) : null);
  });
  respond();
});

afterEach(() => {
  registerAuthTokenGetter(() => null);
  registerBaseUrlGetter(() => "");
  vi.unstubAllGlobals();
  requested.mockReset();
  posted.mockReset();
  reload.mockReset();
  testQueryClient.clear();
});

describe("agent change requests", () => {
  it("keeps exact numbers through revision, editing, and HTTP serialization", async () => {
    const user = userEvent.setup();
    const numbers = "[1.0,1,false,0,9007199254740993,null]";
    const suggestion = `{"litellm_params":{"cost_per_query":2.0,"extra_body":{"items":${numbers}}}}`;
    const rejected = JSON.stringify({ ...row, status: "rejected", actions: [] }).replace(
      '"suggested_change":null',
      `"suggested_change":${suggestion}`,
    );
    requested.mockImplementation((method, path) => {
      if (method === "POST") return Response.json({ ...row, actions: ["withdraw"] });
      if (path.includes(`${root}/p`))
        return new Response(rejected, { headers: { "Content-Type": "application/json" } });
      return Response.json({ items: [row], next_cursor: null });
    });
    renderWithProviders(<AgentChanges {...options} userId="member" admin={false} />, detail);
    await user.click(await screen.findByRole("button", { name: "Revise and propose again" }));
    const input = await screen.findByLabelText(/Additional LiteLLM options/);
    expect(input).toHaveDisplayValue(/9007199254740993/);
    fireEvent.change(input, { target: { value: `{"extra_body":{"items":${numbers},"added":3.0}}` } });
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    await waitFor(() => expect(posted).toHaveBeenCalledTimes(1));
    const body = posted.mock.calls[0][0];
    expect(body).toContain(`"items":${numbers}`);
    expect(body).toContain('"added":3.0');
    expect(body).toContain('"cost_per_query":2.0');
    expect(body).toContain('"made_from":3');
  });

  it("shows the reviewed JSON without rounding numbers or confusing null with absence", async () => {
    respond({
      diff: {
        ...row.diff,
        changed_public_fields: {
          "litellm_params.custom_inputs.items": { old: [1], proposed: [1], old_json: "[1]", proposed_json: "[1.0]" },
          "litellm_params.custom_inputs.value": { old: null, proposed: null, old_json: null, proposed_json: "null" },
        },
      },
    });
    renderWithProviders(<AgentChanges {...options} />, detail);
    expect(await screen.findByText("[1.0]")).toBeInTheDocument();
    expect(screen.getByText("[1]")).toBeInTheDocument();
    expect(screen.getByText("Not set")).toBeInTheDocument();
    expect(screen.getByText("null")).toBeInTheDocument();
  });

  it("opens a review without a live list, and blocks a stale decision until refreshed", async () => {
    const user = userEvent.setup();
    renderWithProviders(<AgentChanges {...options} agents={[]} listFailed />, detail);
    expect(await screen.findByText("agent_card_params.description")).toBeInTheDocument();
    expect(screen.getByText('"before"')).toBeInTheDocument();
    expect(screen.getByText('"after"')).toBeInTheDocument();
    expect(screen.getByText("litellm_params.api_key")).toBeInTheDocument();
    expect(screen.getByText(/X-Project/)).toBeInTheDocument();
    expect(screen.getByText(/\/new/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reject" })).toBeDisabled();
    requested.mockImplementationOnce(() =>
      Response.json(
        {
          detail: { code: "stale_version", message: "Reload the agent.", current_version: 4 },
        },
        { status: 409 },
      ),
    );
    await user.click(screen.getByRole("button", { name: "Deploy" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Current version: v4");
    expect(screen.getByRole("button", { name: "Deploy" })).toBeDisabled();
    expect(reload).not.toHaveBeenCalled();
    respond({ current_version: 4, actions: ["reject"] });
    await user.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText(/This proposal cannot deploy/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Deploy" })).toBeDisabled();
  });

  it("prevents self review even for a full admin and withdraws without a body", async () => {
    const user = userEvent.setup();
    respond({ actions: ["withdraw"] });
    renderWithProviders(<AgentChanges {...options} userId="member" />, detail);
    const withdraw = await screen.findByRole("button", { name: "Withdraw proposal" });
    expect(screen.queryByRole("button", { name: "Deploy" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();
    requested.mockImplementationOnce(() => Response.json({ ...row, status: "withdrawn", actions: [] }));
    await user.click(withdraw);
    await waitFor(() => expect(requested).toHaveBeenCalledWith("POST", `${root}/p/withdraw`, null));
  });

  it("sends only the member's change and guards the submission while the response is pending", async () => {
    const user = userEvent.setup();
    const teams = [
      team,
      { ...team, team_id: "blocked", team_alias: "Blocked", blocked: true },
      { ...team, team_id: "other", team_alias: "Other", members_with_roles: [] },
    ];
    renderWithProviders(<AgentChanges {...options} admin={false} userId="member" teams={teams} />);
    expect(requested).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Propose a change" }));
    await user.selectOptions(await screen.findByRole("combobox", { name: "Team" }), "t");
    expect(screen.queryByRole("option", { name: /Blocked|Other/ })).not.toBeInTheDocument();
    await user.selectOptions(screen.getByRole("combobox", { name: "Agent" }), "a");
    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "after" } });
    fireEvent.change(screen.getByLabelText("Cost per query"), { target: { value: "0" } });
    respond({ actions: ["withdraw"], diff: null });
    const submitted = { ...row, actions: ["withdraw"], diff: null };
    requested.mockImplementationOnce(() => Response.json(submitted, { status: 201 }));
    await user.dblClick(screen.getByRole("button", { name: "Submit for review" }));
    expect(await screen.findByRole("button", { name: "Withdraw proposal" })).toBeEnabled();
    expect(requested.mock.calls.filter(([method]) => method === "POST")).toEqual([
      [
        "POST",
        root,
        {
          resource_type: "agent",
          team_id: "t",
          resource_id: "a",
          made_from: 3,
          change: { agent_card_params: { description: "after" }, litellm_params: { cost_per_query: 0 } },
        },
      ],
    ]);
  });

  it("keeps the member's draft when reloading a moved base fails", async () => {
    const user = userEvent.setup();
    const member = { ...options, admin: false, userId: "member" };
    const { rerender } = renderWithProviders(<AgentChanges {...member} />, { searchParams: { changes: "propose" } });
    await user.selectOptions(await screen.findByRole("combobox", { name: "Team" }), "t");
    await user.selectOptions(screen.getByRole("combobox", { name: "Agent" }), "a");
    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "my draft" } });
    rerender(<AgentChanges {...member} listFailed />);
    expect(screen.getByRole("button", { name: "Submit for review" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(reload).toHaveBeenCalledWith();
    rerender(<AgentChanges {...member} agents={[{ ...agent, version: 4 }]} />);
    expect(screen.getByLabelText("Description")).toHaveValue("my draft");
    expect(screen.getByRole("button", { name: "Submit for review" })).toBeDisabled();
    await user.click(screen.getByRole("checkbox", { name: /I reviewed v4/ }));
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    await waitFor(() => expect(posted).toHaveBeenCalledOnce());
    expect(JSON.parse(posted.mock.calls[0][0])).toMatchObject({
      made_from: 4,
      change: { agent_card_params: { description: "my draft" } },
    });
  });

  it("distinguishes failure from empty, then follows the cursor without losing the filter", async () => {
    const user = userEvent.setup();
    requested
      .mockImplementationOnce(() => Response.json({}, { status: 503 }))
      .mockImplementationOnce(() => Response.json({ items: [row], next_cursor: "next" }))
      .mockImplementationOnce(() =>
        Response.json({ items: [{ ...row, id: "q", resource_id: "other" }], next_cursor: null }),
      );
    renderWithProviders(<AgentChanges {...options} />, { searchParams: { changes: "queue" } });
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load change requests.");
    await user.click(screen.getByRole("button", { name: "Try again" }));
    await user.click(await screen.findByRole("button", { name: "Load more" }));
    expect(await screen.findByText(/other · t/)).toBeInTheDocument();
    expect(requested).toHaveBeenLastCalledWith("GET", `${root}?status=proposed&cursor=next`, null);
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
  });

  it("routes the request and rejection note through the selected dataplane", async () => {
    const user = userEvent.setup();
    const session = {
      prefix: window.location.origin + "/control",
      dataplane: "east",
      token: "test-token",
      canRead: true,
      canWrite: true,
      expire: vi.fn(),
    };
    const restore = registerControlPlaneProxy(session);
    try {
      renderWithProviders(<AgentChanges {...options} />, detail);
      fireEvent.change(await screen.findByLabelText(/Reviewer note/), { target: { value: "Please revise" } });
      await user.click(screen.getByRole("button", { name: "Reject" }));
      const path = `/control/dataplanes/east/proxy${root}/p/decide`;
      await waitFor(() =>
        expect(requested).toHaveBeenCalledWith("POST", path, { deploy: false, note: "Please revise" }),
      );
    } finally {
      restore();
    }
  });

  it("restores an older version only after confirmation using the actual history head", async () => {
    const user = userEvent.setup();
    const old = { ...row, status: "deployed", version: 2, actions: [] };
    const restored = { ...old, id: "restored", version: 4, restored_from: 2 };
    requested.mockImplementation((method, path) => {
      if (method === "POST") return Response.json(restored);
      if (path.includes("?"))
        return Response.json({ items: [{ ...old, version: 3, id: "newer" }, old], next_cursor: null });
      return Response.json(old);
    });
    renderWithProviders(<AgentChanges {...options} />, {
      searchParams: { changes: "history", historyAgent: "a", changeId: "p" },
    });
    await user.click(await screen.findByRole("button", { name: "Restore version" }));
    expect(requested.mock.calls.filter(([method]) => method === "POST")).toHaveLength(0);
    await user.click(screen.getByRole("button", { name: "Confirm restore" }));
    await waitFor(() => expect(reload).toHaveBeenCalledWith({ id: "a", version: 4 }));
    expect(requested).toHaveBeenCalledWith("POST", "/v1/agents/a/rollback", { version: 2, expected_version: 3 });
  });
});
