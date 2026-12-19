import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Team } from "@/components/key_team_helpers/key_list";
import { registerAuthTokenGetter, registerBaseUrlGetter } from "@/lib/http/runtime";
import { registerControlPlaneProxy } from "@/lib/http/controlPlaneProxy";
import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import AgentChanges from "./AgentChanges";
import type { ChangeDetail, ManagedAgent } from "./changeRequests";

const session = vi.hoisted(() => ({ userId: "admin", userRole: "Admin", isViewOnly: false, accessToken: "token" }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => session }));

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
        old_json: '"before"',
        proposed_json: '"after"',
      },
    },
    protected_changes: [{ path: "litellm_params.api_key", change: "modified" }],
    destinations: { "agent_card_params.url": { old: "/old", proposed: "/new", changed: true } },
    header_names: {
      static_headers: { added: ["X-Project"], removed: [], changed: [] },
      extra_headers: { added: [], removed: [], changed: [] },
    },
  },
};

const root = "/v1/change_requests";
const requested = vi.fn<(method: string, path: string, body: unknown) => Response>();
const onDeployed = vi.fn();
const initialServer = {
  enabled: true,
  agents: [agent] as ManagedAgent[] | null,
  teams: [team] as Team[] | null,
  ready: Promise.resolve(),
};
const server = { ...initialServer };
const asMember = () => Object.assign(session, { userId: "member", userRole: "Internal User" });
const ui = <AgentChanges onDeployed={onDeployed} />;
const detail = { searchParams: { changes: "queue", changeId: "p" } };

function respond(value: Partial<ChangeDetail> = {}) {
  const deployed = { ...row, ...value, status: "deployed", version: 4, actions: [] };
  requested.mockImplementation((method, path) => {
    if (method !== "GET") return Response.json(deployed);
    if (path.includes(`${root}/p`)) return Response.json({ ...row, ...value });
    return Response.json({ items: [row], next_cursor: null });
  });
}

function surroundings(pathname: string) {
  if (pathname.endsWith("/get/ui_settings")) {
    return Response.json({ values: {}, ...(server.enabled && { enable_change_requests: true }) });
  }
  if (pathname.endsWith("/team/list")) return Response.json(server.teams ?? {}, { status: server.teams ? 200 : 503 });
  if (pathname.endsWith("/v1/agents")) return Response.json(server.agents ?? {}, { status: server.agents ? 200 : 503 });
  return undefined;
}

beforeEach(() => {
  Object.assign(session, { userId: "admin", userRole: "Admin", isViewOnly: false });
  Object.assign(server, initialServer);
  registerAuthTokenGetter(() => "test-token");
  registerBaseUrlGetter(() => window.location.origin);
  vi.stubGlobal("fetch", async (url: RequestInfo | URL, init?: RequestInit) => {
    const request = new Request(url instanceof Request ? url : new URL(String(url), window.location.origin), init);
    const { pathname, search } = new URL(request.url);
    const body = await request.text();
    await server.ready;
    return surroundings(pathname) ?? requested(request.method, pathname + search, body ? JSON.parse(body) : null);
  });
  respond();
});

afterEach(() => {
  registerAuthTokenGetter(() => null);
  registerBaseUrlGetter(() => "");
  vi.unstubAllGlobals();
  requested.mockReset();
  onDeployed.mockReset();
  testQueryClient.clear();
});

describe("agent change requests", () => {
  it.each([
    ["the feature is off", () => Object.assign(server, { enabled: false })],
    ["the session is view-only", () => Object.assign(session, { isViewOnly: true })],
  ])("shows nothing and asks for no changes when %s", async (_reason, arrange) => {
    arrange();
    const { container } = renderWithProviders(ui, detail);
    await waitFor(() => expect(testQueryClient.isFetching()).toBe(0));
    expect(container).toBeEmptyDOMElement();
    expect(requested).not.toHaveBeenCalled();
  });

  it("sends a rejected suggestion again with the author's edits", async () => {
    const user = userEvent.setup();
    const suggested = {
      litellm_params: { cost_per_query: 2, extra_body: { items: [1.5, 0, false, null] } },
      static_headers: { "X-Removed": null },
    };
    respond({ status: "rejected", actions: [], suggested_change: suggested });
    asMember();
    renderWithProviders(ui, detail);
    await user.click(await screen.findByRole("button", { name: "Revise and propose again" }));
    fireEvent.change(await screen.findByLabelText("Cost per query"), { target: { value: "0.25" } });
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    const change = { ...suggested, litellm_params: { ...suggested.litellm_params, cost_per_query: 0.25 } };
    const sent = { resource_type: "agent", team_id: "t", resource_id: "a", made_from: 3, change };
    await waitFor(() => expect(requested).toHaveBeenCalledWith("POST", root, sent));
  });

  it("opens a change from the list and returns to the same list", async () => {
    const user = userEvent.setup();
    renderWithProviders(ui, { searchParams: { changes: "queue", changeStatus: "rejected" } });
    await user.click(await screen.findByRole("button", { name: /a · t/ }));
    expect(await screen.findByText('"after"')).toBeInTheDocument();
    expect(requested).toHaveBeenLastCalledWith("GET", `${root}/p`, null);
    await user.click(screen.getByRole("button", { name: "Back to list" }));
    expect(await screen.findByRole("button", { name: /a · t/ })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Status" })).toHaveValue("rejected");
    expect(requested).toHaveBeenCalledWith("GET", `${root}?status=rejected`, null);
  });

  it("shows the reviewed JSON without rounding numbers or confusing null with absence", async () => {
    respond({
      diff: {
        ...row.diff,
        changed_public_fields: {
          "litellm_params.custom_inputs.items": { old_json: "[1]", proposed_json: "[1.0]" },
          "litellm_params.custom_inputs.value": { old_json: null, proposed_json: "null" },
        },
      },
    });
    renderWithProviders(ui, detail);
    expect(await screen.findByText("[1.0]")).toBeInTheDocument();
    expect(screen.getByText("[1]")).toBeInTheDocument();
    expect(screen.getByText("Not set")).toBeInTheDocument();
    expect(screen.getByText("null")).toBeInTheDocument();
  });

  it("opens a review without a live list, and blocks a stale decision until refreshed", async () => {
    const user = userEvent.setup();
    server.agents = null;
    renderWithProviders(ui, detail);
    expect(await screen.findByText("agent_card_params.description")).toBeInTheDocument();
    expect(screen.getByText('"before"')).toBeInTheDocument();
    expect(screen.getByText('"after"')).toBeInTheDocument();
    expect(screen.getByText("litellm_params.api_key")).toBeInTheDocument();
    expect(screen.getByText(/X-Project/)).toBeInTheDocument();
    expect(screen.getAllByText(/^Header names/)).toHaveLength(1);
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
    expect(onDeployed).toHaveBeenCalledExactlyOnceWith("a");
    respond({ current_version: 4, actions: ["reject"] });
    await user.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText(/This proposal cannot deploy/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Deploy" })).toBeDisabled();
  });

  it("keeps the reviewer's note when a decision nobody can confirm is refreshed", async () => {
    const user = userEvent.setup();
    renderWithProviders(ui, detail);
    fireEvent.change(await screen.findByLabelText(/Reviewer note/), { target: { value: "Please revise" } });
    requested.mockImplementationOnce(() => new Response("<html>", { headers: { "content-type": "text/html" } }));
    await user.click(screen.getByRole("button", { name: "Reject" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not confirm the result.");
    expect(screen.getByRole("button", { name: "Reject" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Reject" })).toBeEnabled());
    expect(screen.getByLabelText(/Reviewer note/)).toHaveValue("Please revise");
    expect(onDeployed).not.toHaveBeenCalled();
  });

  it("closes the agent's open page as soon as a deployment may have landed, and again on refresh", async () => {
    const user = userEvent.setup();
    renderWithProviders(ui, detail);
    const deploy = await screen.findByRole("button", { name: "Deploy" });
    requested.mockImplementationOnce(() => Response.json({}, { status: 502 }));
    await user.click(deploy);
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not confirm the result.");
    expect(onDeployed).toHaveBeenCalledExactlyOnceWith("a");
    await user.click(screen.getByRole("button", { name: "Refresh" }));
    expect(onDeployed).toHaveBeenCalledTimes(2);
  });

  it("prevents self review even for a full admin and withdraws without a body", async () => {
    const user = userEvent.setup();
    respond({ actions: ["withdraw"] });
    session.userId = "member";
    renderWithProviders(ui, detail);
    const withdraw = await screen.findByRole("button", { name: "Withdraw proposal" });
    expect(screen.queryByRole("button", { name: "Deploy" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();
    requested.mockImplementationOnce(() => {
      respond({ status: "withdrawn", actions: [] });
      return Response.json({ ...row, status: "withdrawn", actions: [] });
    });
    await user.click(withdraw);
    await waitFor(() => expect(requested).toHaveBeenCalledWith("POST", `${root}/p/withdraw`, null));
    expect(await screen.findByRole("heading", { name: /Withdrawn/ })).toBeInTheDocument();
    expect(onDeployed).not.toHaveBeenCalled();
  });

  it("proposes a new agent for the chosen team", async () => {
    const user = userEvent.setup();
    asMember();
    renderWithProviders(ui);
    await user.click(await screen.findByRole("button", { name: "Propose a change" }));
    fireEvent.change(await screen.findByLabelText("Agent name"), { target: { value: "Billing" } });
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "gpt-5" } });
    expect(screen.getByRole("button", { name: "Submit for review" })).toBeDisabled();
    await user.selectOptions(screen.getByRole("combobox", { name: "Team" }), "t");
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    const change = { agent_name: "Billing", litellm_params: { model: "gpt-5" } };
    const sent = { resource_type: "agent", team_id: "t", change };
    await waitFor(() => expect(requested).toHaveBeenCalledWith("POST", root, sent));
  });

  it("sends only the member's change and guards the submission while the response is pending", async () => {
    const user = userEvent.setup();
    asMember();
    server.teams = [
      team,
      { ...team, team_id: "blocked", team_alias: "Blocked", blocked: true },
      { ...team, team_id: "other", team_alias: "Other", members_with_roles: [] },
    ];
    renderWithProviders(ui);
    await user.click(await screen.findByRole("button", { name: "Propose a change" }));
    expect(requested).not.toHaveBeenCalled();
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

  it("keeps the member's draft while the agent moves and the list fails to reload", async () => {
    const user = userEvent.setup();
    asMember();
    renderWithProviders(ui, { searchParams: { changes: "propose" } });
    await user.selectOptions(await screen.findByRole("combobox", { name: "Team" }), "t");
    await user.selectOptions(screen.getByRole("combobox", { name: "Agent" }), "a");
    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "my draft" } });
    const stale = { code: "stale_version", message: "Reload the agent.", current_version: 4 };
    requested.mockImplementationOnce(() => Response.json({ detail: stale }, { status: 409 }));
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Current version: v4");

    server.agents = null;
    await user.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText(/agent list could not refresh/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Submit for review" })).toBeDisabled();

    server.agents = [];
    await user.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(testQueryClient.isFetching()).toBe(0));
    expect(screen.getByLabelText("Description")).toHaveValue("my draft");
    expect(screen.getByRole("button", { name: "Submit for review" })).toBeDisabled();

    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "model-v3" } });
    server.agents = [{ ...agent, version: 4, litellm_params: { timeout: 30, model: "model-v4", cost_per_query: 7 } }];
    await user.click(screen.getByRole("button", { name: "Try again" }));
    const review = await screen.findByRole("checkbox", { name: /I reviewed v4/ });
    expect(screen.getByText(/"timeout": 30/)).toBeInTheDocument();
    expect(screen.getByLabelText("Description")).toHaveValue("my draft");
    expect(screen.getByRole("button", { name: "Submit for review" })).toBeDisabled();
    await user.click(review);
    expect(screen.getByLabelText("Cost per query")).toHaveValue(7);
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "" } });
    requested.mockClear();
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    const change = { agent_card_params: { description: "my draft" }, litellm_params: { model: null } };
    const sent = { resource_type: "agent", team_id: "t", resource_id: "a", made_from: 4, change };
    await waitFor(() => expect(requested).toHaveBeenCalledWith("POST", root, sent));
  });

  it.each([
    [400, { code: "invalid_field", message: "Use an absolute HTTP URL.", field: "agent_card_params.url" }, "Use an"],
    [403, { code: "agent_not_allowed", message: "Your team cannot use this agent." }, "Your team"],
    [409, { code: "retry_transaction", message: "Try again." }, "Try again."],
    [503, { code: "access_unavailable", message: "Could not check access." }, "Could not check access."],
  ])("lets the member correct or resend a proposal refused with %i", async (status, refusal, shown) => {
    const user = userEvent.setup();
    asMember();
    renderWithProviders(ui, { searchParams: { changes: "propose" } });
    await user.selectOptions(await screen.findByRole("combobox", { name: "Team" }), "t");
    await user.selectOptions(screen.getByRole("combobox", { name: "Agent" }), "a");
    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "my draft" } });
    requested.mockImplementationOnce(() => Response.json({ detail: refusal }, { status }));
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(shown);
    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "my corrected draft" } });
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    const change = { agent_card_params: { description: "my corrected draft" } };
    const sent = { resource_type: "agent", team_id: "t", resource_id: "a", made_from: 3, change };
    await waitFor(() => expect(requested).toHaveBeenCalledWith("POST", root, sent));
  });

  it("warns before resending a proposal nobody confirmed, and keeps the draft", async () => {
    const user = userEvent.setup();
    asMember();
    renderWithProviders(ui, { searchParams: { changes: "propose" } });
    await user.selectOptions(await screen.findByRole("combobox", { name: "Team" }), "t");
    await user.selectOptions(screen.getByRole("combobox", { name: "Agent" }), "a");
    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "my draft" } });
    requested.mockImplementationOnce(() => Response.json({}, { status: 502 }));
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not confirm the result.");
    expect(screen.getByRole("button", { name: "Submit for review" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Description")).toHaveValue("my draft");
    expect(screen.getByRole("button", { name: "Submit for review" })).toBeEnabled();
  });

  it("keeps a new agent's draft while the list of agents is tried again", async () => {
    const user = userEvent.setup();
    asMember();
    server.agents = null;
    renderWithProviders(ui, { searchParams: { changes: "propose" } });
    fireEvent.change(await screen.findByLabelText("Description"), { target: { value: "my draft" } });
    server.agents = [agent];
    const slow = Promise.withResolvers<void>();
    server.ready = slow.promise;
    await user.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(testQueryClient.isFetching({ queryKey: ["agentChangeTargets"] })).toBe(1));
    slow.resolve();
    expect(await screen.findByRole("option", { name: /Version 3/ })).toBeInTheDocument();
    expect(screen.getByLabelText("Description")).toHaveValue("my draft");
  });

  it("keeps the member's draft when their teams fail to refresh", async () => {
    const user = userEvent.setup();
    asMember();
    renderWithProviders(ui, { searchParams: { changes: "propose" } });
    await user.selectOptions(await screen.findByRole("combobox", { name: "Team" }), "t");
    fireEvent.change(screen.getByLabelText("Agent name"), { target: { value: "my draft" } });
    server.teams = null;
    await act(() => testQueryClient.refetchQueries());
    expect(screen.getByLabelText("Agent name")).toHaveValue("my draft");
  });

  it("does not offer to revise a change to an agent that was deleted", async () => {
    const suggested_change = { agent_card_params: { description: "after" } };
    respond({ actions: ["withdraw"], current_version: null, suggested_change });
    asMember();
    renderWithProviders(ui, detail);
    expect(await screen.findByRole("button", { name: "Withdraw proposal" })).toBeEnabled();
    expect(screen.getByRole("alert")).toHaveTextContent("The live agent is no longer available.");
    expect(screen.queryByRole("button", { name: "Revise and propose again" })).not.toBeInTheDocument();
  });

  it("distinguishes failure from empty, then follows the cursor without losing the filter", async () => {
    const user = userEvent.setup();
    requested
      .mockImplementationOnce(() => Response.json({}, { status: 503 }))
      .mockImplementationOnce(() => Response.json({ items: [row], next_cursor: "next" }))
      .mockImplementationOnce(() =>
        Response.json({ items: [{ ...row, id: "q", resource_id: "other" }], next_cursor: null }),
      );
    renderWithProviders(ui, { searchParams: { changes: "queue" } });
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load change requests.");
    await user.click(screen.getByRole("button", { name: "Try again" }));
    await user.click(await screen.findByRole("button", { name: "Load more" }));
    expect(await screen.findByText(/other · t/)).toBeInTheDocument();
    expect(requested).toHaveBeenLastCalledWith("GET", `${root}?status=proposed&cursor=next`, null);
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
  });

  it("keeps the changes it has when the next page fails, and tries that page again", async () => {
    const user = userEvent.setup();
    requested
      .mockImplementationOnce(() => Response.json({ items: [row], next_cursor: "next" }))
      .mockImplementationOnce(() => Response.json({}, { status: 503 }))
      .mockImplementationOnce(() =>
        Response.json({ items: [{ ...row, id: "q", resource_id: "other" }], next_cursor: null }),
      );
    renderWithProviders(ui, { searchParams: { changes: "queue" } });
    await user.click(await screen.findByRole("button", { name: "Load more" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load change requests.");
    expect(screen.getByText(/a · t/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText(/other · t/)).toBeInTheDocument();
    expect(requested).toHaveBeenLastCalledWith("GET", `${root}?status=proposed&cursor=next`, null);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("routes the request and rejection note through the selected dataplane", async () => {
    const user = userEvent.setup();
    const plane = {
      prefix: window.location.origin + "/control",
      dataplane: "east",
      token: "test-token",
      canRead: true,
      canWrite: true,
      expire: vi.fn(),
    };
    const restore = registerControlPlaneProxy(plane);
    try {
      renderWithProviders(ui, detail);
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

  it("shows an agent's saved versions and opens one of them", async () => {
    const user = userEvent.setup();
    const first = {
      ...row,
      id: "first",
      status: "deployed",
      kind: "admin_create",
      version: 1,
      actions: [],
      diff: null,
    };
    const items = [{ ...first, id: "second", kind: "admin_edit", version: 2 }, first];
    requested.mockImplementation((_, path) =>
      Response.json(
        path.includes("?") ? { items, next_cursor: null } : { ...first, config: { agent_name: "Original" } },
      ),
    );
    renderWithProviders(ui);
    await user.click(await screen.findByRole("button", { name: "Version history" }));
    fireEvent.change(await screen.findByLabelText("Agent ID"), { target: { value: " a " } });
    await user.click(screen.getByRole("button", { name: "View versions" }));
    expect(await screen.findByRole("button", { name: /Version 2 · Edited by an admin/ })).toBeInTheDocument();
    expect(requested).toHaveBeenLastCalledWith("GET", `${root}?status=deployed&resource_id=a`, null);
    await user.click(screen.getByRole("button", { name: /Version 1 · Created by an admin/ }));
    expect(await screen.findByRole("heading", { name: /Original · Deployed/ })).toBeInTheDocument();
  });

  it("opens a saved version while the list of versions cannot load, and offers to restore it once it can", async () => {
    const user = userEvent.setup();
    const saved = { ...row, status: "deployed", version: 1, actions: [], config: { agent_name: "Original" } };
    let items: object[] | null = null;
    requested.mockImplementation((_, path) => {
      if (!path.includes("?")) return Response.json(saved);
      return items ? Response.json({ items, next_cursor: null }) : Response.json({}, { status: 503 });
    });
    renderWithProviders(ui, { searchParams: { changes: "history", historyAgent: "a", changeId: "p" } });
    expect(await screen.findByRole("heading", { name: /Original · Deployed/ })).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Could not load change requests.");
    expect(screen.queryByRole("button", { name: "Restore version" })).not.toBeInTheDocument();

    items = [{ ...saved, id: "newer", version: 2 }];
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("button", { name: "Restore version" })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("offers the agents again once a refresh can list them", async () => {
    const user = userEvent.setup();
    server.agents = null;
    const { container } = renderWithProviders(ui, { searchParams: { changes: "history" } });
    await screen.findByLabelText("Agent ID");
    await waitFor(() => expect(testQueryClient.isFetching()).toBe(0));
    server.agents = [agent];
    await user.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() =>
      expect(container.ownerDocument.querySelector("#history-agents option")).toHaveValue(agent.agent_id),
    );
  });

  it("restores only after confirmation, and a second restore builds on the first", async () => {
    const user = userEvent.setup();
    const old: ChangeDetail = { ...row, status: "deployed", version: 2, actions: [] };
    const restored: ChangeDetail = { ...old, id: "restored", kind: "rollback", version: 4, restored_from: 2 };
    const versions = [{ ...old, version: 3, id: "newer" }, old];
    requested.mockImplementation((method, path) => {
      if (method === "POST") {
        versions.unshift({ ...restored, version: versions.length + 2 });
        return Response.json(versions[0]);
      }
      if (path.includes("?")) return Response.json({ items: versions, next_cursor: null });
      return Response.json(path.endsWith("/p") ? old : restored);
    });
    renderWithProviders(ui, {
      searchParams: { changes: "history", historyAgent: "a", changeId: "p" },
    });
    await user.click(await screen.findByRole("button", { name: "Restore version" }));
    expect(requested.mock.calls.filter(([method]) => method === "POST")).toHaveLength(0);
    await user.click(screen.getByRole("button", { name: "Confirm restore" }));
    await waitFor(() => expect(onDeployed).toHaveBeenCalledExactlyOnceWith("a"));
    expect(requested).toHaveBeenCalledWith("POST", "/v1/agents/a/rollback", { version: 2, expected_version: 3 });

    await user.click(await screen.findByRole("button", { name: "Back to list" }));
    expect(await screen.findByRole("button", { name: /Version 4 · Restored/ })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Version 2/ }));
    await user.click(await screen.findByRole("button", { name: "Restore version" }));
    await user.click(screen.getByRole("button", { name: "Confirm restore" }));
    await waitFor(() =>
      expect(requested).toHaveBeenCalledWith("POST", "/v1/agents/a/rollback", { version: 2, expected_version: 4 }),
    );
  });
});
