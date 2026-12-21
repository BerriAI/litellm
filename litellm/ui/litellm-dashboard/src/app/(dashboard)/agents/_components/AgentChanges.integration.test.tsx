import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Team } from "@/components/key_team_helpers/key_list";
import { registerAuthTokenGetter, registerBaseUrlGetter } from "@/lib/http/runtime";
import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import AgentChanges from "./AgentChanges";
import type { ChangeDetail, ManagedAgent } from "./changeRequests";

const session = vi.hoisted(() => ({ userId: "admin", userRole: "Admin", isViewOnly: false, accessToken: "token" }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => session }));

const control = vi.hoisted(() => ({ selected: "" }));
vi.mock("@/contexts/ControlPlaneContext", () => ({
  useControlPlane: () => (control.selected ? control : null),
}));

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
const initialServer = {
  enabled: true,
  agents: [agent] as ManagedAgent[] | null,
  teams: [team] as Team[] | null,
  ready: Promise.resolve(),
};
const server = { ...initialServer };
const ui = <AgentChanges />;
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
  control.selected = "";
  vi.unstubAllGlobals();
  requested.mockReset();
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

  it("shows a control plane writer their personal queue on a member dataplane", async () => {
    control.selected = "east";
    requested.mockImplementationOnce(() => Response.json({ user_id: "member", user_role: "internal_user" }));
    renderWithProviders(ui);
    expect(await screen.findByRole("button", { name: "My proposals" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Version history" })).not.toBeInTheDocument();
    expect(requested).toHaveBeenCalledWith("GET", "/management/v1/users/me", null);
  });

  it("keeps the second page and the status filter when returning from a review", async () => {
    const user = userEvent.setup();
    requested.mockImplementation((_method, path) => {
      if (path === `${root}/p`) return Response.json(row);
      if (path.includes("cursor=next")) return Response.json({ items: [row], next_cursor: null });
      return Response.json({ items: [{ ...row, id: "q", resource_id: "other" }], next_cursor: "next" });
    });
    renderWithProviders(ui, { searchParams: { changes: "queue", changeStatus: "rejected" } });
    await user.click(await screen.findByRole("button", { name: "Load more" }));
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
});
