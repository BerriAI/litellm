import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";
import type { WorkspaceMe } from "@/lib/http/workspacesService";
import WorkspacesView from "./WorkspacesView";

const SERVICE = "https://workspaces.example.com";
const network = vi.fn<typeof fetch>();

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

const me = (overrides: Partial<WorkspaceMe> = {}): WorkspaceMe => ({
  user: { id: "dev-1", email: "dev@example.com", admin: false },
  teams: [{ id: "team-1", alias: "Platform" }],
  ready: false,
  git: { credentials: [], github: false },
  ...overrides,
});

const serve = (routes: Record<string, () => Response>) => {
  network.mockImplementation(async (input, init) => {
    const request = input instanceof Request ? input : new Request(new URL(String(input), window.location.href), init);
    const url = new URL(request.url);
    const route = routes[`${request.method} ${url.origin === SERVICE ? url.pathname : `proxy:${url.pathname}`}`];
    return route ? route() : json({ error: "not_found" }, 404);
  });
};

const ticket = () => json({ workspaces_url: SERVICE, ticket: "ticket-1", expires_in: 60 });

const serviceCalls = (path: string) =>
  network.mock.calls
    .map(([input, init]) => (input instanceof Request ? input : new Request(String(input), init)))
    .filter((request) => request.url === `${SERVICE}${path}`);

const view = () => renderWithProviders(<WorkspacesView />);

beforeEach(() => {
  vi.stubGlobal("fetch", network);
});

afterEach(() => {
  vi.unstubAllGlobals();
  testQueryClient.clear();
  network.mockReset();
});

it("explains what to set when the proxy has no Workspaces service configured", async () => {
  serve({});

  view();

  expect(await screen.findByText("LITELLM_WORKSPACES_URL")).toBeInTheDocument();
  expect(screen.getByText("LITELLM_WORKSPACES_SIGNING_KEY")).toBeInTheDocument();
});

it("starts the workspace without a team picker when the developer is on one team", async () => {
  serve({
    "GET proxy:/workspaces/ticket": ticket,
    "GET /_ws/api/me": () => json(me()),
    "POST /_ws/api/workspace/start": () => json({ workspace: {} }),
  });

  view();
  await userEvent.click(await screen.findByRole("button", { name: "Start workspace" }));

  expect(screen.queryByText("Choose a team")).not.toBeInTheDocument();
  const [start] = serviceCalls("/_ws/api/workspace/start");
  expect(start.headers.get("authorization")).toBe("Bearer ticket-1");
  expect(await start.json()).toEqual({});
});

it("holds the start button until a developer on several teams picks one", async () => {
  const teams = [
    { id: "team-1", alias: "Platform" },
    { id: "team-2", alias: "Research" },
  ];
  serve({ "GET proxy:/workspaces/ticket": ticket, "GET /_ws/api/me": () => json(me({ teams })) });

  view();

  expect(await screen.findByRole("button", { name: "Start workspace" })).toBeDisabled();
  expect(screen.getByText("Choose a team")).toBeInTheDocument();
});

const WITHIN_BUDGET = { spend: 1.5, budget: 6, teamSpend: 2, teamBudget: 20 };
const TEAM_BUDGET_SPENT = { spend: 1.5, budget: 6, teamSpend: 20, teamBudget: 20 };

const running = (usage: typeof WITHIN_BUDGET) =>
  me({
    ready: true,
    workspace: { id: "ab12", user_id: "dev-1", state: "running", team_alias: "Platform", created_at: 0 },
    usage,
  });

it("gives the running workspace the whole page and signs in with a fresh ticket", async () => {
  const state = running(WITHIN_BUDGET);
  serve({ "GET proxy:/workspaces/ticket": ticket, "GET /_ws/api/me": () => json(state) });

  view();

  const frame = await screen.findByTitle("OpenCode workspace");
  expect(frame).toHaveAttribute("src", `${SERVICE}/_ws/enter?ticket=ticket-1`);
  expect(screen.getByRole("button", { name: "Show workspace details" })).toBeInTheDocument();
  expect(screen.queryByText("$1.50 of $6.00")).not.toBeInTheDocument();
});

it("shows spend and budget once the developer opens the edge panel, and hides them again", async () => {
  const state = running(WITHIN_BUDGET);
  serve({ "GET proxy:/workspaces/ticket": ticket, "GET /_ws/api/me": () => json(state) });

  view();
  await userEvent.click(await screen.findByRole("button", { name: "Show workspace details" }));

  expect(screen.getByText("$1.50 of $6.00")).toBeInTheDocument();
  expect(screen.getByRole("meter", { name: "Workspace spend" })).toHaveAttribute("aria-valuenow", "25");
  expect(screen.getByRole("button", { name: "Stop" })).toBeEnabled();

  await userEvent.click(screen.getByRole("button", { name: "Hide workspace details" }));

  expect(screen.queryByText("$1.50 of $6.00")).not.toBeInTheDocument();
});

it("flags an exhausted budget on the collapsed tab and explains it in the panel", async () => {
  const state = running(TEAM_BUDGET_SPENT);
  serve({ "GET proxy:/workspaces/ticket": ticket, "GET /_ws/api/me": () => json(state) });

  view();
  await userEvent.click(await screen.findByRole("button", { name: "Show workspace details. Budget reached" }));

  expect(screen.getByRole("alert")).toHaveTextContent("Budget reached");
});

it("tells a removed user their files are kept instead of offering a restart", async () => {
  const removed = me({ workspace: { id: "ab12", user_id: "dev-1", state: "user_removed", created_at: 0 } });
  serve({ "GET proxy:/workspaces/ticket": ticket, "GET /_ws/api/me": () => json(removed) });

  view();

  expect(await screen.findByText("This workspace is on hold")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: /workspace/i })).not.toBeInTheDocument();
});

it("lets an admin release a removed user's retained workspace", async () => {
  const retained = { id: "cd34", user_id: "gone-1", email: "gone@example.com", state: "user_removed", created_at: 0 };
  const routes = {
    "GET proxy:/workspaces/ticket": ticket,
    "GET /_ws/api/me": () => json(me({ user: { id: "admin-1", admin: true } })),
    "GET /_ws/api/workspaces": () => json({ workspaces: [retained] }),
    "POST /_ws/api/workspaces/cd34/release": () => json({ workspace: {} }),
  };
  serve(routes);

  view();
  await userEvent.click(await screen.findByRole("tab", { name: "All workspaces" }));
  await userEvent.click(await screen.findByRole("button", { name: "Release workspace of gone@example.com" }));

  expect(screen.getByText("Stopped, files kept")).toBeInTheDocument();
  expect(serviceCalls("/_ws/api/workspaces/cd34/release")).toHaveLength(1);
});

it("deletes a machine's disk from the edge panel only after a second, explicit click", async () => {
  const running = me({
    workspace: { id: "ab12", user_id: "dev-1", state: "running", created_at: 0 },
    ready: true,
    machines: [{ name: "build", state: "stopped", created_at: 0, last_active_at: 0 }],
  });
  serve({
    "GET proxy:/workspaces/ticket": ticket,
    "GET /_ws/api/me": () => json(running),
    "DELETE /_ws/api/machines/build": () => json({ machines: [] }),
  });

  view();
  await userEvent.click(await screen.findByRole("button", { name: "Show workspace details" }));
  await userEvent.click(screen.getByRole("button", { name: "Delete machine build" }));
  expect(serviceCalls("/_ws/api/machines/build")).toHaveLength(0);
  await userEvent.click(screen.getByRole("button", { name: "Delete disk" }));

  expect(serviceCalls("/_ws/api/machines/build")).toHaveLength(1);
});
