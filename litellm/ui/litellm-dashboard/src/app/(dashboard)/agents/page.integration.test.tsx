import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, screen, waitFor } from "@/../tests/test-utils";
import Agents from "./page";

const session = vi.fn();
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => session() }));
vi.mock("@/app/(dashboard)/hooks/teams/useTeams", () => ({
  useTeams: () => ({ data: [{ team_id: "team-1", team_alias: "Finance" }] }),
}));
const appQueryClient = () => new QueryClient({ defaultOptions: { queries: { retry: false } } });

describe("Agents page", () => {
  afterEach(() => vi.unstubAllGlobals());

  const open = async (
    userRole: string,
    setting: object,
    { isViewOnly = false, change = [] as object, searchParams = "", client = appQueryClient() } = {},
  ) => {
    vi.stubGlobal(
      "fetch",
      vi.fn<typeof fetch>().mockImplementation(async (input) => {
        const path = new URL(input instanceof Request ? input.url : String(input), "http://localhost").pathname;
        if (path.endsWith("/get/ui_settings")) return Response.json(setting);
        return Response.json(path.endsWith("/v1/change_requests/p1") ? change : []);
      }),
    );
    session.mockReturnValue({ accessToken: "token", userRole, userId: "sam", isViewOnly });
    const view = renderWithProviders(
      <QueryClientProvider client={client}>
        <Agents />
      </QueryClientProvider>,
      { searchParams },
    );
    await waitFor(() => expect(client.isFetching()).toBe(0));
    return view;
  };

  it.each([{}, { enable_change_requests: false }])(
    "offers no change requests when the setting is %o",
    async (setting) => {
      await open("Internal User", setting);

      expect(screen.queryByRole("button", { name: "Propose a change" })).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "My changes" })).not.toBeInTheDocument();
    },
  );

  it.each([
    { who: "a member", userRole: "Internal User", list: "My changes" },
    { who: "an admin", userRole: "Admin", list: "Change requests" },
  ])("offers $who the list and a proposal once the setting is on", async ({ userRole, list }) => {
    await open(userRole, { enable_change_requests: true });

    expect(screen.getByRole("button", { name: list })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Propose a change" })).toBeInTheDocument();
  });

  it("offers a proposal when the setting was turned on since the page was last open", async () => {
    const client = appQueryClient();
    const earlier = await open("Internal User", { enable_change_requests: false }, { client });
    earlier.unmount();

    await open("Internal User", { enable_change_requests: true }, { client });

    expect(screen.getByRole("button", { name: "Propose a change" })).toBeInTheDocument();
  });

  it.each([
    { who: "a view-only admin", userRole: "Admin" },
    { who: "a view-only member", userRole: "Internal Viewer" },
  ])("offers $who nothing to do with changes", async ({ userRole }) => {
    await open(userRole, { enable_change_requests: true }, { isViewOnly: true });

    expect(await screen.findByText("No agents yet")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Propose a change" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /My changes|Change requests/ })).not.toBeInTheDocument();
  });

  it.each([
    { who: "a member who can propose", userRole: "Internal User", on: true, title: "No agents listed here" },
    { who: "a member without change requests", userRole: "Internal User", on: false, title: "No agents yet" },
    { who: "an admin who can propose", userRole: "Admin", on: true, title: "No agents yet" },
  ])("tells $who what an empty list means", async ({ userRole, on, title }) => {
    await open(userRole, { enable_change_requests: on });

    expect(await screen.findByText(title)).toBeInTheDocument();
  });

  it("names the team of a change under review", async () => {
    const change = {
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
      config: null,
      diff: null,
      suggested_change: null,
      current_version: 2,
      actions: [],
    };
    await open("Admin", { enable_change_requests: true }, { change, searchParams: "?changes=queue&changeId=p1" });

    expect(await screen.findByText("Team Finance")).toBeInTheDocument();
  });
});
