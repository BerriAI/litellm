import { onlineManager } from "@tanstack/react-query";
import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { teamKeys } from "@/app/(dashboard)/hooks/teams/useTeams";
import { renderWithProviders, testQueryClient } from "@/../tests/test-utils";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userId: "admin", userRole: "Admin" }),
}));

const push = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", () => ({ useRouter: () => ({ push }) }));

import AccessGroupUsageSheet, { type AccessGroupUsageTab } from "./AccessGroupUsageSheet";

interface TeamRow {
  readonly team_id: string;
  readonly team_alias: string | null;
  readonly models: readonly string[];
}

interface KeyRow {
  readonly token: string;
  readonly key_alias: string | null;
  readonly key_name: string;
  readonly team_id: string | null;
  readonly user_id: string | null;
  readonly user: { readonly user_id: string; readonly user_email: string; readonly user_alias: string | null } | null;
  readonly blocked?: boolean;
  readonly models: readonly string[];
}

const TEAMS: readonly TeamRow[] = [
  { team_id: "team-research", team_alias: "Research", models: ["prod-models"] },
  { team_id: "team-unnamed", team_alias: null, models: ["gpt", "prod-models"] },
  { team_id: "team-support", team_alias: "Support", models: ["staging-models"] },
  { team_id: "team-platform", team_alias: "Platform", models: ["prod-models"] },
];

const KEYS: readonly KeyRow[] = [
  {
    token: "hash-ci",
    key_alias: "ci-key",
    key_name: "sk-...aaaa",
    team_id: "team-support",
    user_id: "user-1",
    user: { user_id: "user-1", user_email: "dev@example.com", user_alias: null },
    models: ["prod-models"],
  },
  {
    token: "hash-unnamed",
    key_alias: null,
    key_name: "sk-...bbbb",
    team_id: null,
    user_id: "user-2",
    user: { user_id: "user-2", user_email: "ops@example.com", user_alias: "Ops Bot" },
    blocked: true,
    models: ["prod-models"],
  },
  {
    token: "hash-other",
    key_alias: "other-key",
    key_name: "sk-...cccc",
    team_id: null,
    user_id: null,
    user: null,
    models: ["staging-models"],
  },
];

const network = vi.fn<typeof fetch>();

const page = <Row extends { readonly models: readonly string[] }>(
  rows: readonly Row[],
  params: URLSearchParams,
  sizeName: string,
) => {
  const group = params.get("access_group");
  const size = Number(params.get(sizeName));
  const start = (Number(params.get("page")) - 1) * size;
  const direction = params.get("sort_order") === "asc" ? 1 : -1;
  const sortValue = (row: Row) => String(Reflect.get(row, params.get("sort_by") ?? "") ?? "zzz");
  const matching = rows
    .filter((row) => group === null || row.models.includes(group))
    .toSorted((a, b) => direction * sortValue(a).localeCompare(sortValue(b), "en", { numeric: true }));
  return { rows: matching.slice(start, start + size), total: matching.length };
};

const serve = (teams: readonly TeamRow[], keys: readonly KeyRow[]) => async (input: RequestInfo | URL) => {
  const url = new URL(String(input), window.location.origin);
  if (url.pathname === "/v2/team/list") {
    const { rows, total } = page(teams, url.searchParams, "page_size");
    return Response.json({ teams: rows, total });
  }
  if (url.pathname === "/key/list") {
    const { rows, total } = page(keys, url.searchParams, "size");
    const expanded = url.searchParams.get("expand") === "user";
    return Response.json({
      keys: rows.map((key) => ({ ...key, user: expanded ? key.user : null })),
      total_count: total,
    });
  }
  return Response.json(teams);
};

function Host({ accessGroup }: { readonly accessGroup: string }) {
  const [tab, setTab] = useState<AccessGroupUsageTab>("teams");
  return <AccessGroupUsageSheet accessGroup={accessGroup} tab={tab} onTabChange={setTab} onClose={vi.fn()} />;
}

const renderSheet = (accessGroup: string) => {
  const view = renderWithProviders(<Host accessGroup={accessGroup} />);
  return {
    showGroup: (next: string) => view.rerender(<Host accessGroup={next} />),
    refresh: () => testQueryClient.invalidateQueries(),
  };
};

describe("AccessGroupUsageSheet", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    testQueryClient.clear();
    testQueryClient.setQueryData(teamKeys.list({}), TEAMS);
    network.mockImplementation(serve(TEAMS, KEYS));
    vi.stubGlobal("fetch", network);
  });

  afterEach(() => {
    onlineManager.setOnline(true);
  });

  it("lists only the teams that have the group in their models, each linked to its page", async () => {
    renderSheet("prod-models");

    expect(await screen.findByRole("link", { name: /Research/ })).toHaveAttribute(
      "href",
      expect.stringContaining("teams?team=team-research"),
    );
    expect(screen.getByRole("link", { name: "team-unnamed" })).toBeInTheDocument();
    expect(screen.queryByText("Support")).not.toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Teams 3" })).toBeInTheDocument();
    expect(screen.getAllByRole("link").map((link) => link.textContent)).toEqual([
      expect.stringContaining("Platform"),
      expect.stringContaining("Research"),
      "team-unnamed",
    ]);
  });

  it("lists only the keys that have the group in their models, with their team and owner", async () => {
    renderSheet("prod-models");
    await userEvent.click(await screen.findByRole("tab", { name: "Keys 2" }));

    const row = await screen.findByRole("row", { name: /ci-key/ });
    expect(within(row).getByRole("link", { name: /ci-key/ })).toHaveAttribute(
      "href",
      expect.stringContaining("api-keys?key=hash-ci"),
    );
    expect(within(row).getByRole("link", { name: "Support" })).toHaveAttribute(
      "href",
      expect.stringContaining("teams?team=team-support"),
    );
    expect(within(row).getByText("dev@example.com")).toBeInTheDocument();
    expect(within(row).getByText("Active")).toBeInTheDocument();
    const unnamed = screen.getByRole("row", { name: /sk-\.\.\.bbbb/ });
    expect(within(unnamed).getByText("Blocked")).toBeInTheDocument();
    expect(within(unnamed).getByText("Ops Bot")).toBeInTheDocument();
    expect(row.compareDocumentPosition(unnamed)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    expect(screen.queryByText("other-key")).not.toBeInTheDocument();
  });

  it("says so when no team or key has the group in its models", async () => {
    renderSheet("unused-group");

    expect(await screen.findByText("No team has this group in its models")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Keys 0" }));
    expect(await screen.findByText("No key has this group in its models")).toBeInTheDocument();
  });

  it.each([
    ["Teams", "/v2/team/list", "No team has this group in its models", /Research/],
    ["Keys", "/key/list", "No key has this group in its models", /ci-key/],
  ])(
    "reports a failed %s lookup instead of claiming nobody has the group, and recovers on retry",
    async (tab, failing, emptyMessage, recovered) => {
      const working = serve(TEAMS, KEYS);
      network.mockImplementation(async (input) =>
        String(input).includes(failing)
          ? Response.json({ error: "database is down" }, { status: 500 })
          : working(input),
      );
      renderSheet("prod-models");
      await userEvent.click(await screen.findByRole("tab", { name: tab }));

      const retry = await screen.findByRole("button", { name: /try again|retry/i });
      expect(screen.queryByText(emptyMessage)).not.toBeInTheDocument();

      network.mockImplementation(working);
      await userEvent.click(retry);

      expect(await screen.findByRole("link", { name: recovered })).toBeInTheDocument();
    },
  );

  it("does not claim nobody has the group while the browser is offline and nothing could be asked", async () => {
    onlineManager.setOnline(false);
    renderSheet("prod-models");

    expect(await screen.findByRole("tab", { name: "Teams" })).toBeInTheDocument();
    expect(screen.queryByText("No team has this group in its models")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Keys" }));
    expect(screen.queryByText("No key has this group in its models")).not.toBeInTheDocument();

    onlineManager.setOnline(true);
    expect(await screen.findByRole("link", { name: /ci-key/ })).toBeInTheDocument();
  });

  it("names teams from the list the dashboard already holds instead of loading every team again", async () => {
    testQueryClient.clear();
    renderSheet("prod-models");
    await userEvent.click(await screen.findByRole("tab", { name: "Keys 2" }));
    expect(await screen.findByRole("link", { name: "team-support" })).toBeInTheDocument();

    act(() => void testQueryClient.setQueryData(teamKeys.list({}), TEAMS));
    expect(await screen.findByRole("link", { name: "Support" })).toBeInTheDocument();

    const requested = network.mock.calls.map(([input]) => new URL(String(input), window.location.origin).pathname);
    expect(new Set(requested)).toEqual(new Set(["/v2/team/list", "/key/list"]));
  });

  it("drops the old rows and count when a refresh fails", async () => {
    const { refresh } = renderSheet("prod-models");
    await screen.findByRole("link", { name: /Research/ });

    network.mockImplementation(async () => Response.json({ error: "database is down" }, { status: 500 }));
    await refresh();

    expect(await screen.findByText("Teams could not be loaded")).toBeInTheDocument();
    expect(screen.queryByText("Research")).not.toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Teams" })).toBeInTheDocument();
  });

  it("never shows one group's teams under another group while the next lookup is loading", async () => {
    const { showGroup } = renderSheet("prod-models");
    await screen.findByRole("link", { name: /Research/ });

    network.mockImplementation(() => new Promise<Response>(() => undefined));
    showGroup("staging-models");

    expect(await screen.findByText(/staging-models/)).toBeInTheDocument();
    expect(screen.queryByText("Research")).not.toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "Teams 3" })).not.toBeInTheDocument();
  });

  it.each([
    ["Teams", "Squad"],
    ["Keys", "robot"],
  ])("pages through every one of the %s, never showing the previous page as the next", async (tab, name) => {
    const numbered = Array.from({ length: 27 }, (_, index) => index + 1);
    const teams = numbered.map((n) => ({ team_id: `team-${n}`, team_alias: `Squad ${n}`, models: ["prod-models"] }));
    const keys = numbered.map((n) => ({ ...KEYS[0], token: `hash-${n}`, key_alias: `robot ${n}` }));
    const working = serve(teams, keys);
    const gate = Promise.withResolvers<void>();
    network.mockImplementation(async (input) => {
      if (String(input).includes("page=2")) await gate.promise;
      return working(input);
    });
    renderSheet("prod-models");
    await userEvent.click(await screen.findByRole("tab", { name: `${tab} 27` }));

    expect(await screen.findByText(`${name} 25`)).toBeInTheDocument();
    expect(screen.queryByText(`${name} 26`)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /next/i }));

    await waitFor(() => expect(screen.queryByText(`${name} 25`)).not.toBeInTheDocument());
    gate.resolve();
    expect(await screen.findByText(`${name} 27`)).toBeInTheDocument();
  });
});
