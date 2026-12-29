import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "sk-test", userId: "admin", userRole: "Admin" }),
}));

const push = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", () => ({ useRouter: () => ({ push }) }));

import AccessGroupUsageSheet from "./AccessGroupUsageSheet";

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
  readonly models: readonly string[];
}

const TEAMS: readonly TeamRow[] = [
  { team_id: "team-research", team_alias: "Research", models: ["prod-models"] },
  { team_id: "team-unnamed", team_alias: null, models: ["gpt", "prod-models"] },
  { team_id: "team-support", team_alias: "Support", models: ["staging-models"] },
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
    user_id: null,
    user: null,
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
  const matching = rows.filter((row) => group === null || row.models.includes(group));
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
    return Response.json({ keys: rows, total_count: total });
  }
  return Response.json(teams);
};

const sheet = (accessGroup: string | null) => <AccessGroupUsageSheet accessGroup={accessGroup} onClose={vi.fn()} />;

const renderSheet = (accessGroup: string) => {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const view = render(sheet(accessGroup), {
    wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>,
  });
  return { showGroup: (next: string) => view.rerender(sheet(next)) };
};

describe("AccessGroupUsageSheet", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    network.mockImplementation(serve(TEAMS, KEYS));
    vi.stubGlobal("fetch", network);
  });

  it("lists only the teams that have the group in their models, each linked to its page", async () => {
    renderSheet("prod-models");

    expect(await screen.findByRole("link", { name: /Research/ })).toHaveAttribute(
      "href",
      expect.stringContaining("teams?team=team-research"),
    );
    expect(screen.getByRole("link", { name: "team-unnamed" })).toBeInTheDocument();
    expect(screen.queryByText("Support")).not.toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Teams 2" })).toBeInTheDocument();
  });

  it("lists only the keys that have the group in their models, with their team and owner", async () => {
    renderSheet("prod-models");
    await userEvent.click(await screen.findByRole("tab", { name: "Keys 2" }));

    const row = await screen.findByRole("row", { name: /ci-key/ });
    expect(within(row).getByRole("link", { name: /ci-key/ })).toHaveAttribute(
      "href",
      expect.stringContaining("api-keys?key=hash-ci"),
    );
    expect(await within(row).findByText("Support")).toBeInTheDocument();
    expect(within(row).getByText("dev@example.com")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "sk-...bbbb" })).toBeInTheDocument();
    expect(screen.queryByText("other-key")).not.toBeInTheDocument();
  });

  it("says so when no team or key has the group in its models", async () => {
    renderSheet("unused-group");

    expect(await screen.findByText("No team has this group in its models")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Keys 0" }));
    expect(await screen.findByText("No key has this group in its models")).toBeInTheDocument();
  });

  it("reports a failed lookup instead of claiming nobody has the group, and recovers on retry", async () => {
    network.mockImplementation(async () => Response.json({ error: { message: "database is down" } }, { status: 500 }));
    renderSheet("prod-models");

    const retry = await screen.findByRole("button", { name: /try again|retry/i });
    expect(screen.queryByText("No team has this group in its models")).not.toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Teams" })).toBeInTheDocument();

    network.mockImplementation(serve(TEAMS, KEYS));
    await userEvent.click(retry);

    expect(await screen.findByRole("link", { name: /Research/ })).toBeInTheDocument();
  });

  it("never shows one group's teams under another group while the next lookup is loading", async () => {
    const { showGroup } = renderSheet("prod-models");
    await screen.findByRole("link", { name: /Research/ });

    network.mockImplementation(() => new Promise<Response>(() => undefined));
    showGroup("staging-models");

    expect(await screen.findByText(/staging-models/)).toBeInTheDocument();
    expect(screen.queryByText("Research")).not.toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "Teams 2" })).not.toBeInTheDocument();
  });

  it("pages through every team that has the group", async () => {
    const many = Array.from({ length: 12 }, (_, index) => ({
      team_id: `team-${index + 1}`,
      team_alias: `Squad ${index + 1}`,
      models: ["prod-models"],
    }));
    network.mockImplementation(serve(many, []));
    renderSheet("prod-models");

    expect(await screen.findByText("Squad 10")).toBeInTheDocument();
    expect(screen.queryByText("Squad 11")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /next/i }));

    expect(await screen.findByText("Squad 12")).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByText("Squad 1")).not.toBeInTheDocument());
  });
});
