import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../../tests/test-utils";
import { getGlobalLitellmHeaderName, setGlobalLitellmHeaderName } from "@/components/networking";
import LensPage from "./page";

const { auth, workspace, insights, people } = vi.hoisted(() => ({
  auth: vi.fn<() => { token: string | null; isLoading: boolean; isAuthorized: boolean; userRole?: string }>(),
  workspace: vi.fn(),
  insights: vi.fn(),
  people: vi.fn(),
}));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: auth }));
vi.mock("@/components/lens/EmbeddedLens", () => ({
  EmbeddedLens: (credentials: { accessToken: string; headerName: string }) => {
    workspace(credentials);
    return <div>Lens workspace</div>;
  },
}));
vi.mock("./_components/spendInsightsApi", () => ({
  useSpendInsights: insights,
  useTeamPeople: people,
}));

const session = (claims: Record<string, unknown> = {}) =>
  `header.${btoa(JSON.stringify({ key: "dashboard-key", auth_header_name: "X-Gateway-Key", ...claims }))}.signature`;

const DATA = {
  total_spend: 1000,
  labeled_spend: 1000,
  total_tokens: 1_000_000,
  sessions: 10,
  by_task: [{ task: "code_review", spend: 1000 }],
  by_team: [],
  by_month: [],
  optimize: [],
};

const TRACES = { searchParams: "?section=traces" };

describe("Lens route", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    setGlobalLitellmHeaderName("Authorization");
    auth.mockReturnValue({ token: session(), isLoading: false, isAuthorized: true, userRole: "Admin" });
    insights.mockReturnValue({ data: DATA, isLoading: false, isDemo: false });
    people.mockReturnValue({ data: [], isLoading: false, isError: false });
  });

  it.each([
    { token: session(), isLoading: true, isAuthorized: true },
    { token: null, isLoading: false, isAuthorized: false },
  ])("does not mount Lens until the dashboard session is loaded and authorized %j", (state) => {
    auth.mockReturnValue(state);
    renderWithProviders(<LensPage />, TRACES);
    expect(screen.queryByText("Lens workspace")).not.toBeInTheDocument();
    expect(screen.queryByText("Lens Spend Insights")).not.toBeInTheDocument();
    expect(workspace).not.toHaveBeenCalled();
  });

  it("opens on Spend Insights and switches to Traces through the URL", async () => {
    const onUrlUpdate = vi.fn();
    renderWithProviders(<LensPage />, { onUrlUpdate });
    expect(screen.getByRole("heading", { name: "Engineering outcomes" })).toBeVisible();
    expect(workspace).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("radio", { name: "Traces" }));
    expect(screen.getByText("Lens workspace")).toBeVisible();
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.toString()).toBe("section=traces"));

    fireEvent.click(screen.getByRole("radio", { name: "Spend Insights" }));
    expect(screen.getByRole("heading", { name: "Engineering outcomes" })).toBeVisible();
    expect(screen.queryByText("Lens workspace")).not.toBeInTheDocument();
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.toString()).toBe(""));
  });

  it("shows unlabeled spend so task rows add up to the headline total", () => {
    insights.mockReturnValue({ data: { ...DATA, total_spend: 1250 }, isLoading: false, isDemo: false });
    renderWithProviders(<LensPage />);
    expect(screen.getByText("Unlabeled")).toBeVisible();
    expect(screen.getByText("$250")).toBeVisible();
  });

  it("shows no merged PR count or cost per PR until GitHub is connected", () => {
    const byMonth = [{ month: "2026-12", spend: 1000, merged_prs: null }];
    insights.mockReturnValue({ data: { ...DATA, by_month: byMonth }, isLoading: false, isDemo: false });
    renderWithProviders(<LensPage />);
    expect(screen.getByRole("link", { name: "Connect GitHub to see merged PRs" })).toBeVisible();
    expect(screen.queryByText("Cost per PR")).not.toBeInTheDocument();
    expect(screen.queryByText("Merged PRs")).not.toBeInTheDocument();
  });

  const team = (team_id: string, team_alias: string, spend: number, merged_prs: number | null = null) => ({
    team_id,
    team_alias,
    spend,
    merged_prs,
    by_task: { code_review: spend },
  });
  it("loads the open team's people for the page's date range and follows the team you select", () => {
    const byTeam = [team("team-ops", "Operations", 200), team("team-eng", "Engineering", 800)];
    insights.mockReturnValue({ data: { ...DATA, by_team: byTeam }, isLoading: false, isDemo: false });
    renderWithProviders(<LensPage />);
    const [[pageRange]] = insights.mock.calls;
    expect(pageRange).toEqual({ start_date: expect.any(String), end_date: expect.any(String) });
    expect(people).toHaveBeenLastCalledWith("team-eng", pageRange, false);
    fireEvent.click(screen.getByRole("button", { name: "Operations" }));
    expect(people).toHaveBeenLastCalledWith("team-ops", pageRange, false);
    expect(screen.getByRole("region", { name: "Operations" })).toHaveTextContent("$200.00 spent");
  });

  it("collapses the open team when it is selected again", () => {
    insights.mockReturnValue({
      data: { ...DATA, by_team: [team("team-eng", "Engineering", 1000)] },
      isLoading: false,
      isDemo: false,
    });
    people.mockReturnValue({
      data: [{ user_id: "u1", user_email: "dev@example.com", spend: 900, merged_prs: 3, by_task: {} }],
      isLoading: false,
      isError: false,
    });
    renderWithProviders(<LensPage />);
    expect(screen.getByRole("button", { name: "dev@example.com" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Engineering" }));
    expect(screen.queryByRole("button", { name: "dev@example.com" })).not.toBeInTheDocument();
  });

  it("says a team has no PR data instead of showing zero PRs", () => {
    const byTeam = [team("team-eng", "Engineering", 800, 4), team("team-ops", "Operations", 200)];
    insights.mockReturnValue({ data: { ...DATA, by_team: byTeam }, isLoading: false, isDemo: false });
    renderWithProviders(<LensPage />);
    expect(screen.getByRole("row", { name: /Engineering/ })).toHaveTextContent("$200.00");
    const operations = screen.getByRole("row", { name: /Operations/ });
    expect(within(operations).getByText("No PR data")).toBeVisible();
    expect(screen.queryByRole("columnheader", { name: "Sessions" })).not.toBeInTheDocument();
  });

  it("leaves out measures real data does not have yet", () => {
    renderWithProviders(<LensPage />);
    for (const label of ["Median cycle time", "Post-release defects", "Delivery health"])
      expect(screen.queryByText(label)).not.toBeInTheDocument();
    expect(screen.queryByText(/came from cache/)).not.toBeInTheDocument();
  });

  it("shows gateway activity as unavailable for real data and still opens Traces", () => {
    renderWithProviders(<LensPage />);
    expect(screen.getByText(/not available from this proxy yet/)).toBeVisible();
    expect(screen.queryByRole("radio", { name: "Sessions" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Open traces" }));
    expect(screen.getByText("Lens workspace")).toBeVisible();
  });

  it.each(["", "?insight=outcomes", "?insight=teams", "?insight=work&insight_team=gone"])(
    "answers everything on one page at %j",
    (searchParams) => {
      renderWithProviders(<LensPage />, { searchParams });
      const sections = screen.getAllByRole("heading", { level: 2 }).map((heading) => heading.textContent);
      expect(sections).toEqual(["Engineering outcomes", "AI spend by team", "Gateway activity"]);
      expect(screen.queryByRole("tab")).not.toBeInTheDocument();
      expect(screen.getAllByRole("link", { name: /Find savings/ })).toHaveLength(1);
      expect(screen.getAllByRole("button", { name: "Export report" })).toHaveLength(1);
    },
  );

  it.each([
    ["Admin", 1],
    ["Internal User", 0],
  ])("links %s to budgets only when they can open that page", (userRole, links) => {
    auth.mockReturnValue({ token: session(), isLoading: false, isAuthorized: true, userRole });
    renderWithProviders(<LensPage />);
    expect(screen.queryAllByRole("link", { name: "Review budget" })).toHaveLength(links);
    expect(screen.getByRole("link", { name: /Find savings/ })).toHaveAttribute(
      "href",
      expect.stringMatching(/cost-optimization$/),
    );
  });

  it.each([
    "?tab=traces&team_id=team-1",
    "?trace=trace-1",
    "?trace_ref=ref-1&span=span-1",
    "?view=sessions",
    "?days=7",
  ])("keeps the Lens workspace deep link %s on Traces", (search) => {
    renderWithProviders(<LensPage />, { searchParams: search });
    expect(screen.getByText("Lens workspace")).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Engineering outcomes" })).not.toBeInTheDocument();
  });

  it("uses the authorized token key and custom header while the global header is still Authorization", () => {
    expect(getGlobalLitellmHeaderName()).toBe("Authorization");
    renderWithProviders(<LensPage />, TRACES);
    expect(screen.getByText("Lens workspace")).toBeVisible();
    expect(workspace).toHaveBeenCalledWith(
      expect.objectContaining({ accessToken: "dashboard-key", headerName: "X-Gateway-Key" }),
    );
  });

  it("uses Authorization when the dashboard session has no custom header", () => {
    auth.mockReturnValue({ token: session({ auth_header_name: undefined }), isLoading: false, isAuthorized: true });
    renderWithProviders(<LensPage />, TRACES);
    expect(workspace).toHaveBeenCalledWith(
      expect.objectContaining({ accessToken: "dashboard-key", headerName: "Authorization" }),
    );
  });

  it("marks demo data with a badge and asks the people hook for demo people", () => {
    const byTeam = [team("team-eng", "Engineering", 1000, 9)];
    insights.mockReturnValue({ data: { ...DATA, by_team: byTeam }, isLoading: false, isDemo: true });
    renderWithProviders(<LensPage />);
    expect(screen.getByText("Demo data")).toBeVisible();
    expect(people).toHaveBeenCalledWith("team-eng", expect.anything(), true);
  });

  it("shows no demo badge for real data", () => {
    renderWithProviders(<LensPage />);
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();
  });
});
