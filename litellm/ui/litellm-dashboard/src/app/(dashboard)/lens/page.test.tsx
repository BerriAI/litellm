import { fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../../tests/test-utils";
import { getGlobalLitellmHeaderName, setGlobalLitellmHeaderName } from "@/components/networking";
import LensPage from "./page";

const { auth, workspace, insights, people } = vi.hoisted(() => ({
  auth: vi.fn<() => { token: string | null; isLoading: boolean; isAuthorized: boolean }>(),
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
    auth.mockReturnValue({ token: session(), isLoading: false, isAuthorized: true });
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
    expect(screen.getByText("1 · Where is my AI spend going?")).toBeVisible();
    expect(workspace).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("radio", { name: "Traces" }));
    expect(screen.getByText("Lens workspace")).toBeVisible();
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.toString()).toBe("section=traces"));

    fireEvent.click(screen.getByRole("radio", { name: "Spend Insights" }));
    expect(screen.getByText("1 · Where is my AI spend going?")).toBeVisible();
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
    expect(screen.queryByText("Cost per merged PR")).not.toBeInTheDocument();
    expect(screen.queryByText("Merged PRs")).not.toBeInTheDocument();
  });

  it("loads a team's people for the same date range as the page when the team is expanded", () => {
    const byTeam = [
      { team_id: "team-eng", team_alias: "Engineering", spend: 1000, merged_prs: null, by_task: { code_review: 1000 } },
    ];
    insights.mockReturnValue({ data: { ...DATA, by_team: byTeam }, isLoading: false, isDemo: false });
    renderWithProviders(<LensPage />);
    expect(people).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Engineering" }));
    const [[pageRange]] = insights.mock.calls;
    expect(people).toHaveBeenCalledWith("team-eng", pageRange, false);
    expect(pageRange).toEqual({ start_date: expect.any(String), end_date: expect.any(String) });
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
    expect(screen.queryByText("1 · Where is my AI spend going?")).not.toBeInTheDocument();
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
    const byTeam = [
      { team_id: "team-eng", team_alias: "Engineering", spend: 1000, merged_prs: 9, by_task: { code_review: 1000 } },
    ];
    insights.mockReturnValue({ data: { ...DATA, by_team: byTeam }, isLoading: false, isDemo: true });
    renderWithProviders(<LensPage />);
    expect(screen.getByText("Demo data")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Engineering" }));
    expect(people).toHaveBeenCalledWith("team-eng", expect.anything(), true);
  });

  it("shows no demo badge for real data", () => {
    renderWithProviders(<LensPage />);
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();
  });
});
