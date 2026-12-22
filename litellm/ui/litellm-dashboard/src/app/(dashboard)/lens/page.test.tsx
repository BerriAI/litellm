import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useQueryState } from "nuqs";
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
vi.mock("next/font/google", () => ({ Hanken_Grotesk: () => ({ className: "hanken-grotesk" }) }));
vi.mock("./_components/spendInsightsApi", () => ({
  useApiInsights: insights,
  useApiTeamPeople: people,
}));

const session = (claims: Record<string, unknown> = {}) =>
  `header.${btoa(JSON.stringify({ key: "dashboard-key", auth_header_name: "X-Gateway-Key", ...claims }))}.signature`;

const team = (team_id: string, team_alias: string, spend: number, merged_prs: number | null = null) => ({
  team_id,
  team_alias,
  spend,
  merged_prs,
  by_task: { code_review: spend },
});

const DATA = {
  total_spend: 1000,
  labeled_spend: 1000,
  total_tokens: 1_000_000,
  sessions: 10,
  by_task: [{ task: "code_review", spend: 1000 }],
  by_team: [] as ReturnType<typeof team>[],
  by_month: [] as { month: string; spend: number; merged_prs: number | null }[],
};

const live = (data: Partial<typeof DATA> = {}) =>
  insights.mockReturnValue({ data: { ...DATA, ...data }, isError: false, refetch: vi.fn() });

const kpi = (name: string) => screen.getAllByRole("group", { name })[0];

function SelectTeamThroughUrl({ team: next }: { team: string }) {
  const [, setTeam] = useQueryState("selected_team");
  return <button onClick={() => void setTeam(next)}>Change URL</button>;
}

const TRACES = { searchParams: "?section=traces" };

describe("Lens route", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    setGlobalLitellmHeaderName("Authorization");
    auth.mockReturnValue({ token: session(), isLoading: false, isAuthorized: true });
    window.localStorage.clear();
    live();
    people.mockReturnValue({ data: [], isError: false });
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

  const oldMode = () => screen.getByRole("button", { name: "Go back to old mode" });
  const insightsHeading = () => screen.queryByRole("heading", { name: "Engineering outcomes" });

  it("opens on Spend Insights, goes back to old mode, and returns, clearing each mode's URL state", async () => {
    const onUrlUpdate = vi.fn();
    const url = () => onUrlUpdate.mock.lastCall?.[0].searchParams.toString();
    renderWithProviders(<LensPage />, { searchParams: "?date_from=2026-12-02&date_to=2026-12-09", onUrlUpdate });
    expect(insightsHeading()).toBeVisible();
    expect(workspace).not.toHaveBeenCalled();

    fireEvent.click(oldMode());
    expect(screen.getByText("Lens workspace")).toBeVisible();
    expect(insightsHeading()).not.toBeInTheDocument();
    await waitFor(() => expect(url()).toBe("section=traces"));

    fireEvent.click(screen.getByRole("button", { name: "Try Spend Insights Beta" }));
    expect(insightsHeading()).toBeVisible();
    expect(screen.queryByText("Lens workspace")).not.toBeInTheDocument();
    await waitFor(() => expect(url()).toBe(""));
  });

  it("remembers the chosen mode for the next plain visit until the other one is chosen", () => {
    const first = renderWithProviders(<LensPage />);
    fireEvent.click(oldMode());
    first.unmount();

    const second = renderWithProviders(<LensPage />);
    expect(screen.getByText("Lens workspace")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: /Try Spend Insights/ }));
    second.unmount();

    renderWithProviders(<LensPage />);
    expect(insightsHeading()).toBeVisible();
  });

  it.each(["?section=insights", "?client=codex", "?date_from=2026-12-02&date_to=2026-12-09"])(
    "opens the Spend Insights link %s for someone who chose old mode",
    (searchParams) => {
      const chosen = renderWithProviders(<LensPage />);
      fireEvent.click(oldMode());
      chosen.unmount();
      renderWithProviders(<LensPage />, { searchParams });
      expect(insightsHeading()).toBeVisible();
    },
  );

  it("does not remember old mode just because a link opened it", () => {
    renderWithProviders(<LensPage />, TRACES).unmount();
    renderWithProviders(<LensPage />);
    expect(insightsHeading()).toBeVisible();
  });

  it("marks Spend Insights as beta even when new badges are turned off", () => {
    window.localStorage.setItem("disableShowNewBadge", "true");
    renderWithProviders(<LensPage />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Lens Spend Insights Beta");
    expect(screen.getByText(/new and in beta. The old Lens is one click away/)).toBeVisible();
  });

  it("shows unlabeled spend so task rows add up to the headline total", () => {
    live({ total_spend: 1250 });
    renderWithProviders(<LensPage />);
    expect(screen.getByRole("button", { name: /Unlabeled/ })).toHaveTextContent("$250");
  });

  it("says what is not connected yet instead of filling real data with demo numbers", () => {
    live({
      by_month: [{ month: "2026-12", spend: 1000, merged_prs: null }],
      by_team: [team("ops", "Operations", 1000)],
    });
    renderWithProviders(<LensPage />);
    expect(kpi("Merged PRs")).toHaveTextContent("Not available");
    const note = "Not connected yet: Merged PRs, Median cycle time, Post-release defects, and Cost per PR.";
    expect(screen.getByText(note)).toBeVisible();
    expect(screen.getByText("Daily work by task and model is not connected yet.")).toBeVisible();
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();
    expect(screen.queryByText(/Only Engineering has linked/)).not.toBeInTheDocument();
    expect(screen.queryByText(/came from cache/)).not.toBeInTheDocument();
  });

  it("keeps real totals on the page when no team has spend", () => {
    renderWithProviders(<LensPage />);
    expect(kpi("AI spend")).toHaveTextContent("$1,000");
    expect(kpi("Cost per session")).toHaveTextContent("$100.00");
    expect(screen.queryByText("Nothing matches these filters")).not.toBeInTheDocument();
  });

  it("disables the filters real data cannot answer and says a shared link's filters are not applied", () => {
    renderWithProviders(<LensPage />, { searchParams: "?client=codex" });
    expect(screen.getByRole("combobox", { name: "Team" })).toBeDisabled();
    expect(screen.getByRole("status")).toHaveTextContent("Only the date filter works with live data so far");
  });

  it("loads people for the selected team over the dates in the URL", async () => {
    const period = { start: "2026-12-02", end: "2026-12-09" };
    live({ by_team: [team("team-ops", "Operations", 200), team("team-eng", "Engineering", 800)] });
    renderWithProviders(<LensPage />, { searchParams: `?date_from=${period.start}&date_to=${period.end}` });
    expect(insights).toHaveBeenLastCalledWith(period, true);
    expect(people).toHaveBeenLastCalledWith("team-eng", period);
    fireEvent.click(screen.getByRole("button", { name: "Operations" }));
    await waitFor(() => expect(people).toHaveBeenLastCalledWith("team-ops", period));
    expect(screen.getByRole("region", { name: "Operations" })).toHaveTextContent("$200.00 spent");
  });

  it("collapses the open team when it is selected again", () => {
    live({ by_team: [team("team-eng", "Engineering", 1000)] });
    people.mockReturnValue({
      data: [{ user_id: "u1", user_email: "dev@example.com", spend: 900, merged_prs: 3, by_task: {} }],
      isError: false,
    });
    renderWithProviders(<LensPage />);
    expect(screen.getByRole("button", { name: "dev@example.com" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Engineering" }));
    expect(screen.queryByRole("button", { name: "dev@example.com" })).not.toBeInTheDocument();
  });

  it("keeps the team in the URL when the person in it is gone", () => {
    live({ by_team: [team("team-eng", "Engineering", 800), team("team-ops", "Operations", 200)] });
    renderWithProviders(<LensPage />, { searchParams: "?selected_team=team-ops&selected_user=left" });
    expect(screen.getByRole("region", { name: "Operations" })).toHaveTextContent("$200.00 spent");
  });

  it("opens a newly selected team even if the previous one was collapsed", async () => {
    live({ by_team: [team("team-eng", "Engineering", 800), team("team-ops", "Operations", 200)] });
    renderWithProviders(
      <>
        <LensPage />
        <SelectTeamThroughUrl team="team-ops" />
      </>,
    );
    fireEvent.click(screen.getByRole("button", { name: "Engineering" }));
    expect(screen.getByRole("button", { name: "Engineering" })).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(screen.getByRole("button", { name: "Change URL" }));
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Operations" })).toHaveAttribute("aria-expanded", "true"),
    );
  });

  it("shows real spend for older dates when the last six months have none", () => {
    insights.mockImplementation(({ start }: { start: string }, enabled: boolean) => ({
      data: enabled ? { ...DATA, total_spend: start === "2025-01-01" ? 1000 : 0 } : undefined,
      isError: false,
    }));
    renderWithProviders(<LensPage />, { searchParams: "?date_from=2025-01-01&date_to=2025-01-31" });
    expect(kpi("AI spend")).toHaveTextContent("$1,000");
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();
  });

  it("asks to retry, never showing demo numbers, when a refresh of real spend fails", () => {
    insights.mockReturnValue({ data: DATA, isError: true, refetch: vi.fn() });
    renderWithProviders(<LensPage />);
    expect(screen.getByText("Could not load spend insights")).toBeVisible();
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();
  });

  it("says a team has no PR data instead of showing zero PRs", () => {
    live({ by_team: [team("team-eng", "Engineering", 800, 4), team("team-ops", "Operations", 200)] });
    renderWithProviders(<LensPage />);
    expect(screen.getByRole("row", { name: /Engineering/ })).toHaveTextContent("$200.00");
    expect(within(screen.getByRole("row", { name: /Operations/ })).getByText("No PR data")).toBeVisible();
  });

  it("offers a retry, not demo data, when real data stops loading", () => {
    const refetch = vi.fn();
    insights.mockImplementation(({ start }: { start: string }) =>
      start === "2026-12-02" ? { data: undefined, isError: true, refetch } : { data: DATA, isError: false },
    );
    renderWithProviders(<LensPage />, { searchParams: "?date_from=2026-12-02&date_to=2026-12-09" });
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /retry|try again/i }));
    expect(refetch).toHaveBeenCalledOnce();
  });

  it.each([
    "?section=traces",
    "?tab=traces&team_id=team-1",
    "?trace=trace-1",
    "?trace_ref=ref-1&span=span-1",
    "?view=sessions",
    "?days=7",
  ])("opens the old Lens link %s in old mode", (search) => {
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
});

describe("Spend Insights filters on demo data", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    auth.mockReturnValue({ token: session(), isLoading: false, isAuthorized: true });
    window.localStorage.clear();
    insights.mockReturnValue({ data: undefined, isError: true, refetch: vi.fn() });
    people.mockReturnValue({ data: undefined, isError: false });
  });

  const open = (searchParams = "") => {
    const onUrlUpdate = vi.fn();
    renderWithProviders(<LensPage />, { searchParams, onUrlUpdate });
    return { url: () => onUrlUpdate.mock.lastCall?.[0].searchParams.toString() };
  };

  it("restores a filtered view from its link and says which measures cannot be split", () => {
    open("?team=engineering&client=claude-code,codex");
    expect(screen.getByRole("combobox", { name: "Client: Claude Code, Codex" })).toBeVisible();
    expect(screen.getByRole("combobox", { name: "Team: Engineering" })).toBeVisible();
    expect(kpi("Merged PRs")).toHaveTextContent(/PRs\d+/);
    expect(kpi("Cost per PR")).toHaveTextContent(/PR\$\d+\.\d\d/);
    expect(screen.getByText("Not tracked by client: Post-release defects.")).toBeVisible();
    expect(kpi("AI spend")).not.toHaveTextContent("$18,122");
    expect(screen.queryByRole("button", { name: "Operations" })).not.toBeInTheDocument();
  });

  it("explains missing PRs the same way in both cards when a model is picked", () => {
    open("?model=gpt-6.2-sol");
    expect(screen.getByText(/^Not tracked by model: Merged PRs/)).toBeVisible();
    expect(screen.getByText(/Merged PRs are linked to a client, not to a model/)).toBeVisible();
    expect(screen.queryByText(/Only Engineering has linked/)).not.toBeInTheDocument();
    const engineering = screen.getByRole("row", { name: /Engineering/ });
    expect(within(engineering).queryByText("No PR data")).not.toBeInTheDocument();
  });

  it("writes a picked client to the URL and clears every filter at once", async () => {
    const user = userEvent.setup();
    const { url } = open("?team=engineering");
    await user.click(screen.getByRole("combobox", { name: "Client" }));
    await user.click(await screen.findByRole("option", { name: "Codex" }));
    await waitFor(() => expect(url()).toBe("team=engineering&client=codex"));
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Clear" }));
    await waitFor(() => expect(url()).toBe(""));
    expect(kpi("AI spend")).toHaveTextContent("$18,122");
  });

  it("explains that GitHub Copilot is not measured and offers a way back", async () => {
    open("?client=copilot");
    expect(screen.getByText(/Copilot runs outside the gateway/)).toBeVisible();
    expect(screen.getByText("Nothing matches these filters")).toBeVisible();
    expect(screen.queryByText("$0")).not.toBeInTheDocument();
    fireEvent.click(screen.getAllByRole("button", { name: "Clear" })[1]);
    expect(await screen.findByRole("heading", { name: "Engineering outcomes" })).toBeVisible();
  });

  it("shares the current view with its dates fixed", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    const clipboard = { writeText } as unknown as Clipboard;
    vi.spyOn(navigator, "clipboard", "get").mockReturnValue(clipboard);
    window.history.replaceState(null, "", "/ui/lens/?client=codex");
    open("?client=codex");
    fireEvent.click(screen.getByRole("button", { name: "Share" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledOnce());
    expect(new URL(writeText.mock.lastCall?.[0]).search).toBe("?client=codex&date_from=2026-12-01&date_to=2026-12-16");
    vi.restoreAllMocks();
  });
});
