import { focusManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useQueryState } from "nuqs";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";
import { AuthProvider } from "@/contexts/AuthContext";
import { clearTokenCookies } from "@/utils/cookieUtils";
import { useLensView } from "@/components/lens/lensView";
import LensPage from "./page";

const SidebarMode = () => <output aria-label="Sidebar mode">{useLensView()[0]}</output>;

vi.unmock("@/app/(dashboard)/hooks/useAuthorized");
vi.mock("next/font/google", () => ({ Hanken_Grotesk: () => ({ className: "hanken-grotesk" }) }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
}));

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

const NOT_FOUND = () => Response.json({ detail: "Not Found" }, { status: 404 });
const network = vi.fn<typeof fetch>();
const insights = vi.fn<(url: URL) => Response>();
const people = vi.fn<(url: URL) => Response>();

const live = (data: Partial<typeof DATA> = {}) =>
  insights.mockImplementation(() => Response.json({ ...DATA, ...data }));

const kpi = (name: string) => screen.getAllByRole("group", { name })[0];
const oldMode = () => screen.getByRole("button", { name: "Go back to old mode" });
const insightsHeading = () => screen.queryByRole("heading", { name: "Engineering outcomes" });
const oldLens = () => screen.findByTitle("Lens");

function SelectTeamThroughUrl({ team: next }: { team: string }) {
  const [, setTeam] = useQueryState("selected_team");
  return <button onClick={() => void setTeam(next)}>Change URL</button>;
}

const renderLens = (searchParams = "", extra?: React.ReactNode) => {
  window.history.replaceState(null, "", `/ui/lens/${searchParams}`);
  const onUrlUpdate = vi.fn();
  const view = renderWithProviders(
    <AuthProvider>
      <LensPage />
      {extra}
    </AuthProvider>,
    { searchParams, onUrlUpdate },
  );
  return { ...view, url: () => onUrlUpdate.mock.lastCall?.[0].searchParams.toString() };
};

const open = async (searchParams = "", extra?: React.ReactNode) => {
  const view = renderLens(searchParams, extra);
  await screen.findByRole("button", { name: "Share" });
  return view;
};

beforeEach(() => {
  testQueryClient.clear();
  window.localStorage.clear();
  clearTokenCookies();
  const claims = {
    key: "dashboard-key",
    user_id: "alice",
    user_role: "proxy_admin",
    exp: Math.floor(Date.now() / 1000) + 3600,
  };
  document.cookie = `token=header.${btoa(JSON.stringify(claims))}.signature; Path=/`;
  live();
  people.mockImplementation(() => Response.json([]));
  vi.stubGlobal("fetch", network);
  network.mockImplementation(async (input) => {
    const url = new URL(input instanceof Request ? input.url : String(input), window.location.href);
    if (url.pathname === "/lens/spend-insights") return insights(url);
    if (url.pathname.startsWith("/lens/spend-insights/teams/")) return people(url);
    if (url.pathname === "/lens/ui/")
      return new Response("<html></html>", { headers: { "X-Lens-UI-Auth": "bearer-v1" } });
    if (url.pathname === "/lens/service") return Response.json({ configured: true, connected: true });
    return Response.json({});
  });
});

afterEach(() => {
  testQueryClient.clear();
  clearTokenCookies();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("switching between Spend Insights and old mode", () => {
  it("goes back to old mode and returns, clearing each mode's URL state", async () => {
    const { url } = await open("?date_from=2026-12-02&date_to=2026-12-09");
    fireEvent.click(oldMode());
    expect(await oldLens()).toBeVisible();
    expect(insightsHeading()).not.toBeInTheDocument();
    await waitFor(() => expect(url()).toBe("section=traces"));

    fireEvent.click(screen.getByRole("button", { name: "Try Spend Insights Beta" }));
    expect(insightsHeading()).toBeVisible();
    expect(screen.queryByTitle("Lens")).not.toBeInTheDocument();
    await waitFor(() => expect(url()).toBe(""));
  });

  it("remembers the chosen mode for the next plain visit until the other one is chosen", async () => {
    const first = await open();
    fireEvent.click(oldMode());
    first.unmount();

    const second = renderLens();
    expect(await oldLens()).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: /Try Spend Insights/ }));
    second.unmount();

    await open();
    expect(insightsHeading()).toBeVisible();
  });

  it.each(["?section=insights", "?client=codex", "?date_from=2026-12-02&date_to=2026-12-09"])(
    "opens the Spend Insights link %s for someone who chose old mode",
    async (searchParams) => {
      const chosen = await open();
      fireEvent.click(oldMode());
      chosen.unmount();
      await open(searchParams);
      expect(insightsHeading()).toBeVisible();
    },
  );

  it.each([
    "?section=traces",
    "?tab=traces&team_id=team-1",
    "?trace=trace-1",
    "?trace_ref=ref-1&span=span-1",
    "?view=sessions",
    "?days=7",
  ])("opens the old Lens link %s in old mode", async (search) => {
    renderLens(search);
    expect(await oldLens()).toBeVisible();
    expect(insightsHeading()).not.toBeInTheDocument();
  });

  it("does not remember old mode just because a link opened it", async () => {
    const linked = renderLens("?section=traces");
    expect(await oldLens()).toBeVisible();
    linked.unmount();
    await open();
    expect(insightsHeading()).toBeVisible();
  });

  it("stays in old mode when a trace opened from a shared link is closed", async () => {
    const { url } = renderLens("?trace=trace-1");
    const frame = await oldLens();
    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          source: (frame as HTMLIFrameElement).contentWindow,
          origin: window.location.origin,
          data: { channel: "litellm-lens:v1", type: "location", search: "" },
        }),
      );
    });
    await waitFor(() => expect(url()).toBe(""));
    expect(screen.getByTitle("Lens")).toBeVisible();
    expect(insightsHeading()).not.toBeInTheDocument();
  });

  it("gives the sidebar the saved mode again after a trace link is closed and Lens is left", async () => {
    window.history.replaceState(null, "", "/ui/lens/?trace=trace-1");
    const visit = (inLens: boolean) => (
      <AuthProvider>
        {inLens && <LensPage />}
        <SidebarMode />
      </AuthProvider>
    );
    const view = renderWithProviders(visit(true), { searchParams: "?trace=trace-1" });
    const frame = await oldLens();
    act(() => {
      window.dispatchEvent(
        new MessageEvent("message", {
          source: (frame as HTMLIFrameElement).contentWindow,
          origin: window.location.origin,
          data: { channel: "litellm-lens:v1", type: "location", search: "" },
        }),
      );
    });
    await waitFor(() => expect(screen.getByLabelText("Sidebar mode")).toHaveTextContent("traces"));
    expect(screen.getByTitle("Lens")).toBeVisible();
    view.rerender(visit(false));
    await waitFor(() => expect(screen.getByLabelText("Sidebar mode")).toHaveTextContent("insights"));
  });

  it("follows a mode chosen in another tab after switching back to Spend Insights", async () => {
    const { url } = await open("", <SidebarMode />);
    fireEvent.click(oldMode());
    await waitFor(() => expect(url()).toBe("section=traces"));
    fireEvent.click(screen.getByRole("button", { name: /Try Spend Insights/ }));
    await waitFor(() => expect(url()).toBe(""));
    expect(insightsHeading()).toBeVisible();
    act(() => {
      window.localStorage.setItem("litellm-lens-view", '"traces"');
      window.dispatchEvent(new StorageEvent("storage", { key: "litellm-lens-view", newValue: '"traces"' }));
    });
    expect(await oldLens()).toBeVisible();
    expect(screen.getByLabelText("Sidebar mode")).toHaveTextContent("traces");
  });

  it("marks Spend Insights as beta even when new badges are turned off", async () => {
    window.localStorage.setItem("disableShowNewBadge", "true");
    await open();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Lens Spend Insights Beta");
    expect(screen.getByText(/new and in beta. The old Lens is one click away/)).toBeVisible();
  });
});

describe("real spend", () => {
  it("shows unlabeled spend so task rows add up to the headline total", async () => {
    live({ total_spend: 1250 });
    await open();
    expect(screen.getByRole("button", { name: /Unlabeled/ })).toHaveTextContent("$250");
  });

  it("says what is not connected yet instead of filling real data with demo numbers", async () => {
    live({
      by_month: [{ month: "2026-12", spend: 1000, merged_prs: null }],
      by_team: [team("ops", "Operations", 1000)],
    });
    await open();
    expect(kpi("Merged PRs")).toHaveTextContent("Not available");
    const note = "Not connected yet: Merged PRs, Median cycle time, Post-release defects, and Cost per PR.";
    expect(screen.getByText(note)).toBeVisible();
    expect(screen.getByText("Daily work by task and model is not connected yet.")).toBeVisible();
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();
    expect(screen.queryByText(/Only Engineering has linked/)).not.toBeInTheDocument();
    expect(screen.queryByText(/came from cache/)).not.toBeInTheDocument();
  });

  it("keeps real totals on the page when no team has spend", async () => {
    await open();
    expect(kpi("AI spend")).toHaveTextContent("$1,000");
    expect(kpi("Cost per session")).toHaveTextContent("$100.00");
    expect(screen.queryByText("Nothing matches these filters")).not.toBeInTheDocument();
  });

  it("disables the filters real data cannot answer and says a shared link's filters are not applied", async () => {
    await open("?client=codex");
    expect(screen.getByRole("combobox", { name: "Team" })).toBeDisabled();
    expect(screen.getByText(/Only the date filter works with live data so far/)).toBeVisible();
  });

  it("loads people for the selected team over the dates in the URL", async () => {
    live({ by_team: [team("team-ops", "Operations", 200), team("team-eng", "Engineering", 800)] });
    await open("?date_from=2026-12-02&date_to=2026-12-09");
    const lastPeople = () => `${people.mock.lastCall?.[0].pathname}${people.mock.lastCall?.[0].search}`;
    const dates = "people?start_date=2026-12-02&end_date=2026-12-09";
    await waitFor(() => expect(lastPeople()).toBe(`/lens/spend-insights/teams/team-eng/${dates}`));
    fireEvent.click(screen.getByRole("button", { name: "Operations" }));
    await waitFor(() => expect(lastPeople()).toBe(`/lens/spend-insights/teams/team-ops/${dates}`));
    expect(screen.getByRole("region", { name: "Operations" })).toHaveTextContent("$200.00 spent");
  });

  it("collapses the open team when it is selected again", async () => {
    live({ by_team: [team("team-eng", "Engineering", 1000)] });
    const person = { user_id: "u1", user_email: "dev@example.com", spend: 900, merged_prs: 3, by_task: {} };
    people.mockImplementation(() => Response.json([person]));
    await open();
    expect(await screen.findByRole("button", { name: "dev@example.com" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Engineering" }));
    expect(screen.queryByRole("button", { name: "dev@example.com" })).not.toBeInTheDocument();
  });

  it("keeps the team in the URL when the person in it is gone", async () => {
    live({ by_team: [team("team-eng", "Engineering", 800), team("team-ops", "Operations", 200)] });
    await open("?selected_team=team-ops&selected_user=left");
    expect(screen.getByRole("region", { name: "Operations" })).toHaveTextContent("$200.00 spent");
  });

  it("opens a newly selected team even if the previous one was collapsed", async () => {
    live({ by_team: [team("team-eng", "Engineering", 800), team("team-ops", "Operations", 200)] });
    await open("", <SelectTeamThroughUrl team="team-ops" />);
    fireEvent.click(screen.getByRole("button", { name: "Engineering" }));
    expect(screen.getByRole("button", { name: "Engineering" })).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(screen.getByRole("button", { name: "Change URL" }));
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Operations" })).toHaveAttribute("aria-expanded", "true"),
    );
  });

  it("shows real spend for older dates when the last six months have none", async () => {
    insights.mockImplementation(({ searchParams }) =>
      Response.json({ ...DATA, total_spend: searchParams.get("start_date") === "2025-01-01" ? 1000 : 0 }),
    );
    await open("?date_from=2025-01-01&date_to=2025-01-31");
    expect(kpi("AI spend")).toHaveTextContent("$1,000");
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();
  });

  it("asks to retry, never showing demo numbers, when a refresh of real spend fails", async () => {
    await open();
    insights.mockImplementation(NOT_FOUND);
    await act(() => testQueryClient.refetchQueries({ queryKey: ["lensSpendInsights"] }));
    expect(await screen.findByText("Could not load spend insights")).toBeVisible();
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();

    live();
    fireEvent.click(screen.getByRole("button", { name: /retry|try again/i }));
    await waitFor(() => expect(insightsHeading()).toBeVisible());
  });

  it("says a team has no PR data instead of showing zero PRs", async () => {
    live({ by_team: [team("team-eng", "Engineering", 800, 4), team("team-ops", "Operations", 200)] });
    await open();
    expect(screen.getByRole("row", { name: /Engineering/ })).toHaveTextContent("$200.00");
    expect(within(screen.getByRole("row", { name: /Operations/ })).getByText("No PR data")).toBeVisible();
  });
});

describe("Spend Insights filters on demo data", () => {
  beforeEach(() => {
    insights.mockImplementation(NOT_FOUND);
  });

  it("opens in a browser that has no Map.groupBy", async () => {
    vi.spyOn(Map, "groupBy").mockImplementation(() => {
      throw new TypeError("Map.groupBy is not a function");
    });
    await open();
    expect(insightsHeading()).toBeVisible();
    expect(kpi("Merged PRs")).toHaveTextContent(/PRs\d+/);
  });

  it("keeps the demo page in place while the spend check runs again after a tab switch", async () => {
    const queries = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    window.history.replaceState(null, "", "/ui/lens/");
    render(
      <NuqsTestingAdapter>
        <QueryClientProvider client={queries}>
          <AuthProvider>
            <LensPage />
          </AuthProvider>
        </QueryClientProvider>
      </NuqsTestingAdapter>,
    );
    await screen.findByRole("button", { name: "Share" });
    const answers: ((reply: Response) => void)[] = [];
    insights.mockImplementation(() => new Promise<Response>((resolve) => answers.push(resolve)) as never);
    act(() => {
      focusManager.setFocused(false);
      focusManager.setFocused(true);
    });
    await waitFor(() => expect(answers).toHaveLength(1));
    expect(insightsHeading()).toBeVisible();
    await act(async () => answers[0](NOT_FOUND()));
    expect(insightsHeading()).toBeVisible();
    focusManager.setFocused(undefined);
  });

  it("restores a filtered view from its link and says which measures cannot be split", async () => {
    await open("?team=engineering&client=claude-code,codex");
    expect(screen.getByRole("combobox", { name: "Client: Claude Code, Codex" })).toBeVisible();
    expect(screen.getByRole("combobox", { name: "Team: Engineering" })).toBeVisible();
    expect(kpi("Merged PRs")).toHaveTextContent(/PRs\d+/);
    expect(kpi("Cost per PR")).toHaveTextContent(/PR\$\d+\.\d\d/);
    expect(screen.getByText("Not tracked by client: Post-release defects.")).toBeVisible();
    expect(kpi("AI spend")).not.toHaveTextContent("$18,122");
    expect(screen.queryByRole("button", { name: "Operations" })).not.toBeInTheDocument();
  });

  it("explains missing PRs the same way in both cards when a model is picked", async () => {
    await open("?model=gpt-6.2-sol");
    expect(screen.getByText(/^Not tracked by model: Merged PRs/)).toBeVisible();
    expect(screen.getByText(/Merged PRs are linked to a client, not to a model/)).toBeVisible();
    expect(screen.queryByText(/Only Engineering has linked/)).not.toBeInTheDocument();
    const engineering = screen.getByRole("row", { name: /Engineering/ });
    expect(within(engineering).queryByText("No PR data")).not.toBeInTheDocument();
  });

  it("writes a picked client to the URL and clears every filter at once", async () => {
    const user = userEvent.setup();
    const { url } = await open("?team=engineering");
    await user.click(screen.getByRole("combobox", { name: "Client" }));
    await user.click(await screen.findByRole("option", { name: "Codex" }));
    await waitFor(() => expect(url()).toBe("team=engineering&client=codex"));
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Clear" }));
    await waitFor(() => expect(url()).toBe(""));
    expect(kpi("AI spend")).toHaveTextContent("$18,122");
  });

  it("explains that GitHub Copilot is not measured and offers a way back", async () => {
    await open("?client=copilot");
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
    await open("?client=codex");
    fireEvent.click(screen.getByRole("button", { name: "Share" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledOnce());
    expect(new URL(writeText.mock.lastCall?.[0]).search).toBe("?client=codex&date_from=2026-12-01&date_to=2026-12-16");
  });
});
