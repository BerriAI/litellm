import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NotificationsBellView } from "@/components/Navbar/NotificationsBell/NotificationsBell";
import { renderWithProviders, screen, testQueryClient, waitFor, within } from "../../../tests/test-utils";
import { WrappedBanner, WrappedHomeCard, WrappedProvider, type WrappedStatus } from "./Wrapped";
import type { WrappedSummary } from "./WrappedDialog";

const summary: WrappedSummary = {
  year: 2026,
  partial: false,
  total_requests: 825,
  total_tokens: 8200,
  total_spend: 120,
  cache_savings: 32,
  top_model: "custom-model",
  top_models: [{ name: "custom-model", requests: 825 }],
  models_used: 1,
  providers: [{ name: "custom-provider", percent: 100 }],
  top_agents: [{ name: "Support agent", requests: 425 }],
  top_clients: [],
  peak_day: { date: "2026-01-01", requests: 825 },
  busiest_weekday: "Thursday",
  monthly_requests: [825, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  daily_requests: [{ date: "2026-01-01", requests: 825 }],
  gateway_level: "single_model",
};

function proxy({
  role = "proxy_admin",
  version = "1.103.0",
  usage = summary as WrappedSummary | WrappedStatus | null,
  personal = { ...summary, top_model: "personal-model" },
} = {}) {
  const wrapped = vi.fn((scope: string | null) => Response.json(scope === "personal" ? personal : usage));
  const currentUser = vi.fn(() => Response.json({ user_id: "ada", user_email: "ada@example.com", user_role: role }));
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
    const url = new URL(input instanceof Request ? input.url : String(input), "http://localhost");
    if (url.pathname.endsWith("/.well-known/litellm-ui-config")) return Response.json({});
    if (url.pathname === "/management/v1/users/me") return currentUser();
    if (url.pathname === "/health/readiness/details")
      return Response.json({ db: "connected", litellm_version: version });
    if (url.pathname === "/get/latest_release_info") return Response.json(null);
    if (url.pathname === "/wrapped/summary" && url.searchParams.get("year") === "2026")
      return wrapped(url.searchParams.get("scope"));
    throw new Error(`Unexpected request: ${url}`);
  });
  return { wrapped, currentUser };
}

function dashboard() {
  return (
    <WrappedProvider accessToken="<API_KEY>">
      <NotificationsBellView currentVersion={undefined} latestRelease={undefined} />
      <WrappedHomeCard />
      <WrappedBanner />
    </WrappedProvider>
  );
}

const dialogName = "Your gateway’s 2026, wrapped.";
const announcementName = "See your 2026 Wrapped";
const homeCardName = "LiteLLM Wrapped";
const homeCardButton = async () =>
  within(await screen.findByRole("region", { name: homeCardName })).getByRole("button", { name: "Open Wrapped" });

describe("LiteLLM Wrapped", () => {
  beforeEach(() => {
    localStorage.clear();
    testQueryClient.clear();
    vi.setSystemTime(new Date("2026-12-03T00:00:00Z"));
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("announces a ready recap without opening it and keeps it read after opening and reloading", async () => {
    proxy();
    const user = userEvent.setup();
    const first = renderWithProviders(dashboard());
    const bell = await screen.findByRole("button", { name: "Notifications, 2 unread" });
    expect(screen.queryByRole("dialog", { name: dialogName })).not.toBeInTheDocument();
    await user.click(bell);
    const announcement = within(screen.getByRole("article", { name: announcementName }));
    expect(announcement.getByRole("button", { name: "Mark as read" })).toBeInTheDocument();
    await user.click(announcement.getByRole("button", { name: announcementName }));
    const dialog = await screen.findByRole("dialog", { name: dialogName });
    expect(within(dialog).getByRole("img", { name: "LiteLLM", exact: true })).toBeVisible();
    expect(within(dialog).getByText("Gateway 2026")).toBeInTheDocument();
    expect(within(dialog).getByText("Top model", { exact: true })).toBeVisible();
    expect(within(dialog).queryByText("Request growth")).not.toBeInTheDocument();
    expect(within(dialog).queryByText("Top AI tool")).not.toBeInTheDocument();
    expect(within(dialog).queryByText("Top clients by requests")).not.toBeInTheDocument();
    expect(within(dialog).queryByText("Total spend")).not.toBeInTheDocument();

    await user.click(within(dialog).getByRole("button", { name: "Spend", exact: true }));
    expect(within(dialog).getByText("$120")).toBeInTheDocument();
    expect(within(dialog).getByText("$32")).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("region", { name: announcementName })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Notifications, 1 unread" })).toBeInTheDocument();
    first.unmount();

    testQueryClient.clear();
    const second = renderWithProviders(dashboard());
    const reopen = await homeCardButton();
    expect(screen.queryByRole("dialog", { name: dialogName })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Notifications, 1 unread" }));
    const readAnnouncement = within(screen.getByRole("article", { name: announcementName }));
    expect(readAnnouncement.queryByRole("button", { name: "Mark as read" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Notifications, 1 unread" }));
    await user.click(reopen);
    const reopened = await screen.findByRole("dialog", { name: dialogName });
    expect(within(reopened).queryByText("Total spend")).not.toBeInTheDocument();
    second.unmount();

    testQueryClient.clear();
    proxy({ version: "1.104.0" });
    renderWithProviders(dashboard());
    await user.click(await screen.findByRole("button", { name: "Notifications, 2 unread" }));
    const newAnnouncement = within(screen.getByRole("article", { name: announcementName }));
    await user.click(newAnnouncement.getByRole("button", { name: "Mark as read" }));
    expect(screen.getByRole("button", { name: "Notifications, 1 unread" })).toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: dialogName })).not.toBeInTheDocument();
    await user.click(newAnnouncement.getByRole("button", { name: announcementName }));
    expect(await screen.findByText("Installed v1.104.0")).toBeInTheDocument();
  });

  it("opens the recap from the Usage banner and clears the bell's Wrapped unread state", async () => {
    proxy();
    const user = userEvent.setup();
    renderWithProviders(dashboard());

    const banner = await screen.findByRole("region", { name: announcementName });
    expect(within(banner).getByRole("heading", { name: announcementName })).toBeInTheDocument();
    await user.click(within(banner).getByRole("button", { name: "Open Wrapped" }));
    const dialog = await screen.findByRole("dialog", { name: dialogName });
    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("region", { name: announcementName })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Notifications, 1 unread" })).toBeInTheDocument();
    expect(await homeCardButton()).toBeEnabled();
  });

  it("dismisses the Usage banner without opening the recap and remembers it for that version", async () => {
    proxy();
    const user = userEvent.setup();
    const first = renderWithProviders(dashboard());

    const banner = await screen.findByRole("region", { name: announcementName });
    await user.click(within(banner).getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("region", { name: announcementName })).not.toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: dialogName })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Notifications, 1 unread" })).toBeInTheDocument();
    first.unmount();

    testQueryClient.clear();
    const second = renderWithProviders(dashboard());
    expect(await homeCardButton()).toBeEnabled();
    expect(screen.queryByRole("region", { name: announcementName })).not.toBeInTheDocument();
    second.unmount();

    testQueryClient.clear();
    proxy({ version: "1.104.0" });
    renderWithProviders(dashboard());
    expect(await screen.findByRole("region", { name: announcementName })).toBeInTheDocument();
  });

  it("does not request gateway-wide usage for an admin viewer", async () => {
    const { currentUser, wrapped } = proxy({ role: "proxy_admin_viewer" });
    const user = userEvent.setup();
    renderWithProviders(dashboard());

    await waitFor(() => expect(currentUser).toHaveBeenCalledOnce());
    const open = await homeCardButton();
    expect(wrapped).not.toHaveBeenCalled();
    await user.click(open);
    const dialog = within(await screen.findByRole("dialog", { name: "Your 2026, wrapped." }));
    expect(await dialog.findByText("personal-model")).toBeVisible();
    expect(dialog.queryByRole("group", { name: "Recap scope" })).not.toBeInTheDocument();
    expect(wrapped.mock.calls).toEqual([["personal"]]);
  });

  it("lets admins switch from an empty gateway recap to their own usage and back", async () => {
    const { wrapped } = proxy({ usage: null });
    const user = userEvent.setup();
    renderWithProviders(dashboard());

    await user.click(await homeCardButton());
    const gateway = within(await screen.findByRole("dialog", { name: dialogName }));
    expect(await gateway.findByText("No usage recorded for this year yet.")).toBeVisible();
    await user.click(gateway.getByRole("button", { name: "Personal", exact: true }));
    const personal = within(await screen.findByRole("dialog", { name: "Your 2026, wrapped." }));
    expect(await personal.findByText("personal-model")).toBeVisible();
    expect(personal.getByRole("article", { name: "My 2026" })).toBeVisible();
    await user.click(personal.getByRole("button", { name: "Gateway", exact: true }));
    expect(await screen.findByText("No usage recorded for this year yet.")).toBeVisible();
    expect(wrapped.mock.calls).toEqual([["gateway"], ["personal"]]);
  });

  it("requests the recap only after the admin opens Wrapped", async () => {
    const { wrapped } = proxy();
    const user = userEvent.setup();
    renderWithProviders(dashboard());

    const banner = await screen.findByRole("region", { name: announcementName });
    await user.click(await screen.findByRole("button", { name: "Notifications, 2 unread" }));
    expect(screen.getByRole("article", { name: announcementName })).toBeInTheDocument();
    expect(wrapped).not.toHaveBeenCalled();

    await user.click(within(banner).getByRole("button", { name: "Open Wrapped" }));
    expect(await screen.findByText("Gateway 2026")).toBeVisible();
    expect(wrapped).toHaveBeenCalledOnce();
  });

  it("tells the admin when the gateway has no usage", async () => {
    proxy({ usage: null });
    const user = userEvent.setup();
    renderWithProviders(dashboard());

    await user.click(await homeCardButton());
    const dialog = await screen.findByRole("dialog", { name: dialogName });
    expect(await within(dialog).findByText("No usage recorded for this year yet.")).toBeInTheDocument();
    expect(within(dialog).queryByRole("button", { name: "Download PNG" })).not.toBeInTheDocument();
  });

  it("shares tokens by default or spend when selected", async () => {
    proxy();
    const user = userEvent.setup();
    renderWithProviders(dashboard());

    await user.click(await homeCardButton());
    const dialog = within(await screen.findByRole("dialog", { name: dialogName }));
    expect(dialog.getByRole("button", { name: "Download PNG" })).toBeVisible();
    const linkedIn = dialog.getByRole("link", { name: "Share on LinkedIn" });
    const x = dialog.getByRole("link", { name: "Share on X" });
    const caption = "Our gateway’s 2026 LiteLLM Wrapped: 825 requests and 8.2K tokens. https://www.litellm.ai/";
    expect(dialog.getByRole("button", { name: "Tokens", pressed: true })).toBeVisible();
    expect(dialog.getByText("8.2K")).toBeVisible();
    expect(dialog.queryByText("$120")).not.toBeInTheDocument();
    expect(dialog.queryByRole("switch", { name: "Hide spend $" })).not.toBeInTheDocument();
    expect(linkedIn).toHaveAttribute("target", "_blank");
    expect(x).toHaveAttribute("target", "_blank");
    expect(new URL(linkedIn.getAttribute("href") ?? "").href).toBe(
      `https://www.linkedin.com/feed/?shareActive=true&text=${encodeURIComponent(caption)}`,
    );
    expect(new URL(x.getAttribute("href") ?? "").href).toBe(
      `https://x.com/intent/post?text=${encodeURIComponent(caption)}`,
    );

    await user.click(dialog.getByRole("button", { name: "Spend", exact: true }));
    const spendCaption = "Our gateway’s 2026 LiteLLM Wrapped: 825 requests and $120 in spend. https://www.litellm.ai/";
    expect(dialog.getByRole("button", { name: "Spend", pressed: true })).toBeVisible();
    expect(dialog.getByText("$120")).toBeVisible();
    expect(dialog.queryByText("8.2K")).not.toBeInTheDocument();
    expect(new URL(linkedIn.getAttribute("href") ?? "").searchParams.get("text")).toBe(spendCaption);
    expect(new URL(x.getAttribute("href") ?? "").searchParams.get("text")).toBe(spendCaption);

    await user.click(dialog.getByRole("button", { name: "Tokens", exact: true }));
    expect(dialog.getByText("8.2K")).toBeVisible();
    expect(new URL(x.getAttribute("href") ?? "").searchParams.get("text")).toBe(caption);
  });

  it("shows only the three selected insights with mapped and unknown providers", async () => {
    proxy({
      usage: {
        ...summary,
        models_used: 2,
        top_models: [
          { name: "custom-model", requests: 600 },
          { name: "second-model", requests: 225 },
        ],
        top_clients: [{ name: "curl", requests: 150 }],
        insights: {
          growth: { first_month: 1, last_month: 3, multiple: 2.5 },
          breakout_multiple: 8.4,
          longest_streak_days: 4,
          top_model_share: 0.727,
          top_ai_tool: { name: "Claude Code", requests: 100 },
        },
        providers: [
          { name: "openai", percent: 45 },
          { name: "anthropic", percent: 25 },
          { name: "bedrock", percent: 20 },
          { name: "custom-provider", percent: 10 },
        ],
      },
    });
    const user = userEvent.setup();
    renderWithProviders(dashboard());

    await user.click(await homeCardButton());
    const card = within(await screen.findByRole("article", { name: "Gateway 2026" }));
    expect(card.getByRole("img", { name: "openai logo" })).toBeVisible();
    expect(card.getByRole("img", { name: "anthropic logo" })).toBeVisible();
    expect(card.getByRole("img", { name: "bedrock logo" })).toBeVisible();
    expect(card.getByText("custom-provider 10%")).toBeVisible();
    expect(card.queryByRole("img", { name: "custom-provider logo" })).not.toBeInTheDocument();
    expect(card.getByRole("img", { name: "Requests by day" })).toBeVisible();
    for (const stat of ["2.5×", "Jan to Mar", "Claude Code", "100 requests", "21.1%"]) {
      expect(card.getByText(stat, { exact: true })).toBeVisible();
    }
    for (const stat of [
      "Models used",
      "Busiest weekday",
      "Breakout day",
      "Longest streak",
      "Top model share",
      "Top models by requests",
      "Top agents by requests",
      "Top clients by requests",
      "second-model",
      "Support agent",
      "curl",
    ]) {
      expect(card.queryByText(stat, { exact: true })).not.toBeInTheDocument();
    }
  });

  it("omits cache savings when there are none", async () => {
    proxy({ usage: { ...summary, cache_savings: 0 } });
    const user = userEvent.setup();
    renderWithProviders(dashboard());

    await user.click(await homeCardButton());
    const card = within(await screen.findByRole("article", { name: "Gateway 2026" }));
    expect(card.queryByText("Cache saved")).not.toBeInTheDocument();
  });

  it("tells the admin when the recap could not be built", async () => {
    proxy({ usage: { status: "partial" } });
    const user = userEvent.setup();
    renderWithProviders(dashboard());

    await user.click(await homeCardButton());
    expect(await screen.findByText("Recap unavailable")).toBeInTheDocument();
  });

  it("polls a preparing recap only while the dialog is open", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.setSystemTime(new Date("2026-12-03T00:00:00Z"));
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    const { wrapped } = proxy({ usage: { status: "preparing" } });
    renderWithProviders(dashboard());

    await user.click(await homeCardButton());
    const dialog = await screen.findByRole("dialog", { name: dialogName });
    expect(within(dialog).getByText("Preparing your recap")).toBeInTheDocument();
    await waitFor(() => expect(wrapped).toHaveBeenCalledOnce());
    await vi.advanceTimersByTimeAsync(5_000);
    await waitFor(() => expect(wrapped).toHaveBeenCalledTimes(2));

    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    await vi.advanceTimersByTimeAsync(60_000);
    expect(wrapped).toHaveBeenCalledTimes(2);

    wrapped.mockImplementation(() => Response.json(summary));
    await user.click(await homeCardButton());
    expect(await screen.findByText("Gateway 2026")).toBeVisible();
  });
});
