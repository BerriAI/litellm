import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, screen, testQueryClient, waitFor, within } from "../../../tests/test-utils";
import { WrappedButton, WrappedProvider, type WrappedStatus } from "./Wrapped";
import type { WrappedSummary } from "./WrappedDialog";

const summary: WrappedSummary = {
  year: 2026,
  partial: false,
  total_requests: 825,
  total_tokens: 8200,
  total_spend: 120,
  cache_savings: 32,
  top_model: "custom-model",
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
} = {}) {
  const wrapped = vi.fn(() => Response.json(usage));
  const currentUser = vi.fn(() => Response.json({ user_id: "ada", user_email: "ada@example.com", user_role: role }));
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
    const url = new URL(input instanceof Request ? input.url : String(input), "http://localhost");
    if (url.pathname.endsWith("/.well-known/litellm-ui-config")) return Response.json({});
    if (url.pathname === "/management/v1/users/me") return currentUser();
    if (url.pathname === "/health/readiness/details")
      return Response.json({ db: "connected", litellm_version: version });
    if (url.pathname === "/get/latest_release_info") return Response.json(null);
    if (url.pathname === "/wrapped/summary" && url.searchParams.get("year") === "2026") return wrapped();
    throw new Error(`Unexpected request: ${url}`);
  });
  return { wrapped, currentUser };
}

function dashboard() {
  return (
    <WrappedProvider accessToken="<API_KEY>">
      <WrappedButton />
    </WrappedProvider>
  );
}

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

  it("opens once per installed version and reopens from the dashboard with spend hidden", async () => {
    proxy();
    const user = userEvent.setup();
    const first = renderWithProviders(dashboard());
    const dialog = await screen.findByRole("dialog", { name: "Your gateway’s 2026, wrapped." });
    expect(within(dialog).getByText("My 2026")).toBeInTheDocument();
    expect(within(dialog).getByText("@ada")).toBeInTheDocument();
    expect(within(dialog).getByText("custom-model")).toBeInTheDocument();
    expect(within(dialog).getByText("Top agents by requests")).toBeInTheDocument();
    expect(within(dialog).getByText("Support agent")).toHaveTextContent("Support agent");
    expect(within(dialog).getByText("425")).toBeInTheDocument();
    expect(within(dialog).queryByText("Top clients by requests")).not.toBeInTheDocument();
    expect(within(dialog).queryByText("Total spend")).not.toBeInTheDocument();

    await user.click(within(dialog).getByRole("switch", { name: "Hide spend $" }));
    expect(within(dialog).getByText("$120")).toBeInTheDocument();
    expect(within(dialog).getByText("$32")).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    first.unmount();

    const second = renderWithProviders(dashboard());
    const reopen = await screen.findByRole("button", { name: "LiteLLM Wrapped" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await user.click(reopen);
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    second.unmount();

    testQueryClient.clear();
    proxy({ version: "1.104.0" });
    renderWithProviders(dashboard());
    expect(await screen.findByText("Installed v1.104.0")).toBeInTheDocument();
  });

  it("does not request gateway-wide usage for an admin viewer", async () => {
    const { currentUser, wrapped } = proxy({ role: "proxy_admin_viewer" });
    renderWithProviders(dashboard());

    await waitFor(() => expect(currentUser).toHaveBeenCalledOnce());
    expect(screen.queryByRole("button", { name: "LiteLLM Wrapped" })).not.toBeInTheDocument();
    expect(wrapped).not.toHaveBeenCalled();
  });

  it("does not show a recap when the gateway has no usage", async () => {
    const { wrapped } = proxy({ usage: null });
    renderWithProviders(dashboard());

    await waitFor(() => expect(wrapped).toHaveBeenCalledOnce());
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "LiteLLM Wrapped" })).not.toBeInTheDocument();
  });

  it("shows a disabled preparing button and opens the recap after a refresh finds it ready", async () => {
    const { wrapped } = proxy({ usage: { status: "preparing" } });
    const first = renderWithProviders(dashboard());

    expect(await screen.findByRole("button", { name: "Preparing your recap" })).toBeDisabled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    first.unmount();
    wrapped.mockImplementation(() => Response.json(summary));
    renderWithProviders(dashboard());

    expect(await screen.findByRole("dialog", { name: "Your gateway’s 2026, wrapped." })).toBeInTheDocument();
  });
});
