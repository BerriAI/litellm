import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import GuardrailsMonitor from "./page";
import type { GuardrailUsageDetail } from "@/app/(dashboard)/hooks/guardrails/useGuardrailsUsage";
import { chooseSelectOption, renderWithProviders, testQueryClient } from "../../../../tests/test-utils";

const { useAuthorizedMock } = vi.hoisted(() => ({ useAuthorizedMock: vi.fn() }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: useAuthorizedMock,
}));

const fetchMock = vi.fn();

const requestUrl = (input: RequestInfo | URL) => (input instanceof Request ? input.url : String(input));

const requestedUrls = () => fetchMock.mock.calls.map(([input]) => requestUrl(input));

const emptyOverview = {
  rows: [],
  chart: [],
  totalRequests: 0,
  totalBlocked: 0,
  passRate: 100,
  totalUsageUnits: {},
  totalCost: null,
  totalUntrackedUsageUnits: {},
};

const jsonResponse = (body: unknown) =>
  new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });

const renderAs = (userRole: string) => {
  useAuthorizedMock.mockReturnValue({ accessToken: "sk-test", userId: "u1", userRole });
  return renderWithProviders(<GuardrailsMonitor />);
};

// `/guardrails/usage/*` aggregates across tenants and is listed in
// admin_viewer_routes, so it is proxy-admin-only. Nothing on this page works
// for a non-admin, hence the whole page is gated rather than a section of it.
describe("Guardrails Monitor page access by role", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    fetchMock.mockImplementation(async (input: RequestInfo | URL) =>
      jsonResponse(requestUrl(input).includes("/guardrails/usage/overview") ? emptyOverview : []),
    );
    vi.stubGlobal("fetch", fetchMock);
  });

  it("fetches the guardrails usage overview for an admin", async () => {
    renderAs("Admin");

    await waitFor(() => expect(requestedUrls().some((url) => url.includes("/guardrails/usage/overview"))).toBe(true));
  });

  it.each(["Internal User", "Internal Viewer", "Org Admin", "Unknown Role"])(
    "renders the admin-only notice and fires no usage request for %s",
    async (userRole) => {
      renderAs(userRole);

      expect(await screen.findByText("Guardrails Monitor is only available to admin users.")).toBeInTheDocument();
      await waitFor(() => expect(requestedUrls().filter((url) => url.includes("/guardrails/usage"))).toEqual([]));
    },
  );
});

const GUARDRAIL_ID = "content-filter";
const TOTAL_RUNS = 120;

const guardrailDetail: GuardrailUsageDetail = {
  guardrail_id: GUARDRAIL_ID,
  guardrail_name: GUARDRAIL_ID,
  description: null,
  status: "healthy",
  provider: "litellm",
  type: "content_filter",
  requestsEvaluated: TOTAL_RUNS,
  failRate: 2.5,
  avgScore: null,
  avgLatency: null,
  trend: "stable",
  time_series: [],
  usage_units: {},
  usage_units_daily: [],
  usage_units_by_team: {},
  usage_units_by_key: {},
  cost: null,
  cost_by_unit: {},
  cost_by_team: {},
  cost_by_key: {},
  untracked_usage_units: {},
  untracked_usage_units_by_team: {},
  untracked_usage_units_by_key: {},
};

const logsQueries = () =>
  requestedUrls()
    .filter((url) => url.includes("/guardrails/usage/logs"))
    .map((url) => Object.fromEntries(new URL(url, "http://dashboard.test").searchParams));

const runsPage = (query: Record<string, string>) => {
  const page = Number(query.page);
  const pageSize = Number(query.page_size);
  const first = (page - 1) * pageSize + 1;
  const count = Math.max(0, Math.min(pageSize, TOTAL_RUNS - first + 1));
  return {
    logs: Array.from({ length: count }, (_, index) => ({
      id: `run-${first + index}`,
      timestamp: "2026-12-15 10:00:00",
      action: "passed",
      score: null,
      latency_ms: null,
      model: null,
      input_snippet: `prompt ${first + index}`,
      output_snippet: null,
      reason: null,
    })),
    total: TOTAL_RUNS,
    page,
    page_size: pageSize,
  };
};

describe("Guardrails Monitor guardrail logs", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    useAuthorizedMock.mockReturnValue({ accessToken: "sk-test", userId: "u1", userRole: "Admin" });
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      const url = new URL(requestUrl(input), "http://dashboard.test");
      const query = Object.fromEntries(url.searchParams);
      if (url.pathname.endsWith("/guardrails/usage/logs")) return jsonResponse(runsPage(query));
      if (url.pathname.includes("/guardrails/usage/detail/")) return jsonResponse(guardrailDetail);
      return jsonResponse(emptyOverview);
    });
    vi.stubGlobal("fetch", fetchMock);
  });

  it("pages through every run in the date range from the Logs tab", async () => {
    const user = userEvent.setup();
    let releasePage2 = () => {};
    const page2Held = new Promise<void>((resolve) => {
      releasePage2 = () => resolve();
    });
    const respond = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (new URL(requestUrl(input), "http://dashboard.test").searchParams.get("page") === "2") await page2Held;
      return respond(input);
    });
    renderWithProviders(<GuardrailsMonitor />, { searchParams: `?guardrail=${GUARDRAIL_ID}` });

    await user.click(await screen.findByRole("tab", { name: "Logs" }));
    expect(await screen.findByText("prompt 1")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Go to next page" }));
    await waitFor(() => expect(logsQueries()).toContainEqual(expect.objectContaining({ page: "2", page_size: "50" })));
    expect(screen.getByText("prompt 1")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Go to next page" })).toBeDisabled();

    releasePage2();
    expect(await screen.findByText("prompt 51")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Go to next page" })).toBeEnabled();
    expect(screen.getByText("prompt 100")).toBeInTheDocument();
    expect(screen.queryByText("prompt 1")).not.toBeInTheDocument();
    expect(screen.queryByText("Sample:")).not.toBeInTheDocument();
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 2 of 3");

    await chooseSelectOption(user, screen.getByTestId("pagination-page-size"), "100");
    expect(await screen.findByText("prompt 1")).toBeInTheDocument();
    expect(screen.getByText("prompt 100")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 1 of 2");
    expect(logsQueries().at(-1)).toEqual(expect.objectContaining({ page: "1", page_size: "100" }));

    await chooseSelectOption(user, screen.getByTestId("pagination-page-size"), "10");
    await waitFor(() => expect(screen.queryByText("prompt 11")).not.toBeInTheDocument());
    expect(screen.getByText("prompt 10")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 1 of 12");
    expect(logsQueries().at(-1)).toEqual(expect.objectContaining({ page: "1", page_size: "10" }));
  });

  it("keeps the pager on a page that fails to load so the user can page back", async () => {
    const user = userEvent.setup();
    const respond = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation(async (input: RequestInfo | URL) =>
      new URL(requestUrl(input), "http://dashboard.test").searchParams.get("page") === "2"
        ? new Response(JSON.stringify({ detail: "page 2 failed" }), { status: 500 })
        : respond(input),
    );
    renderWithProviders(<GuardrailsMonitor />, { searchParams: `?guardrail=${GUARDRAIL_ID}` });

    await user.click(await screen.findByRole("tab", { name: "Logs" }));
    expect(await screen.findByText("prompt 1")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Go to next page" }));
    await waitFor(() => expect(screen.queryByText("prompt 1")).not.toBeInTheDocument());
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 2 of 3");
    expect(screen.getByTestId("pagination-next")).toBeEnabled();

    await user.click(screen.getByTestId("pagination-prev"));
    expect(await screen.findByText("prompt 1")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 1 of 3");
  });

  it("keeps the latest total when a later page fails to load", async () => {
    const user = userEvent.setup();
    const respond = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      const url = new URL(requestUrl(input), "http://dashboard.test");
      const page = url.searchParams.get("page");
      if (!url.pathname.endsWith("/guardrails/usage/logs") || page === "1") return respond(input);
      if (page === "2") return jsonResponse({ ...runsPage(Object.fromEntries(url.searchParams)), total: 170 });
      return new Response(JSON.stringify({ detail: "page 3 failed" }), { status: 500 });
    });
    renderWithProviders(<GuardrailsMonitor />, { searchParams: `?guardrail=${GUARDRAIL_ID}` });

    await user.click(await screen.findByRole("tab", { name: "Logs" }));
    expect(await screen.findByText("prompt 1")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 1 of 3");

    await user.click(screen.getByRole("button", { name: "Go to next page" }));
    expect(await screen.findByText("prompt 51")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 2 of 4");

    await user.click(screen.getByRole("button", { name: "Go to next page" }));
    await waitFor(() => expect(screen.queryByText("prompt 51")).not.toBeInTheDocument());
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 3 of 4");
  });

  it("hides the pager when the first page of a new date range fails to load", async () => {
    const user = userEvent.setup();
    const respond = fetchMock.getMockImplementation()!;
    let firstRangeStart: string | null = null;
    let failedRangeRequests = 0;
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      const url = new URL(requestUrl(input), "http://dashboard.test");
      if (!url.pathname.endsWith("/guardrails/usage/logs")) return respond(input);
      const start = url.searchParams.get("start_date");
      firstRangeStart ??= start;
      if (start === firstRangeStart) return respond(input);
      failedRangeRequests += 1;
      return new Response(JSON.stringify({ detail: "range failed" }), { status: 500 });
    });
    renderWithProviders(<GuardrailsMonitor />, { searchParams: `?guardrail=${GUARDRAIL_ID}` });

    await user.click(await screen.findByRole("tab", { name: "Logs" }));
    expect(await screen.findByText("prompt 1")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 1 of 3");

    await user.click(screen.getByRole("button", { name: /\d{4} - \d/ }));
    await user.click(screen.getByRole("button", { name: /Last 30 days/ }));
    await user.click(screen.getByRole("button", { name: "Apply" }));

    await waitFor(() => expect(failedRangeRequests).toBeGreaterThan(0));
    await waitFor(() => expect(screen.queryByText("prompt 1")).not.toBeInTheDocument());
    expect(screen.queryByTestId("pagination-page")).not.toBeInTheDocument();
  });
});
