import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  DailyActivityAggregatedResponse,
  DailyActivityEntity,
  DailyActivityRequest,
} from "@/components/UsagePage/dailyActivityApi";
import { EMPTY_DAILY_ACTIVITY_METADATA } from "@/components/UsagePage/dailyActivityApi";
import { all_admin_roles } from "@/utils/roles";
import { formatDate } from "@/components/networking";
import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import HomePage from "./HomePage";
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));

const auth = vi.hoisted(() => ({
  accessToken: "sk-test",
  userRole: "",
  userId: "u1",
  isAuthorized: true,
  isLoading: false,
  premiumUser: true,
  token: "test-token",
}));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => auth }));

const network = vi.hoisted(() => ({
  aggregated: vi.fn(),
}));
vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  dailyActivityAggregatedCall: (...args: unknown[]) => network.aggregated(...args),
  getProxyBaseUrl: () => "http://proxy.test",
}));

const dayResult = (date: string, model: string, tokens: number) => {
  const metrics = {
    spend: 1,
    prompt_tokens: tokens,
    completion_tokens: 0,
    total_tokens: tokens,
    api_requests: 1,
    successful_requests: 1,
    failed_requests: 0,
    cache_read_input_tokens: 0,
    cache_creation_input_tokens: 0,
  };
  return {
    date,
    metrics,
    breakdown: {
      models: { [model]: { metrics, metadata: {}, api_key_breakdown: {} } },
      model_groups: { [model]: { metrics, metadata: {}, api_key_breakdown: {} } },
      providers: {},
      api_keys: { [model]: { metrics, metadata: { key_alias: `Key ${model}` } } },
      entities: {},
      mcp_servers: {},
    },
  };
};

const recentDate = (daysAgo: number) => new Date(Date.now() - daysAgo * 86_400_000).toISOString().slice(0, 10);
const earlierDay = recentDate(2);
const laterDay = recentDate(1);

const activity: DailyActivityAggregatedResponse = {
  results: [
    dayResult(earlierDay, "gpt-6.1-sol", 900),
    dayResult(laterDay, "claude-haiku-5-5", 100),
  ] as unknown as DailyActivityAggregatedResponse["results"],
  metadata: {
    ...EMPTY_DAILY_ACTIVITY_METADATA,
    total_spend: 501.74,
    total_api_requests: 5118,
    total_successful_requests: 5075,
    total_failed_requests: 43,
    total_tokens: 98_600_000,
  },
};

const renderHome = (searchParams?: string) => {
  const onUrlUpdate = vi.fn();
  const rendered = renderWithProviders(<HomePage />, { searchParams, onUrlUpdate });
  return { ...rendered, onUrlUpdate };
};

const respondToFilters = () => {
  network.aggregated.mockImplementation(async (_entity: DailyActivityEntity, request: DailyActivityRequest) => {
    const results = activity.results.filter((day) => {
      const model = Object.keys(day.breakdown?.models ?? {})[0];
      const withinRequestedDates = day.date >= formatDate(request.startTime) && day.date <= formatDate(request.endTime);
      const matchesModel = !request.model || request.model === model;
      const matchesKey = !request.apiKey || request.apiKey === model;
      return withinRequestedDates && matchesModel && matchesKey;
    });
    return {
      results,
      metadata: {
        ...EMPTY_DAILY_ACTIVITY_METADATA,
        total_tokens: results.reduce((sum, day) => sum + day.metrics.total_tokens, 0),
        total_prompt_tokens: results.reduce((sum, day) => sum + day.metrics.prompt_tokens, 0),
        total_spend: results.reduce((sum, day) => sum + day.metrics.spend, 0),
      },
    };
  });
};

const keyFilter = () => within(screen.getByRole("group", { name: "Filter by key" }));

describe("HomePage", () => {
  beforeEach(() => {
    testQueryClient.clear();
    auth.userRole = all_admin_roles[0]!;
    network.aggregated.mockReset().mockResolvedValue(activity);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(() =>
        Promise.resolve(
          Response.json({
            value: [{ cotacaoVenda: 5.25, dataHoraCotacao: "2026-11-27 13:05:01.123456", tipoBoletim: "Fechamento" }],
          }),
        ),
      ),
    );
  });
  afterEach(() => vi.unstubAllGlobals());

  it("shows consumption, ranks models and keys by tokens, and converts costs to BRL", async () => {
    renderHome();
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
    expect(screen.getByText("5,118")).toBeInTheDocument();
    expect(screen.getByText("99.2%")).toBeInTheDocument();
    expect(screen.getByText("43 failed")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Show table for Tokens by model" }));
    await userEvent.click(screen.getByRole("button", { name: "Show table for Tokens by key" }));
    const tables = screen.getAllByRole("table");
    expect(within(tables[0]!).getAllByRole("row")[1]).toHaveTextContent("gpt-6.1-sol");
    expect(within(tables[1]!).getAllByRole("row")[1]).toHaveTextContent("Key gpt-6.1-sol");
    await userEvent.click(screen.getByRole("radio", { name: "BRL" }));
    await userEvent.click(screen.getByRole("radio", { name: "Manual" }));
    const rate = screen.getByLabelText("BRL per USD");
    expect(rate).toHaveAttribute("aria-invalid", "true");
    fireEvent.change(rate, { target: { value: "5,25" } });
    expect(rate).toHaveAttribute("aria-invalid", "false");
    expect(screen.getByText(/2,634\.135/)).toBeInTheDocument();
    expect(within(tables[0]!).getAllByText(/5\.25/)).toHaveLength(2);
    fireEvent.change(rate, { target: { value: "-1" } });
    expect(rate).toHaveAttribute("aria-invalid", "true");
  });

  it("filters the other charts by clicked key and model, and recalculates the selected day", async () => {
    respondToFilters();
    renderHome();
    await screen.findAllByText("1,000");
    const lineChart = screen.getByRole("heading", { name: "Daily tokens by key" }).closest("section")!;
    const firstLine = lineChart.querySelector("path.recharts-line-curve");
    expect(firstLine).not.toBeNull();
    fireEvent.click(firstLine!);
    expect(keyFilter().getByRole("button", { name: "Key gpt-6.1-sol" })).toBePressed();
    expect(network.aggregated).toHaveBeenLastCalledWith("user", expect.objectContaining({ apiKey: "gpt-6.1-sol" }));
    expect((await screen.findAllByText("900")).length).toBeGreaterThan(0);
    const modelChart = screen.getByRole("heading", { name: "Tokens by model" }).closest("section")!;
    const modelBar = modelChart.querySelector("path.recharts-rectangle");
    expect(modelBar).not.toBeNull();
    fireEvent.click(modelBar!);
    expect(await screen.findByRole("button", { name: "Remove filter: gpt-6.1-sol" })).toBeInTheDocument();
    expect(network.aggregated).toHaveBeenLastCalledWith(
      "user",
      expect.objectContaining({
        apiKey: "gpt-6.1-sol",
        model: "gpt-6.1-sol",
      }),
    );
    await screen.findByRole("heading", { name: "Tokens by model" });
    const dailyChart = screen.getByRole("heading", { name: "Daily activity" }).closest("section")!;
    const dailyBar = dailyChart.querySelector("path.recharts-rectangle");
    expect(dailyBar).not.toBeNull();
    fireEvent.click(dailyBar!);
    expect(screen.getByLabelText("Specific date (UTC)")).toHaveValue(earlierDay);
    expect(await screen.findByText("900 in · 0 out")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(await screen.findByText("1,000 in · 0 out")).toBeInTheDocument();
  });

  it("queries a specific UTC date outside the presets and keeps it in the URL", async () => {
    const date = "2025-02-17";
    network.aggregated.mockImplementation(async (_entity, request) =>
      formatDate(request.startTime) === date && formatDate(request.endTime) === date
        ? {
            results: [dayResult(date, "historical-model", 271)],
            metadata: {
              ...EMPTY_DAILY_ACTIVITY_METADATA,
              total_tokens: 271,
              total_prompt_tokens: 271,
              total_spend: 1,
              total_api_requests: 4,
              total_successful_requests: 3,
              total_failed_requests: 1,
            },
          }
        : activity,
    );
    const { onUrlUpdate } = renderHome("?homeDays=30");
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Specific date (UTC)"), { target: { value: date } });

    expect(await screen.findByText("75%")).toBeInTheDocument();
    expect(screen.getByText("1 failed")).toBeInTheDocument();
    expect(keyFilter().getByRole("button", { name: "Key historical-model" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Key gpt-6.1-sol/ })).not.toBeInTheDocument();
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.get("homeDate")).toBe(date));

    await userEvent.click(screen.getByRole("radio", { name: "7 days" }));
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
    expect(screen.getByLabelText("Specific date (UTC)")).toHaveValue("");
  });

  it("restores the date from a link and shows an empty state when it has no usage", async () => {
    network.aggregated.mockResolvedValue({
      results: [],
      metadata: EMPTY_DAILY_ACTIVITY_METADATA,
    });
    renderHome("?homeDate=2025-02-18");
    expect(await screen.findByText("No activity for these filters.")).toBeInTheDocument();
    expect(screen.getByLabelText("Specific date (UTC)")).toHaveValue("2025-02-18");
    expect(screen.getByText("Unavailable")).toBeInTheDocument();
    expect(screen.queryByRole("table", { name: "Tokens by model" })).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("radio", { name: "7 days" }));
    expect(screen.getByLabelText("Specific date (UTC)")).toHaveValue("");
  });

  it("ignores an invalid date in a shared link", async () => {
    renderHome("?homeDate=2025-02-30&homeDays=30");
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
    expect(screen.getByLabelText("Specific date (UTC)")).toHaveValue("");
    expect(screen.getByRole("radio", { name: "30 days" })).toBeChecked();
  });

  it("switches between keys with one click and restores overall totals with All keys", async () => {
    respondToFilters();
    renderHome();

    await screen.findByText("1,000 in · 0 out");
    await userEvent.click(keyFilter().getByRole("button", { name: "Key gpt-6.1-sol" }));
    expect(await screen.findByText("900 in · 0 out")).toBeInTheDocument();
    expect(keyFilter().getByRole("button", { name: "Key gpt-6.1-sol" })).toBePressed();

    await userEvent.click(keyFilter().getByRole("button", { name: "Key claude-haiku-5-5" }));
    expect(await screen.findByText("100 in · 0 out")).toBeInTheDocument();
    expect(keyFilter().getByRole("button", { name: "Key claude-haiku-5-5" })).toBePressed();

    await userEvent.click(keyFilter().getByRole("button", { name: "All keys" }));
    expect(await screen.findByText("1,000 in · 0 out")).toBeInTheDocument();
    expect(keyFilter().getByRole("button", { name: "All keys" })).toBePressed();
  });

  it("keeps both ranking tables hidden until expanded and shows every returned key", async () => {
    const results = Array.from({ length: 12 }, (_, index) =>
      dayResult(recentDate(index % 7), `model-${index}`, index + 1),
    );
    network.aggregated.mockResolvedValue({ ...activity, results });
    renderHome();
    await screen.findByRole("heading", { name: "Tokens by key" });
    expect(screen.queryByRole("table")).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Show table for Tokens by key" }));
    const keyTable = screen.getByRole("table", { name: "Tokens by key" });
    expect(within(keyTable).getAllByRole("row")).toHaveLength(13);
    expect(within(keyTable).getByRole("button", { name: /Key model-0/ })).toBeInTheDocument();
    expect(screen.queryByRole("table", { name: "Tokens by model" })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Show table for Tokens by model" }));
    await userEvent.click(screen.getByRole("button", { name: "Hide table for Tokens by key" }));
    expect(screen.queryByRole("table", { name: "Tokens by key" })).not.toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Tokens by model" })).toBeVisible();
  });

  it("loads and refreshes the automatic BCB quote, showing its source and publication date", async () => {
    renderHome();
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole("radio", { name: "BRL" }));
    expect(await screen.findByText(/2,634\.135/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Banco Central do Brasil/ })).toHaveAttribute(
      "href",
      expect.stringContaining("bcb.gov.br"),
    );
    expect(screen.getByText(/Published 11\/27\/26/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Refresh exchange rate" }));
    await waitFor(() => expect(fetch).toHaveBeenCalledTimes(2));
  });

  it("loads the selected period and keeps non-admin usage scoped to the signed-in user", async () => {
    auth.userRole = "Internal User";
    renderHome();
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
    expect(network.aggregated).toHaveBeenLastCalledWith("user", expect.objectContaining({ entityIds: ["u1"] }));
    await userEvent.click(screen.getByRole("radio", { name: "30 days" }));
    await screen.findByText("$501.74");
    const request = network.aggregated.mock.lastCall?.[1];
    const utcMidnight = (day: Date) => Date.parse(`${formatDate(day)}T00:00:00Z`);
    expect(utcMidnight(request.endTime) - utcMidnight(request.startTime)).toBe(29 * 86_400_000);
  });

  it("keeps the dated quote visible on refresh failure and allows manual conversion", async () => {
    renderHome();
    await screen.findByText("$501.74");
    await userEvent.click(screen.getByRole("radio", { name: "BRL" }));
    expect(await screen.findByText(/2,634\.135/)).toBeInTheDocument();
    vi.mocked(fetch).mockImplementation(() => Promise.resolve(new Response("Unavailable", { status: 503 })));
    await userEvent.click(screen.getByRole("button", { name: "Refresh exchange rate" }));
    expect(await screen.findByRole("alert", {}, { timeout: 5000 })).toHaveTextContent("Could not refresh");
    expect(screen.getByText(/2,634\.135/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("radio", { name: "Manual" }));
    fireEvent.change(screen.getByLabelText("BRL per USD"), { target: { value: "6" } });
    expect(screen.getByText(/3,010\.44/)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows a retry when loading fails", async () => {
    network.aggregated.mockRejectedValueOnce(new Error("boom"));
    renderHome();
    expect(await screen.findByRole("alert")).toHaveTextContent("Failed to load usage");
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
  });
});
