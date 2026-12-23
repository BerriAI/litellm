import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import React from "react";
import { I18nextProvider } from "react-i18next";
import i18n from "@/i18n/i18n";
import zh from "@/i18n/locales/zh-CN.json";
import { beforeAll, describe, expect, it, vi } from "vitest";
import {
  ActivityMetrics,
  CacheHitRateTooltip,
  formatKeyLabel,
  ModelSection,
  processActivityData,
  ResponseTimeTooltip,
} from "./activity_metrics";
import type { ChartTooltipProps } from "@/components/shared/charts";
import { Team } from "./key_team_helpers/key_list";
import { PROMPT_CACHE_HIT_RATE_FORMULA } from "./UsagePage/cacheMetrics";
import { DailyData, KeyMetricWithMetadata, ModelActivityData } from "./UsagePage/types";

beforeAll(() => {
  if (typeof window !== "undefined" && !window.ResizeObserver) {
    window.ResizeObserver = class ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    } as any;
  }
});

// Panel order is a contract; which element the label lands in is not, so compare document order.
const precedes = (firstLabel: string, secondLabel: string): boolean => {
  const first = screen.getAllByText(firstLabel)[0];
  const second = screen.getAllByText(secondLabel)[0];
  return Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING);
};

vi.mock("@/utils/dataUtils", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/utils/dataUtils")>();

  return {
    ...actual,
    formatNumberWithCommas: (value: number, decimals?: number) => value.toFixed(decimals || 0),
  };
});

vi.mock("@/utils/teamUtils", () => ({
  resolveTeamAliasFromTeamID: (teamID: string, teams: any[]) => {
    const team = teams.find((team) => team.team_id === teamID);
    return team ? team.team_alias : null;
  },
}));

const EMPTY_BREAKDOWN = {
  models: {},
  model_groups: {},
  mcp_servers: {},
  providers: {},
  api_keys: {},
  entities: {},
};

const EMPTY_SPEND_METRICS = {
  spend: 0,
  prompt_tokens: 0,
  completion_tokens: 0,
  total_tokens: 0,
  api_requests: 0,
  successful_requests: 0,
  failed_requests: 0,
  cache_read_input_tokens: 0,
  cache_creation_input_tokens: 0,
};

const MOCK_TEAMS: Team[] = [
  {
    team_id: "team1",
    team_alias: "Test Team 1",
    models: [],
    max_budget: null,
    budget_duration: null,
    tpm_limit: null,
    rpm_limit: null,
    organization_id: "org1",
    created_at: "2025-01-01",
    keys: [],
    members_with_roles: [],
    spend: 0,
  },
  {
    team_id: "team2",
    team_alias: "Test Team 2",
    models: [],
    max_budget: null,
    budget_duration: null,
    tpm_limit: null,
    rpm_limit: null,
    organization_id: "org2",
    created_at: "2025-01-01",
    keys: [],
    members_with_roles: [],
    spend: 0,
  },
];

const createMockDailyData = (
  date: string,
  metrics: typeof EMPTY_SPEND_METRICS,
  breakdown: typeof EMPTY_BREAKDOWN,
): DailyData => ({
  date,
  metrics,
  breakdown,
});

const createMockKeyMetricWithMetadata = (
  metadata: { key_alias: string | null; team_id: string | null; user_email?: string | null },
  metrics: typeof EMPTY_SPEND_METRICS = EMPTY_SPEND_METRICS,
): KeyMetricWithMetadata => ({
  metrics,
  metadata,
});

const createMockModelActivityData = (label: string, overrides: Partial<ModelActivityData> = {}): ModelActivityData => ({
  label,
  total_requests: 100,
  total_successful_requests: 95,
  total_failed_requests: 5,
  total_tokens: 50000,
  prompt_tokens: 30000,
  completion_tokens: 20000,
  total_spend: 100.5,
  total_cache_read_input_tokens: 1000,
  total_cache_creation_input_tokens: 500,
  top_models: [],
  daily_data: [
    {
      date: "2025-01-01",
      metrics: {
        prompt_tokens: 30000,
        completion_tokens: 20000,
        total_tokens: 50000,
        api_requests: 100,
        spend: 100.5,
        successful_requests: 95,
        failed_requests: 5,
        cache_read_input_tokens: 1000,
        cache_creation_input_tokens: 500,
      },
    },
  ],
  ...overrides,
});

const GPT_35_MODEL_DATA: ModelActivityData = {
  label: "GPT-3.5",
  total_requests: 50,
  total_successful_requests: 48,
  total_failed_requests: 2,
  total_tokens: 25000,
  prompt_tokens: 15000,
  completion_tokens: 10000,
  total_spend: 25.25,
  total_cache_read_input_tokens: 500,
  total_cache_creation_input_tokens: 250,
  top_models: [],
  daily_data: [
    {
      date: "2025-01-01",
      metrics: {
        prompt_tokens: 15000,
        completion_tokens: 10000,
        total_tokens: 25000,
        api_requests: 50,
        spend: 25.25,
        successful_requests: 48,
        failed_requests: 2,
        cache_read_input_tokens: 500,
        cache_creation_input_tokens: 250,
      },
    },
  ],
};

describe("ActivityMetrics", () => {
  const mockModelMetrics: Record<string, ModelActivityData> = {
    "gpt-4": createMockModelActivityData("GPT-4"),
  };

  it("should render", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    expect(screen.getByText("Overall Usage")).toBeInTheDocument();
  });

  it("updates chart legends when the dashboard language changes", async () => {
    const localized = i18n.cloneInstance({ forkResourceStore: true });
    localized.addResourceBundle("zh-CN", "translation", zh);
    render(
      <I18nextProvider i18n={localized}>
        <ActivityMetrics modelMetrics={mockModelMetrics} />
      </I18nextProvider>,
    );
    expect(screen.getAllByText("Prompt Tokens")[0]).toBeInTheDocument();
    await localized.changeLanguage("zh-CN");
    expect((await screen.findAllByText("提示词 Token"))[0]).toBeInTheDocument();
    expect(screen.queryByText("Prompt Tokens")).not.toBeInTheDocument();
    await localized.changeLanguage("en");
    expect((await screen.findAllByText("Prompt Tokens"))[0]).toBeInTheDocument();
  });

  it("should display prompt caching metrics when hidePromptCachingMetrics is false", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} hidePromptCachingMetrics={false} />);
    expect(screen.getByText("Prompt Caching Metrics")).toBeInTheDocument();
  });

  it("should hide prompt caching metrics when hidePromptCachingMetrics is true", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} hidePromptCachingMetrics={true} />);
    expect(screen.queryByText("Prompt Caching Metrics")).not.toBeInTheDocument();
  });

  it("should display overall usage summary metrics", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    const totalRequestsElements = screen.getAllByText("Total Requests");
    expect(totalRequestsElements.length).toBeGreaterThan(0);
    const totalSuccessfulElements = screen.getAllByText("Total Successful Requests");
    expect(totalSuccessfulElements.length).toBeGreaterThan(0);
    const totalTokensElements = screen.getAllByText("Total Tokens");
    expect(totalTokensElements.length).toBeGreaterThan(0);
    const totalSpendElements = screen.getAllByText("Total Spend");
    expect(totalSpendElements.length).toBeGreaterThan(0);
  });

  it("should display aggregated totals across all models", () => {
    const multipleModels: Record<string, ModelActivityData> = {
      "gpt-4": {
        ...mockModelMetrics["gpt-4"],
        total_requests: 100,
        total_spend: 100.5,
      },
      "gpt-3.5": GPT_35_MODEL_DATA,
    };

    render(<ActivityMetrics modelMetrics={multipleModels} />);
    const totalRequestsElements = screen.getAllByText("150");
    expect(totalRequestsElements.length).toBeGreaterThan(0);
    const totalSuccessfulElements = screen.getAllByText("143");
    expect(totalSuccessfulElements.length).toBeGreaterThan(0);
  });

  it("should display model sections sorted by spend", () => {
    const multipleModels: Record<string, ModelActivityData> = {
      "gpt-3.5": GPT_35_MODEL_DATA,
      "gpt-4": {
        ...mockModelMetrics["gpt-4"],
        total_spend: 100.5,
      },
    };

    render(<ActivityMetrics modelMetrics={multipleModels} />);
    expect(precedes("GPT-4", "GPT-3.5")).toBe(true);
  });

  it("should display model summary cards with correct values", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    const requestElements = screen.getAllByText("100");
    expect(requestElements.length).toBeGreaterThan(0);
    const successfulElements = screen.getAllByText("95");
    expect(successfulElements.length).toBeGreaterThan(0);
    const tokenElements = screen.getAllByText("50,000");
    expect(tokenElements.length).toBeGreaterThan(0);
  });

  it("only fetches top keys for sections that have been expanded", async () => {
    const fetchTopApiKeys = vi.fn().mockResolvedValue({
      api_keys: [
        {
          api_key: "key-123",
          metrics: { ...EMPTY_SPEND_METRICS, spend: 50.25, api_requests: 25, total_tokens: 12500 },
          metadata: { key_alias: "Test Key", team_id: "team1" },
        },
      ],
    });
    render(
      <ActivityMetrics
        modelMetrics={{
          "gpt-4": { ...mockModelMetrics["gpt-4"], total_spend: 100 },
          "gpt-3.5": { ...GPT_35_MODEL_DATA, total_spend: 10 },
        }}
        fetchTopApiKeys={fetchTopApiKeys}
      />,
    );

    expect(await screen.findAllByText("Test Key")).toHaveLength(1);
    expect(fetchTopApiKeys).toHaveBeenCalledTimes(1);
    expect(fetchTopApiKeys).toHaveBeenCalledWith("gpt-4");

    fireEvent.click(screen.getAllByText("GPT-3.5")[0]);

    await waitFor(() => expect(fetchTopApiKeys).toHaveBeenCalledWith("gpt-3.5"));
    expect(await screen.findAllByText("Test Key")).toHaveLength(2);
    expect(fetchTopApiKeys).toHaveBeenCalledTimes(2);
  });

  it("renders the keys the model_top_keys route returns", async () => {
    const fetchTopApiKeys = vi.fn().mockResolvedValue({
      api_keys: [
        {
          api_key: "key-123",
          metrics: { ...EMPTY_SPEND_METRICS, spend: 50.25, api_requests: 25, total_tokens: 12500 },
          metadata: { key_alias: "Test Key", team_id: "team1", user_email: "owner@example.com" },
        },
        {
          api_key: "key-456",
          metrics: { ...EMPTY_SPEND_METRICS, spend: 40.25, api_requests: 20, total_tokens: 10000 },
          metadata: { key_alias: "Owner Alias", team_id: null, user_id: "Owner Alias" },
        },
        {
          api_key: "key-7890123456",
          metrics: { ...EMPTY_SPEND_METRICS, spend: 30, api_requests: 10, total_tokens: 5000 },
          metadata: { key_alias: null, team_id: null, user_id: "owner-id-3" },
        },
      ],
    });
    render(<ActivityMetrics modelMetrics={mockModelMetrics} fetchTopApiKeys={fetchTopApiKeys} />);

    expect(await screen.findByText("Top Virtual Keys by Spend")).toBeInTheDocument();
    expect(await screen.findByText("Test Key")).toBeInTheDocument();
    expect(screen.getByText(/Team: team1/)).toBeInTheDocument();
    expect(screen.getByText("User: owner@example.com")).toBeInTheDocument();
    expect(screen.getByText("Owner Alias")).toBeInTheDocument();
    expect(screen.queryByText("User: Owner Alias")).not.toBeInTheDocument();
    expect(screen.getByText(/key-789012/)).toBeInTheDocument();
    expect(screen.getByText("User: owner-id-3")).toBeInTheDocument();
    expect(fetchTopApiKeys).toHaveBeenCalledTimes(1);
  });

  it("refetches and shows loading again when the fetcher identity changes on an expanded model", async () => {
    const firstFetch = vi.fn().mockResolvedValue({
      api_keys: [
        {
          api_key: "key-old",
          metrics: { ...EMPTY_SPEND_METRICS, spend: 10, api_requests: 5, total_tokens: 100 },
          metadata: { key_alias: "Old Scope Key", team_id: null },
        },
      ],
    });
    const secondFetch = vi.fn().mockResolvedValue({
      api_keys: [
        {
          api_key: "key-new",
          metrics: { ...EMPTY_SPEND_METRICS, spend: 20, api_requests: 7, total_tokens: 200 },
          metadata: { key_alias: "New Scope Key", team_id: null },
        },
      ],
    });
    const { rerender } = render(<ActivityMetrics modelMetrics={mockModelMetrics} fetchTopApiKeys={firstFetch} />);

    expect(await screen.findByText("Old Scope Key")).toBeInTheDocument();
    expect(firstFetch).toHaveBeenCalledWith("gpt-4");

    rerender(<ActivityMetrics modelMetrics={mockModelMetrics} fetchTopApiKeys={secondFetch} />);

    expect(screen.getByText("Loading top keys...")).toBeInTheDocument();
    expect(screen.queryByText("Old Scope Key")).not.toBeInTheDocument();
    expect(await screen.findByText("New Scope Key")).toBeInTheDocument();
    expect(secondFetch).toHaveBeenCalledWith("gpt-4");
  });

  it("shows an error with Retry when the top keys request fails and refetches on retry", async () => {
    const fetchTopApiKeys = vi
      .fn()
      .mockRejectedValueOnce(new Error("boom"))
      .mockResolvedValueOnce({
        api_keys: [
          {
            api_key: "key-retry",
            metrics: { ...EMPTY_SPEND_METRICS, spend: 5, api_requests: 1, total_tokens: 10 },
            metadata: { key_alias: "Retried Key", team_id: null },
          },
        ],
      });
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {});
    render(<ActivityMetrics modelMetrics={mockModelMetrics} fetchTopApiKeys={fetchTopApiKeys} />);

    expect(await screen.findByText(/Could not load top keys\./)).toBeInTheDocument();
    expect(screen.getByText("Top Virtual Keys by Spend")).toBeInTheDocument();
    expect(fetchTopApiKeys).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(screen.getByText("Loading top keys...")).toBeInTheDocument();
    expect(await screen.findByText("Retried Key")).toBeInTheDocument();
    expect(fetchTopApiKeys).toHaveBeenCalledTimes(2);
    expect(fetchTopApiKeys).toHaveBeenLastCalledWith("gpt-4");
    expect(screen.queryByText(/Could not load top keys\./)).not.toBeInTheDocument();
    consoleError.mockRestore();
  });

  it("hides the top keys section without a fetcher", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    expect(screen.queryByText("Top Virtual Keys by Spend")).not.toBeInTheDocument();
  });

  it("should display Model Usage when model has top_models", () => {
    const modelWithTopModels: Record<string, ModelActivityData> = {
      "gpt-4": {
        ...mockModelMetrics["gpt-4"],
        top_models: [
          {
            model: "gpt-4",
            spend: 100.5,
            requests: 100,
            successful_requests: 95,
            failed_requests: 5,
            tokens: 50000,
          },
        ],
      },
    };

    render(<ActivityMetrics modelMetrics={modelWithTopModels} />);
    expect(screen.getByText("Model Usage").closest('[data-slot="card-title"]')).toBeInTheDocument();
  });

  it("should display Spend per day in model section", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    expect(screen.getByText("Spend per day")).toBeInTheDocument();
  });

  it("should display Requests per day in model section", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    expect(screen.getByText("Requests per day")).toBeInTheDocument();
  });

  it("should display Success vs Failed Requests in model section", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    expect(screen.getByText("Success vs Failed Requests")).toBeInTheDocument();
  });

  it("should sort empty string model key last in collapse order", () => {
    const modelsWithEmptyKey: Record<string, ModelActivityData> = {
      "gpt-4": { ...mockModelMetrics["gpt-4"] },
      "": {
        ...createMockModelActivityData(""),
        label: "Unknown",
      },
    };

    render(<ActivityMetrics modelMetrics={modelsWithEmptyKey} />);
    expect(precedes("GPT-4", "Unknown")).toBe(true);
  });

  // A model section owns view-mode state, so collapsing one must not throw its subtree away.
  it("keeps a model section mounted once it has been expanded", () => {
    const multipleModels: Record<string, ModelActivityData> = {
      "gpt-3.5": GPT_35_MODEL_DATA,
      "gpt-4": { ...mockModelMetrics["gpt-4"], total_spend: 100.5 },
    };

    render(<ActivityMetrics modelMetrics={multipleModels} />);

    const sectionsMounted = () => screen.getAllByText("Spend per day").length;
    expect(sectionsMounted()).toBe(1);

    fireEvent.click(screen.getAllByText("GPT-3.5")[0]);
    expect(sectionsMounted()).toBe(2);

    fireEvent.click(screen.getAllByText("GPT-3.5")[0]);
    expect(sectionsMounted()).toBe(2);
  });

  it("should display average tokens per successful request", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    const avgTokensElements = screen.getAllByText(/avg per successful request/);
    expect(avgTokensElements.length).toBeGreaterThan(0);
    expect(avgTokensElements.some((el) => el.textContent?.includes("526"))).toBe(true);
  });

  it("should display average spend per successful request", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    const avgSpendElements = screen.getAllByText(/per successful request/);
    expect(avgSpendElements.length).toBeGreaterThan(0);
    expect(avgSpendElements.some((el) => el.textContent?.includes("1.058"))).toBe(true);
  });

  it("should handle zero successful requests without division error", () => {
    const modelWithZeroRequests: Record<string, ModelActivityData> = {
      "gpt-4": {
        ...mockModelMetrics["gpt-4"],
        total_successful_requests: 0,
        total_tokens: 0,
        total_spend: 0,
      },
    };

    render(<ActivityMetrics modelMetrics={modelWithZeroRequests} />);
    const zeroElements = screen.getAllByText("0");
    expect(zeroElements.length).toBeGreaterThan(0);
  });

  it("should display prompt caching token counts when visible", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} hidePromptCachingMetrics={false} />);
    expect(screen.getByText(/Cache Read:.*tokens/)).toBeInTheDocument();
    expect(screen.getByText(/Cache Creation:.*tokens/)).toBeInTheDocument();
  });

  it("should display charts for tokens over time", () => {
    const { container } = render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    expect(screen.getByText("Total Tokens Over Time")).toBeInTheDocument();
    expect(container.querySelectorAll(".recharts-area").length).toBeGreaterThan(0);
  });

  it("should display charts for requests over time", () => {
    render(<ActivityMetrics modelMetrics={mockModelMetrics} />);
    expect(screen.getByText("Total Requests Over Time")).toBeInTheDocument();
  });

  it("should handle empty model metrics", () => {
    render(<ActivityMetrics modelMetrics={{}} />);
    expect(screen.getByText("Overall Usage")).toBeInTheDocument();
  });

  it("should display model label or fallback to Unknown Item", () => {
    const modelWithEmptyLabel: Record<string, ModelActivityData> = {
      "": {
        ...mockModelMetrics["gpt-4"],
        label: "",
      },
    };

    render(<ActivityMetrics modelMetrics={modelWithEmptyLabel} />);
    expect(screen.getByText("Unknown Item")).toBeInTheDocument();
  });
});

describe("ActivityMetrics charts", () => {
  const twoDayModelMetrics: Record<string, ModelActivityData> = {
    "gpt-4": createMockModelActivityData("GPT-4", {
      daily_data: [
        {
          date: "2025-01-01",
          metrics: {
            prompt_tokens: 30000,
            completion_tokens: 20000,
            total_tokens: 50000,
            api_requests: 100,
            spend: 100.5,
            successful_requests: 95,
            failed_requests: 5,
            cache_read_input_tokens: 1000,
            cache_creation_input_tokens: 500,
          },
        },
        {
          date: "2025-01-02",
          metrics: {
            prompt_tokens: 15000,
            completion_tokens: 10000,
            total_tokens: 25000,
            api_requests: 50,
            spend: 25.25,
            successful_requests: 48,
            failed_requests: 2,
            cache_read_input_tokens: 500,
            cache_creation_input_tokens: 250,
          },
        },
      ],
    }),
  };

  const chartsOf = (container: HTMLElement) => Array.from(container.querySelectorAll('[data-slot="chart"]'));

  const areaStrokes = (chart: Element) =>
    Array.from(chart.querySelectorAll("path.recharts-area-curve")).map((path) => path.getAttribute("stroke"));

  const barFills = (chart: Element) =>
    Array.from(
      new Set(Array.from(chart.querySelectorAll("path.recharts-rectangle")).map((path) => path.getAttribute("fill"))),
    );

  const tickTexts = (chart: Element) =>
    Array.from(chart.querySelectorAll("text.recharts-cartesian-axis-tick-value")).map((tick) => tick.textContent ?? "");

  const chartTitled = (title: string): Element => {
    for (const titleElement of screen.getAllByText(title)) {
      let node = titleElement.parentElement;
      while (node) {
        const charts = node.querySelectorAll('[data-slot="chart"]');
        if (charts.length === 1) return charts[0];
        if (charts.length > 1) break;
        node = node.parentElement;
      }
    }
    throw new Error(`No chart card titled "${title}"`);
  };

  it("renders all seven chart sites as real recharts charts indexed by date", () => {
    const { container } = render(<ActivityMetrics modelMetrics={twoDayModelMetrics} />);

    expect(chartsOf(container)).toHaveLength(7);
    expect(container.querySelectorAll(".recharts-bar")).toHaveLength(2);
    expect(container.querySelectorAll(".recharts-area")).toHaveLength(12);
    expect(screen.getAllByText("2025-01-01").length).toBeGreaterThanOrEqual(7);
    expect(screen.getAllByText("2025-01-02").length).toBeGreaterThanOrEqual(7);
  });

  it("shows the No data placeholder on both global charts when there is no usage data", () => {
    const { container } = render(<ActivityMetrics modelMetrics={{}} />);

    expect(screen.getAllByText("No data")).toHaveLength(2);
    expect(chartsOf(container)).toHaveLength(0);
  });

  it("drops only the prompt caching chart when hidePromptCachingMetrics is true", () => {
    const { container } = render(<ActivityMetrics modelMetrics={twoDayModelMetrics} hidePromptCachingMetrics={true} />);

    expect(chartsOf(container)).toHaveLength(6);
    expect(container.querySelectorAll(".recharts-area")).toHaveLength(10);
  });

  it("maps the configured colors onto every series", () => {
    render(<ActivityMetrics modelMetrics={twoDayModelMetrics} />);

    expect(areaStrokes(chartTitled("Total Tokens Over Time"))).toEqual([
      "var(--color-blue-500, #3b82f6)",
      "var(--color-cyan-500, #06b6d4)",
      "var(--color-indigo-500, #6366f1)",
    ]);
    expect(areaStrokes(chartTitled("Total Requests Over Time"))).toEqual([
      "var(--color-emerald-500, #10b981)",
      "var(--color-red-500, #ef4444)",
    ]);
    expect(barFills(chartTitled("Spend per day"))).toEqual(["#2b3fd6"]);
    expect(areaStrokes(chartTitled("Total Tokens"))).toEqual([
      "var(--color-blue-500, #3b82f6)",
      "var(--color-cyan-500, #06b6d4)",
      "var(--color-indigo-500, #6366f1)",
    ]);
    expect(barFills(chartTitled("Requests per day"))).toEqual(["#2b3fd6"]);
    expect(areaStrokes(chartTitled("Success vs Failed Requests"))).toEqual([
      "var(--color-green-500, #22c55e)",
      "var(--color-red-500, #ef4444)",
    ]);
    expect(areaStrokes(chartTitled("Prompt Caching Metrics"))).toEqual([
      "var(--color-cyan-500, #06b6d4)",
      "var(--color-purple-500, #a855f7)",
    ]);
  });

  it("keys every chart from its panel header instead of a built-in chart legend", () => {
    const { container } = render(<ActivityMetrics modelMetrics={twoDayModelMetrics} />);

    expect(container.querySelectorAll(".recharts-legend-wrapper")).toHaveLength(0);
    expect(screen.queryByText("metrics.spend")).not.toBeInTheDocument();
    expect(screen.getByText("Spend")).toBeInTheDocument();
  });

  it("renders formatted header legends for each chart card", () => {
    render(<ActivityMetrics modelMetrics={twoDayModelMetrics} />);

    expect(screen.getAllByText("Spend").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Api Requests").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Successful Requests").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Cache Creation Input Tokens").length).toBeGreaterThan(0);
  });

  it("formats axis ticks as currency on the spend chart and compact numbers on token charts", () => {
    render(<ActivityMetrics modelMetrics={twoDayModelMetrics} />);

    const spendTicks = tickTexts(chartTitled("Spend per day"));
    expect(spendTicks.some((text) => text.startsWith("$"))).toBe(true);

    const tokenTicks = tickTexts(chartTitled("Total Tokens"));
    expect(tokenTicks.some((text) => text.endsWith("k"))).toBe(true);
    expect(tokenTicks.some((text) => text.startsWith("$"))).toBe(false);

    const requestTicks = tickTexts(chartTitled("Requests per day"));
    expect(requestTicks.some((text) => text.startsWith("$"))).toBe(false);
  });
});

describe("processActivityData", () => {
  const mockDailyActivity: { results: DailyData[] } = {
    results: [
      createMockDailyData(
        "2025-01-01",
        {
          spend: 100.5,
          prompt_tokens: 30000,
          completion_tokens: 20000,
          total_tokens: 50000,
          api_requests: 100,
          successful_requests: 95,
          failed_requests: 5,
          cache_read_input_tokens: 1000,
          cache_creation_input_tokens: 500,
        },
        {
          ...EMPTY_BREAKDOWN,
          api_keys: {
            key1: createMockKeyMetricWithMetadata(
              {
                key_alias: "test-key-1",
                team_id: "team1",
              },
              {
                spend: 50.25,
                prompt_tokens: 15000,
                completion_tokens: 10000,
                total_tokens: 25000,
                api_requests: 50,
                successful_requests: 47,
                failed_requests: 3,
                cache_read_input_tokens: 500,
                cache_creation_input_tokens: 250,
              },
            ),
          },
        },
      ),
    ],
  };

  it("should process data for models key without teams parameter", () => {
    const result = processActivityData(mockDailyActivity, "models");

    expect(result).toEqual({});
  });

  it("should process data for api_keys key with teams parameter", () => {
    const result = processActivityData(mockDailyActivity, "api_keys", MOCK_TEAMS);

    expect(result).toHaveProperty("key1");
    expect(result["key1"].label).toBe("test-key-1 (team: Test Team 1)");
    expect(result["key1"].total_requests).toBe(50);
    expect(result["key1"].total_spend).toBe(50.25);
  });

  it("should process data for api_keys key without teams parameter", () => {
    const result = processActivityData(mockDailyActivity, "api_keys");

    expect(result).toHaveProperty("key1");
    expect(result["key1"].label).toBe("test-key-1 (team_id: team1)");
  });

  it("retains the api key metadata so key activity can be searched by user", () => {
    const metadata = { key_alias: "test-key-1", team_id: "team1", user_id: "user-1", user_email: "user1@example.com" };
    const withUser: { results: DailyData[] } = {
      results: [
        createMockDailyData("2025-01-01", mockDailyActivity.results[0].metrics, {
          ...EMPTY_BREAKDOWN,
          api_keys: { key1: createMockKeyMetricWithMetadata(metadata, mockDailyActivity.results[0].metrics) },
        }),
      ],
    };

    const result = processActivityData(withUser, "api_keys", MOCK_TEAMS);

    expect(result["key1"].key_metadata).toEqual(metadata);
    expect(processActivityData(withUser, "models")["key1"]).toBeUndefined();
  });

  it("should process data for models key with data", () => {
    const dailyActivityWithModels: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-01",
          metrics: {
            spend: 100.5,
            prompt_tokens: 30000,
            completion_tokens: 20000,
            total_tokens: 50000,
            api_requests: 100,
            successful_requests: 95,
            failed_requests: 5,
            cache_read_input_tokens: 1000,
            cache_creation_input_tokens: 500,
          },
          breakdown: {
            models: {
              "gpt-4": {
                metrics: {
                  spend: 100.5,
                  prompt_tokens: 30000,
                  completion_tokens: 20000,
                  total_tokens: 50000,
                  api_requests: 100,
                  successful_requests: 95,
                  failed_requests: 5,
                  cache_read_input_tokens: 1000,
                  cache_creation_input_tokens: 500,
                },
                metadata: {},
                api_key_breakdown: {},
              },
            },
            model_groups: {},
            mcp_servers: {},
            providers: {},
            api_keys: {},
            entities: {},
          },
        },
      ],
    };

    const result = processActivityData(dailyActivityWithModels, "models");

    expect(result).toHaveProperty("gpt-4");
    expect(result["gpt-4"].label).toBe("gpt-4");
    expect(result["gpt-4"].total_requests).toBe(100);
    expect(result["gpt-4"].total_spend).toBe(100.5);
  });

  it("should process model_groups data keyed by public model name including fallback entries", () => {
    const upstreamModelMetrics = {
      ...EMPTY_SPEND_METRICS,
      spend: 10,
      api_requests: 10,
      successful_requests: 10,
    };
    const dailyActivityWithModelGroups: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-01",
          metrics: upstreamModelMetrics,
          breakdown: {
            ...EMPTY_BREAKDOWN,
            models: {
              "gpt-5.2": {
                metrics: upstreamModelMetrics,
                metadata: {},
                api_key_breakdown: {},
              },
            },
            model_groups: {
              "gpt-5.2-eu": {
                metrics: { ...EMPTY_SPEND_METRICS, spend: 7, api_requests: 7, successful_requests: 7 },
                metadata: {},
                api_key_breakdown: {
                  "key-1": {
                    metrics: { ...EMPTY_SPEND_METRICS, spend: 7, api_requests: 7, total_tokens: 700 },
                    metadata: { key_alias: "eu-key", team_id: "team1" },
                  },
                },
              },
              "gpt-5.2": {
                metrics: { ...EMPTY_SPEND_METRICS, spend: 3, api_requests: 3, successful_requests: 3 },
                metadata: {},
                api_key_breakdown: {},
              },
            },
          },
        },
      ],
    };

    const result = processActivityData(dailyActivityWithModelGroups, "model_groups");

    expect(Object.keys(result).sort()).toEqual(["gpt-5.2", "gpt-5.2-eu"]);
    expect(result["gpt-5.2-eu"].label).toBe("gpt-5.2-eu");
    expect(result["gpt-5.2-eu"].total_spend).toBe(7);
    expect(result["gpt-5.2"].total_spend).toBe(3);
    expect(result["gpt-5.2"].total_requests).toBe(3);
  });

  it("should process data for mcp_servers key", () => {
    const dailyActivityWithMCP: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-01",
          metrics: {
            spend: 50.0,
            prompt_tokens: 15000,
            completion_tokens: 10000,
            total_tokens: 25000,
            api_requests: 50,
            successful_requests: 48,
            failed_requests: 2,
            cache_read_input_tokens: 500,
            cache_creation_input_tokens: 250,
          },
          breakdown: {
            models: {},
            model_groups: {},
            mcp_servers: {
              "server-1": {
                metrics: {
                  spend: 50.0,
                  prompt_tokens: 15000,
                  completion_tokens: 10000,
                  total_tokens: 25000,
                  api_requests: 50,
                  successful_requests: 48,
                  failed_requests: 2,
                  cache_read_input_tokens: 500,
                  cache_creation_input_tokens: 250,
                },
                metadata: {},
                api_key_breakdown: {},
              },
            },
            providers: {},
            api_keys: {},
            entities: {},
          },
        },
      ],
    };

    const result = processActivityData(dailyActivityWithMCP, "mcp_servers");

    expect(result).toHaveProperty("server-1");
    expect(result["server-1"].label).toBe("server-1");
    expect(result["server-1"].total_requests).toBe(50);
  });

  it("should aggregate metrics across multiple days", () => {
    const multiDayActivity: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-01",
          metrics: {
            spend: 50.0,
            prompt_tokens: 15000,
            completion_tokens: 10000,
            total_tokens: 25000,
            api_requests: 50,
            successful_requests: 48,
            failed_requests: 2,
            cache_read_input_tokens: 500,
            cache_creation_input_tokens: 250,
          },
          breakdown: {
            models: {
              "gpt-4": {
                metrics: {
                  spend: 50.0,
                  prompt_tokens: 15000,
                  completion_tokens: 10000,
                  total_tokens: 25000,
                  api_requests: 50,
                  successful_requests: 48,
                  failed_requests: 2,
                  cache_read_input_tokens: 500,
                  cache_creation_input_tokens: 250,
                },
                metadata: {},
                api_key_breakdown: {},
              },
            },
            model_groups: {},
            mcp_servers: {},
            providers: {},
            api_keys: {},
            entities: {},
          },
        },
        {
          date: "2025-01-02",
          metrics: {
            spend: 50.5,
            prompt_tokens: 15000,
            completion_tokens: 10000,
            total_tokens: 25000,
            api_requests: 50,
            successful_requests: 47,
            failed_requests: 3,
            cache_read_input_tokens: 500,
            cache_creation_input_tokens: 250,
          },
          breakdown: {
            models: {
              "gpt-4": {
                metrics: {
                  spend: 50.5,
                  prompt_tokens: 15000,
                  completion_tokens: 10000,
                  total_tokens: 25000,
                  api_requests: 50,
                  successful_requests: 47,
                  failed_requests: 3,
                  cache_read_input_tokens: 500,
                  cache_creation_input_tokens: 250,
                },
                metadata: {},
                api_key_breakdown: {},
              },
            },
            model_groups: {},
            mcp_servers: {},
            providers: {},
            api_keys: {},
            entities: {},
          },
        },
      ],
    };

    const result = processActivityData(multiDayActivity, "models");

    expect(result["gpt-4"].total_requests).toBe(100);
    expect(result["gpt-4"].total_spend).toBe(100.5);
    expect(result["gpt-4"].total_successful_requests).toBe(95);
    expect(result["gpt-4"].total_failed_requests).toBe(5);
    expect(result["gpt-4"].daily_data).toHaveLength(2);
  });

  it("should sort daily data by date", () => {
    const unsortedDailyActivity: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-03",
          metrics: {
            spend: 50.0,
            prompt_tokens: 15000,
            completion_tokens: 10000,
            total_tokens: 25000,
            api_requests: 50,
            successful_requests: 48,
            failed_requests: 2,
            cache_read_input_tokens: 500,
            cache_creation_input_tokens: 250,
          },
          breakdown: {
            models: {
              "gpt-4": {
                metrics: {
                  spend: 50.0,
                  prompt_tokens: 15000,
                  completion_tokens: 10000,
                  total_tokens: 25000,
                  api_requests: 50,
                  successful_requests: 48,
                  failed_requests: 2,
                  cache_read_input_tokens: 500,
                  cache_creation_input_tokens: 250,
                },
                metadata: {},
                api_key_breakdown: {},
              },
            },
            model_groups: {},
            mcp_servers: {},
            providers: {},
            api_keys: {},
            entities: {},
          },
        },
        {
          date: "2025-01-01",
          metrics: {
            spend: 50.0,
            prompt_tokens: 15000,
            completion_tokens: 10000,
            total_tokens: 25000,
            api_requests: 50,
            successful_requests: 48,
            failed_requests: 2,
            cache_read_input_tokens: 500,
            cache_creation_input_tokens: 250,
          },
          breakdown: {
            models: {
              "gpt-4": {
                metrics: {
                  spend: 50.0,
                  prompt_tokens: 15000,
                  completion_tokens: 10000,
                  total_tokens: 25000,
                  api_requests: 50,
                  successful_requests: 48,
                  failed_requests: 2,
                  cache_read_input_tokens: 500,
                  cache_creation_input_tokens: 250,
                },
                metadata: {},
                api_key_breakdown: {},
              },
            },
            model_groups: {},
            mcp_servers: {},
            providers: {},
            api_keys: {},
            entities: {},
          },
        },
      ],
    };

    const result = processActivityData(unsortedDailyActivity, "models");

    expect(result["gpt-4"].daily_data[0].date).toBe("2025-01-01");
    expect(result["gpt-4"].daily_data[1].date).toBe("2025-01-03");
  });

  it("should process api_key_breakdown for models", () => {
    const dailyActivityWithBreakdown: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-01",
          metrics: {
            spend: 100.5,
            prompt_tokens: 30000,
            completion_tokens: 20000,
            total_tokens: 50000,
            api_requests: 100,
            successful_requests: 95,
            failed_requests: 5,
            cache_read_input_tokens: 1000,
            cache_creation_input_tokens: 500,
          },
          breakdown: {
            models: {
              "gpt-4": {
                metrics: {
                  spend: 100.5,
                  prompt_tokens: 30000,
                  completion_tokens: 20000,
                  total_tokens: 50000,
                  api_requests: 100,
                  successful_requests: 95,
                  failed_requests: 5,
                  cache_read_input_tokens: 1000,
                  cache_creation_input_tokens: 500,
                },
                metadata: {},
                api_key_breakdown: {
                  "key-1": {
                    metrics: {
                      spend: 60.0,
                      prompt_tokens: 18000,
                      completion_tokens: 12000,
                      total_tokens: 30000,
                      api_requests: 60,
                      successful_requests: 57,
                      failed_requests: 3,
                      cache_read_input_tokens: 600,
                      cache_creation_input_tokens: 300,
                    },
                    metadata: {
                      key_alias: "test-key-1",
                      team_id: "team1",
                      user_id: "owner-id-1",
                      user_email: "owner-1@example.com",
                    },
                  },
                  "key-2": {
                    metrics: {
                      spend: 40.5,
                      prompt_tokens: 12000,
                      completion_tokens: 8000,
                      total_tokens: 20000,
                      api_requests: 40,
                      successful_requests: 38,
                      failed_requests: 2,
                      cache_read_input_tokens: 400,
                      cache_creation_input_tokens: 200,
                    },
                    metadata: {
                      key_alias: "test-key-2",
                      team_id: "team2",
                      user_id: "owner-id-2",
                    },
                  },
                },
              },
            },
            model_groups: {},
            mcp_servers: {},
            providers: {},
            api_keys: {},
            entities: {},
          },
        },
      ],
    };

    const result = processActivityData(dailyActivityWithBreakdown, "models");
  });

  it("should return empty object when results array is empty", () => {
    const result = processActivityData({ results: [] }, "models");
    expect(result).toEqual({});
  });

  it("should populate top_models for api_keys when models breakdown contains api_key_breakdown for that key", () => {
    const dailyActivityWithModelsForKey: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-01",
          metrics: EMPTY_SPEND_METRICS,
          breakdown: {
            models: {
              "gpt-4": {
                metrics: EMPTY_SPEND_METRICS,
                metadata: {},
                api_key_breakdown: {
                  "api-key-hash-1": {
                    metrics: {
                      spend: 60.0,
                      prompt_tokens: 18000,
                      completion_tokens: 12000,
                      total_tokens: 30000,
                      api_requests: 60,
                      successful_requests: 57,
                      failed_requests: 3,
                      cache_read_input_tokens: 0,
                      cache_creation_input_tokens: 0,
                    },
                    metadata: { key_alias: "key-alias-1", team_id: "team1" },
                  },
                },
              },
            },
            model_groups: {},
            mcp_servers: {},
            providers: {},
            api_keys: {
              "api-key-hash-1": {
                metrics: {
                  spend: 60.0,
                  prompt_tokens: 18000,
                  completion_tokens: 12000,
                  total_tokens: 30000,
                  api_requests: 60,
                  successful_requests: 57,
                  failed_requests: 3,
                  cache_read_input_tokens: 0,
                  cache_creation_input_tokens: 0,
                },
                metadata: { key_alias: "key-alias-1", team_id: "team1" },
              },
            },
            entities: {},
          },
        },
      ],
    };

    const result = processActivityData(dailyActivityWithModelsForKey, "api_keys", MOCK_TEAMS);

    expect(result["api-key-hash-1"].top_models).toHaveLength(1);
    expect(result["api-key-hash-1"].top_models[0].model).toBe("gpt-4");
    expect(result["api-key-hash-1"].top_models[0].spend).toBe(60.0);
    expect(result["api-key-hash-1"].top_models[0].requests).toBe(60);
  });

  it("should not process api_key_breakdown when key is api_keys", () => {
    const dailyActivityWithBreakdown: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-01",
          metrics: {
            spend: 100.5,
            prompt_tokens: 30000,
            completion_tokens: 20000,
            total_tokens: 50000,
            api_requests: 100,
            successful_requests: 95,
            failed_requests: 5,
            cache_read_input_tokens: 1000,
            cache_creation_input_tokens: 500,
          },
          breakdown: {
            models: {},
            model_groups: {},
            mcp_servers: {},
            providers: {},
            api_keys: {
              "key-1": {
                metrics: {
                  spend: 50.25,
                  prompt_tokens: 15000,
                  completion_tokens: 10000,
                  total_tokens: 25000,
                  api_requests: 50,
                  successful_requests: 47,
                  failed_requests: 3,
                  cache_read_input_tokens: 500,
                  cache_creation_input_tokens: 250,
                },
                metadata: {
                  key_alias: "test-key-1",
                  team_id: "team1",
                },
              },
            },
            entities: {},
          },
        },
      ],
    };

    const result = processActivityData(dailyActivityWithBreakdown, "api_keys", MOCK_TEAMS);
  });

  it("should handle missing cache tokens gracefully", () => {
    const dailyActivityWithoutCache: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-01",
          metrics: {
            spend: 100.5,
            prompt_tokens: 30000,
            completion_tokens: 20000,
            total_tokens: 50000,
            api_requests: 100,
            successful_requests: 95,
            failed_requests: 5,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
          },
          breakdown: {
            models: {
              "gpt-4": {
                metrics: {
                  spend: 100.5,
                  prompt_tokens: 30000,
                  completion_tokens: 20000,
                  total_tokens: 50000,
                  api_requests: 100,
                  successful_requests: 95,
                  failed_requests: 5,
                  cache_read_input_tokens: 0,
                  cache_creation_input_tokens: 0,
                },
                metadata: {},
                api_key_breakdown: {},
              },
            },
            model_groups: {},
            mcp_servers: {},
            providers: {},
            api_keys: {},
            entities: {},
          },
        },
      ],
    };

    const result = processActivityData(dailyActivityWithoutCache, "models");

    expect(result["gpt-4"].total_cache_read_input_tokens).toBe(0);
    expect(result["gpt-4"].total_cache_creation_input_tokens).toBe(0);
  });

  it("should handle empty breakdown gracefully", () => {
    const emptyDailyActivity: { results: DailyData[] } = {
      results: [
        {
          date: "2025-01-01",
          metrics: {
            spend: 0,
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            api_requests: 0,
            successful_requests: 0,
            failed_requests: 0,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
          },
          breakdown: EMPTY_BREAKDOWN,
        },
      ],
    };

    const result = processActivityData(emptyDailyActivity, "models");

    expect(result).toEqual({});
  });

  it("sums response time per model and derives a per-day average over timed requests", () => {
    const dayWithModel = (date: string, metrics: Partial<typeof EMPTY_SPEND_METRICS> & Record<string, number>) =>
      createMockDailyData(date, EMPTY_SPEND_METRICS, {
        ...EMPTY_BREAKDOWN,
        models: {
          "gpt-5.5": { metrics: { ...EMPTY_SPEND_METRICS, ...metrics }, metadata: {}, api_key_breakdown: {} },
        },
      });
    const fourTimedRequests = {
      api_requests: 4,
      successful_requests: 4,
      total_response_time_ms: 6000,
      timed_requests: 4,
    };
    const oneTimedOneFailed = {
      api_requests: 2,
      successful_requests: 1,
      failed_requests: 1,
      total_response_time_ms: 500,
      timed_requests: 1,
    };
    const onlyFailures = { api_requests: 1, successful_requests: 0, failed_requests: 1 };
    const activity: { results: DailyData[] } = {
      results: [
        dayWithModel("2025-01-02", fourTimedRequests),
        dayWithModel("2025-01-01", oneTimedOneFailed),
        dayWithModel("2025-01-03", onlyFailures),
      ],
    };

    const result = processActivityData(activity, "models");

    expect(result["gpt-5.5"].total_response_time_ms).toBe(6500);
    expect(result["gpt-5.5"].total_timed_requests).toBe(5);
    expect(result["gpt-5.5"].daily_data.map((day) => day.metrics.avg_response_time_ms)).toEqual([500, 1500, null]);
  });

  it("treats rollups written before response time existed as zero timed requests", () => {
    const activity: { results: DailyData[] } = {
      results: [
        createMockDailyData("2025-01-01", EMPTY_SPEND_METRICS, {
          ...EMPTY_BREAKDOWN,
          models: {
            "gpt-5.5": {
              metrics: { ...EMPTY_SPEND_METRICS, api_requests: 3, successful_requests: 3 },
              metadata: {},
              api_key_breakdown: {},
            },
          },
        }),
      ],
    };

    const result = processActivityData(activity, "models");

    expect(result["gpt-5.5"].total_response_time_ms).toBe(0);
    expect(result["gpt-5.5"].total_timed_requests).toBe(0);
    expect(result["gpt-5.5"].daily_data[0].metrics.avg_response_time_ms).toBeNull();
  });
});

describe("ActivityMetrics response time", () => {
  const timedModel = createMockModelActivityData("GPT-5.5", {
    total_response_time_ms: 6000,
    total_timed_requests: 4,
    daily_data: [
      {
        date: "2025-01-01",
        metrics: {
          prompt_tokens: 10,
          completion_tokens: 5,
          total_tokens: 15,
          api_requests: 3,
          spend: 1,
          successful_requests: 3,
          failed_requests: 0,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
          avg_response_time_ms: 2000,
        },
      },
      {
        date: "2025-01-02",
        metrics: {
          prompt_tokens: 10,
          completion_tokens: 5,
          total_tokens: 15,
          api_requests: 1,
          spend: 1,
          successful_requests: 1,
          failed_requests: 0,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
          avg_response_time_ms: 1000,
        },
      },
    ],
  });

  it("shows the model's average response time in the summary card and the collapsed header", () => {
    render(<ActivityMetrics modelMetrics={{ "gpt-5.5": timedModel }} />);

    expect(screen.getByText("Avg Response Time")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "1.50s" })).toBeInTheDocument();
    expect(screen.getByText("over 4 timed successful requests")).toBeInTheDocument();
    expect(screen.getByText("1.50s avg response")).toBeInTheDocument();
  });

  it("renders the per-day response time chart with duration-formatted axis ticks", () => {
    render(<ActivityMetrics modelMetrics={{ "gpt-5.5": timedModel }} />);

    expect(screen.getByText("Avg Response Time per day")).toBeInTheDocument();
    expect(screen.getByText("Avg Response Time Ms")).toBeInTheDocument();
    expect(screen.getAllByText(/^\d+(\.\d+)?(ms|s)$/).length).toBeGreaterThan(1);
  });

  it("labels the chart tooltip with the readable series name and a formatted duration", () => {
    const payload = [
      { dataKey: "metrics.avg_response_time_ms", value: 1500, color: "#f59e0b", payload: timedModel.daily_data[0] },
    ] as NonNullable<ChartTooltipProps["payload"]>;
    render(<ResponseTimeTooltip active={true} payload={payload} label="2025-01-01" />);

    expect(screen.getByText("Avg Response Time Ms")).toBeInTheDocument();
    expect(screen.getByText("1.50s")).toBeInTheDocument();
    expect(screen.queryByText("metrics.avg_response_time_ms")).not.toBeInTheDocument();
  });

  it("shows a dash and no response time chart when the model has no timed requests", () => {
    render(<ActivityMetrics modelMetrics={{ "gpt-5.5": createMockModelActivityData("GPT-5.5") }} />);

    expect(screen.getByText("Avg Response Time")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "-" })).toBeInTheDocument();
    expect(screen.getByText("over 0 timed successful requests")).toBeInTheDocument();
    expect(screen.queryByText(/avg response$/)).not.toBeInTheDocument();
    expect(screen.queryByText("Avg Response Time per day")).not.toBeInTheDocument();
    expect(screen.queryByText("Avg Response Time Ms")).not.toBeInTheDocument();
  });
});

describe("formatKeyLabel", () => {
  it("should return key_alias when no team_id is present", () => {
    const modelData = createMockKeyMetricWithMetadata({
      key_alias: "test-key",
      team_id: null,
    });

    const result = formatKeyLabel(modelData, "test-key", MOCK_TEAMS);
    expect(result).toBe("test-key");
  });

  it("should return key_alias with team alias when team_id matches", () => {
    const modelData = createMockKeyMetricWithMetadata({
      key_alias: "test-key",
      team_id: "team1",
    });

    const result = formatKeyLabel(modelData, "test-key", MOCK_TEAMS);
    expect(result).toBe("test-key (team: Test Team 1)");
  });

  it("should return key_alias with team_id when team is not found", () => {
    const modelData = createMockKeyMetricWithMetadata({
      key_alias: "test-key",
      team_id: "nonexistent-team",
    });

    const result = formatKeyLabel(modelData, "test-key", MOCK_TEAMS);
    expect(result).toBe("test-key (team_id: nonexistent-team)");
  });

  it("should use key-hash fallback when key_alias is null", () => {
    const modelData = createMockKeyMetricWithMetadata({
      key_alias: null,
      team_id: "team1",
    });

    const result = formatKeyLabel(modelData, "actual-key", MOCK_TEAMS);
    expect(result).toBe("key-hash-actual-key (team: Test Team 1)");
  });

  it("should use user_email when key_alias is null", () => {
    const modelData = createMockKeyMetricWithMetadata({
      key_alias: null,
      team_id: "team1",
      user_email: "alice@example.com",
    });

    const result = formatKeyLabel(modelData, "actual-key", MOCK_TEAMS);
    expect(result).toBe("alice@example.com (team: Test Team 1)");
  });

  it("should return key_alias with team_id when teams array is empty", () => {
    const modelData = createMockKeyMetricWithMetadata({
      key_alias: "my-key",
      team_id: "team1",
    });

    const result = formatKeyLabel(modelData, "my-key", []);
    expect(result).toBe("my-key (team_id: team1)");
  });
});

describe("ActivityMetrics prompt cache hit rate", () => {
  const weightedCacheOverrides: Partial<ModelActivityData> = {
    prompt_tokens: 10000,
    completion_tokens: 25000,
    total_tokens: 35000,
    total_cache_read_input_tokens: 5450,
    total_cache_creation_input_tokens: 400,
    daily_data: [
      {
        date: "2026-12-01",
        metrics: {
          prompt_tokens: 1000,
          completion_tokens: 5000,
          total_tokens: 6000,
          api_requests: 10,
          spend: 1.5,
          successful_requests: 10,
          failed_requests: 0,
          cache_read_input_tokens: 950,
          cache_creation_input_tokens: 100,
        },
      },
      {
        date: "2026-12-02",
        metrics: {
          prompt_tokens: 9000,
          completion_tokens: 20000,
          total_tokens: 29000,
          api_requests: 20,
          spend: 4.5,
          successful_requests: 20,
          failed_requests: 0,
          cache_read_input_tokens: 4500,
          cache_creation_input_tokens: 300,
        },
      },
    ],
  };
  const weightedCacheModel = createMockModelActivityData("claude-sonnet-4", weightedCacheOverrides);

  it("keeps the token view by default and switches to daily hit rate % in the same panel", () => {
    render(<ModelSection modelName="claude-sonnet-4" metrics={weightedCacheModel} />);

    expect(screen.getByText("Cache Hit Rate: 54.5%")).toBeInTheDocument();
    expect(screen.getByText("Cache Read Input Tokens")).toBeInTheDocument();
    expect(screen.queryByText(PROMPT_CACHE_HIT_RATE_FORMULA)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("radio", { name: "Hit Rate %" }));

    expect(screen.getByText(PROMPT_CACHE_HIT_RATE_FORMULA)).toBeInTheDocument();
    expect(screen.getByText("Cache Hit Rate")).toBeInTheDocument();
    expect(screen.queryByText("Cache Read Input Tokens")).not.toBeInTheDocument();
    expect(screen.getAllByText(/^\d+(\.\d+)?%$/).length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole("radio", { name: "Tokens" }));

    expect(screen.getByText("Cache Read Input Tokens")).toBeInTheDocument();
    expect(screen.queryByText(PROMPT_CACHE_HIT_RATE_FORMULA)).not.toBeInTheDocument();
  });

  it("shows No data for zero input tokens in both the summary and hit rate view", () => {
    const zeroInputOverrides: Partial<ModelActivityData> = {
      prompt_tokens: 0,
      completion_tokens: 0,
      total_tokens: 0,
      total_cache_read_input_tokens: 0,
      total_cache_creation_input_tokens: 0,
      daily_data: [
        {
          date: "2026-12-01",
          metrics: {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            api_requests: 2,
            spend: 0,
            successful_requests: 2,
            failed_requests: 0,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
          },
        },
      ],
    };
    const zeroInputModel = createMockModelActivityData("gpt-5", zeroInputOverrides);

    render(<ModelSection modelName="gpt-5" metrics={zeroInputModel} />);

    expect(screen.getByText("Cache Hit Rate: No data")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: "Hit Rate %" }));
    expect(screen.getByText("No data")).toBeInTheDocument();
  });

  it("renders dots for isolated valid days separated by a zero-input day", () => {
    const gappedSeriesOverrides: Partial<ModelActivityData> = {
      prompt_tokens: 2000,
      completion_tokens: 500,
      total_tokens: 2500,
      total_cache_read_input_tokens: 1000,
      total_cache_creation_input_tokens: 200,
      daily_data: [
        {
          date: "2026-12-01",
          metrics: {
            prompt_tokens: 1000,
            completion_tokens: 250,
            total_tokens: 1250,
            api_requests: 5,
            spend: 1,
            successful_requests: 5,
            failed_requests: 0,
            cache_read_input_tokens: 400,
            cache_creation_input_tokens: 100,
          },
        },
        {
          date: "2026-12-02",
          metrics: {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            api_requests: 1,
            spend: 0,
            successful_requests: 1,
            failed_requests: 0,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
          },
        },
        {
          date: "2026-12-03",
          metrics: {
            prompt_tokens: 1000,
            completion_tokens: 250,
            total_tokens: 1250,
            api_requests: 5,
            spend: 1,
            successful_requests: 5,
            failed_requests: 0,
            cache_read_input_tokens: 600,
            cache_creation_input_tokens: 100,
          },
        },
      ],
    };
    const gappedModel = createMockModelActivityData("claude-sonnet-4", gappedSeriesOverrides);

    const { container } = render(<ModelSection modelName="claude-sonnet-4" metrics={gappedModel} />);

    expect(screen.getByText("Cache Hit Rate: 50.0%")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: "Hit Rate %" }));

    expect(screen.getByText(PROMPT_CACHE_HIT_RATE_FORMULA)).toBeInTheDocument();
    expect(container.querySelectorAll(".recharts-line-dots circle").length).toBe(2);
  });

  it("renders reads, writes, total input, and plain-language formula in the hit rate tooltip", () => {
    const payload = [
      {
        dataKey: "cache_hit_rate",
        value: 54.5,
        color: "#06b6d4",
        payload: {
          date: "2026-12-01",
          cache_hit_rate: 54.5,
          cache_read_input_tokens: 5450,
          cache_creation_input_tokens: 400,
          prompt_tokens: 10000,
        },
      },
    ] as unknown as NonNullable<ChartTooltipProps["payload"]>;

    render(<CacheHitRateTooltip active={true} payload={payload} label="2026-12-01" />);

    expect(screen.getByText("2026-12-01")).toBeInTheDocument();
    expect(screen.getByText("54.5%")).toBeInTheDocument();
    expect(screen.getByText("5,450 tokens")).toBeInTheDocument();
    expect(screen.getByText("400 tokens")).toBeInTheDocument();
    expect(screen.getByText("10,000 tokens")).toBeInTheDocument();
    expect(screen.getByText(PROMPT_CACHE_HIT_RATE_FORMULA)).toBeInTheDocument();
  });

  it("renders No data in the hit rate tooltip when total input is zero", () => {
    const payload = [
      {
        dataKey: "cache_hit_rate",
        value: null,
        color: "#06b6d4",
        payload: {
          date: "2026-12-02",
          cache_hit_rate: null,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
          prompt_tokens: 0,
        },
      },
    ] as unknown as NonNullable<ChartTooltipProps["payload"]>;

    render(<CacheHitRateTooltip active={true} payload={payload} label="2026-12-02" />);

    expect(screen.getByText("No data")).toBeInTheDocument();
    expect(screen.getByText("Total Input")).toBeInTheDocument();
  });
});
