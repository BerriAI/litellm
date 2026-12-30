import { fireEvent, screen, waitFor } from "@testing-library/react";
import type { OnUrlUpdateFunction } from "nuqs/adapters/testing";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../../../tests/test-utils";

import type { components } from "@/lib/http/schema";
import type { KeySpendActivityRow } from "@/components/UsagePage/dailyActivityApi";
import { EMPTY_DAILY_ACTIVITY_METADATA } from "@/components/UsagePage/dailyActivityApi";
import type { DailyData, SpendMetrics } from "@/components/UsagePage/types";
import type { DailyActivityRange } from "./useDailyActivityRange";

const mockCacheLeakageKeysCall = vi.fn();

vi.mock("@/components/networking", () => ({
  cacheLeakageKeysCall: (...args: unknown[]) => mockCacheLeakageKeysCall(...args),
}));

vi.mock("@/components/shared/advanced_date_picker", () => ({
  __esModule: true,
  default: () => <div data-testid="date-picker" />,
}));

import CacheLeakageCard from "./CacheLeakageCard";

const baseMetrics = (overrides: Partial<SpendMetrics>): components["schemas"]["SpendMetrics"] => ({
  spend: 0,
  flat_cost: 0,
  prompt_tokens: 0,
  completion_tokens: 0,
  total_tokens: 0,
  api_requests: 0,
  successful_requests: 0,
  failed_requests: 0,
  cache_read_input_tokens: 0,
  cache_creation_input_tokens: 0,
  compression_saved_tokens: 0,
  compression_savings_spend: 0,
  prompt_caching_savings_spend: 0,
  gateway_injected_caching_savings_spend: 0,
  autorouter_savings_spend: 0,
  guardrail_spend: 0,
  total_response_time_ms: 0,
  timed_requests: 0,
  ...overrides,
});

const keyRow = (hash: string, alias: string, metrics: Partial<SpendMetrics>): KeySpendActivityRow => ({
  api_key: hash,
  metrics: baseMetrics(metrics),
  metadata: { key_alias: alias, team_id: null },
});

const dayWithModels = (date: string, models: Record<string, Partial<SpendMetrics>>): DailyData => ({
  date,
  metrics: baseMetrics({}),
  breakdown: {
    models: {},
    model_groups: Object.fromEntries(
      Object.entries(models).map(([name, m]) => [
        name,
        { metrics: baseMetrics(m), metadata: {}, api_key_breakdown: {} },
      ]),
    ),
    mcp_servers: {},
    providers: {},
    api_keys: {},
    entities: {},
  },
});

interface UrlOptions {
  searchParams?: string;
  onUrlUpdate?: OnUrlUpdateFunction;
}

const renderWith = (results: DailyData[], overrides: Partial<DailyActivityRange> = {}, url: UrlOptions = {}) =>
  renderWithProviders(
    <CacheLeakageCard
      activity={{
        dateValue: {},
        onDateChange: vi.fn(),
        results,
        metadata: EMPTY_DAILY_ACTIVITY_METADATA,
        loading: false,
        failed: false,
        scope: {
          accessToken: "test-token",
          startTime: new Date(2025, 0, 1),
          endTime: new Date(2025, 0, 31),
          userId: null,
          apiKey: null,
        },
        ...overrides,
      }}
    />,
    url,
  );

const serveTwoKeys = () =>
  mockCacheLeakageKeysCall.mockResolvedValue({
    api_keys: [
      keyRow("hash-a", "alpha", {
        prompt_tokens: 10000,
        cache_read_input_tokens: 9000,
        prompt_caching_savings_spend: 9.0,
      }),
      keyRow("hash-b", "bravo", {
        prompt_tokens: 500,
        cache_read_input_tokens: 50,
        prompt_caching_savings_spend: 0.05,
      }),
    ],
  });

const oneModelDay = () => [
  dayWithModels("2026-07-12", {
    "claude-sonnet-5": { prompt_tokens: 5000, cache_read_input_tokens: 1000, prompt_caching_savings_spend: 1 },
  }),
];

const firstDataRow = () => screen.getAllByRole("row")[1];

const lastUpdate = (onUrlUpdate: ReturnType<typeof vi.fn<OnUrlUpdateFunction>>) => onUrlUpdate.mock.calls.at(-1)?.[0];

describe("CacheLeakageCard", () => {
  beforeEach(() => {
    mockCacheLeakageKeysCall.mockReset();
    mockCacheLeakageKeysCall.mockResolvedValue({ api_keys: [] });
  });

  it("ranks leaking keys from the server-ranked key list and shows uncached share, reads, writes, and hit rate", async () => {
    mockCacheLeakageKeysCall.mockResolvedValue({
      api_keys: [
        keyRow("hash-caching", "caching-key", {
          prompt_tokens: 10000,
          cache_read_input_tokens: 5450,
          cache_creation_input_tokens: 2000,
        }),
        keyRow("hash-leaky", "leaky-key", { prompt_tokens: 10000, cache_read_input_tokens: 0 }),
        keyRow("hash-all-writes", "all-writes-key", {
          prompt_tokens: 4000,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 4000,
        }),
      ],
    });
    renderWith([]);

    expect(await screen.findByText("leaky-key")).toBeInTheDocument();
    expect(screen.queryByText("all-writes-key")).not.toBeInTheDocument();
    const rows = screen.getAllByRole("row");
    expect(rows[1]).toHaveTextContent("leaky-key");
    expect(rows[1]).toHaveTextContent("10,000 / 10,000");
    expect(rows[1]).toHaveTextContent("(100.0%)");
    expect(rows[1]).toHaveTextContent("0.0%");
    expect(rows[1]).toHaveTextContent("—");

    expect(rows[2]).toHaveTextContent("caching-key");
    expect(rows[2]).toHaveTextContent("2,550 / 10,000");
    expect(rows[2]).toHaveTextContent("(25.5%)");
    expect(rows[2]).toHaveTextContent("5,450");
    expect(rows[2]).toHaveTextContent("2,000");
    expect(rows[2]).toHaveTextContent("54.5%");

    expect(
      screen.getByText(/Up to 10 keys with uncached input from the top 20 candidate keys by non-cache-read input/),
    ).toBeInTheDocument();
    expect(screen.getByText("Est. potential savings")).toBeInTheDocument();
    [
      "Uncached input tokens out of total input tokens and the uncached percentage (total input minus cache reads and cache writes).",
      "Input tokens read from the provider cache in this range.",
      "Input tokens written to the provider cache in this range.",
      "Share of total input tokens read from the provider cache (cache reads ÷ total input tokens). Cache writes are shown separately and do not count as hits.",
      "Estimated savings if this uncached input used prompt caching: uncached input tokens times what your cached traffic already nets per cached token (realized cache savings, after write premiums, ÷ cache read and write tokens). Shows a dash when caching is not currently saving anything overall.",
    ].forEach((info) => expect(screen.getByLabelText(info)).toBeInTheDocument());
  });

  it("asks the server for the key ranking under the activity scope", async () => {
    renderWith([], {
      scope: {
        accessToken: "test-token",
        startTime: new Date(2025, 0, 1),
        endTime: new Date(2025, 0, 31),
        userId: "u1",
        apiKey: "hash-1",
      },
    });

    await screen.findByText("No key usage in this range.");
    expect(mockCacheLeakageKeysCall).toHaveBeenCalledWith(
      expect.objectContaining({ entityIds: ["u1"], apiKey: "hash-1", includeCurrentUtcDay: true }),
    );
  });

  it("sorts by the clicked column, worst cache hit rate first", async () => {
    mockCacheLeakageKeysCall.mockResolvedValue({
      api_keys: [
        keyRow("hash-a", "alpha", {
          prompt_tokens: 10000,
          cache_read_input_tokens: 9000,
          prompt_caching_savings_spend: 9.0,
        }),
        keyRow("hash-b", "bravo", {
          prompt_tokens: 500,
          cache_read_input_tokens: 50,
          prompt_caching_savings_spend: 0.05,
        }),
      ],
    });
    renderWith([]);

    expect(await screen.findByText("alpha")).toBeInTheDocument();
    expect(firstDataRow()).toHaveTextContent("alpha");

    fireEvent.click(screen.getByText("Cache hit rate"));
    expect(firstDataRow()).toHaveTextContent("bravo");

    fireEvent.click(screen.getByText("Cache hit rate"));
    expect(firstDataRow()).toHaveTextContent("alpha");
  });

  it("switches to the model view and shows uncached share, reads, writes, and rounded percentages", async () => {
    renderWith([
      dayWithModels("2026-07-12", {
        "claude-sonnet-5": { prompt_tokens: 5000, cache_read_input_tokens: 0 },
        "vertex_ai/gemini-2.5-pro": {
          prompt_tokens: 9000,
          cache_read_input_tokens: 3000,
          cache_creation_input_tokens: 1500,
        },
      }),
    ]);

    fireEvent.click(await screen.findByText("By model"));

    expect(screen.getByText("Cache leakage by model")).toBeInTheDocument();
    const rows = screen.getAllByRole("row");
    expect(rows[1]).toHaveTextContent("claude-sonnet-5");
    expect(rows[1]).toHaveTextContent("5,000 / 5,000");
    expect(rows[1]).toHaveTextContent("(100.0%)");

    expect(rows[2]).toHaveTextContent("vertex_ai/gemini-2.5-pro");
    expect(rows[2]).toHaveTextContent("4,500 / 9,000");
    expect(rows[2]).toHaveTextContent("(50.0%)");
    expect(rows[2]).toHaveTextContent("3,000");
    expect(rows[2]).toHaveTextContent("1,500");
    expect(rows[2]).toHaveTextContent("33.3%");
  });

  it("sorts by cache reads and cache writes columns", async () => {
    mockCacheLeakageKeysCall.mockResolvedValue({
      api_keys: [
        keyRow("hash-reader", "heavy-reader", {
          prompt_tokens: 10000,
          cache_read_input_tokens: 6000,
          cache_creation_input_tokens: 500,
        }),
        keyRow("hash-writer", "heavy-writer", {
          prompt_tokens: 10000,
          cache_read_input_tokens: 1000,
          cache_creation_input_tokens: 4000,
        }),
      ],
    });
    renderWith([]);

    expect(await screen.findByText("heavy-writer")).toBeInTheDocument();
    expect(firstDataRow()).toHaveTextContent("heavy-writer");

    fireEvent.click(screen.getByText("Cache reads"));
    expect(firstDataRow()).toHaveTextContent("heavy-reader");

    fireEvent.click(screen.getByText("Cache writes"));
    expect(firstDataRow()).toHaveTextContent("heavy-writer");
  });

  it("shows an empty state when no key used tokens in the range", async () => {
    renderWith([]);

    expect(await screen.findByText("No key usage in this range.")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("reports a load failure instead of claiming the range is empty", async () => {
    mockCacheLeakageKeysCall.mockRejectedValue(new Error("route unavailable"));
    renderWith([]);

    expect(await screen.findByText("Could not load key usage for this range.")).toBeInTheDocument();
    expect(screen.queryByText("No key usage in this range.")).not.toBeInTheDocument();
  });

  it("shows a loading state while the key ranking is in flight", () => {
    mockCacheLeakageKeysCall.mockReturnValue(new Promise(() => {}));
    renderWith([]);

    expect(screen.getByText("Loading...")).toBeInTheDocument();
  });

  describe("URL state", () => {
    it.each([
      ["a column and direction", "?leak_sort=cacheHitRatio&leak_dir=asc"],
      ["a direction on the default column when the column is unknown", "?leak_sort=spend&leak_dir=asc"],
      ["a column while ignoring an unknown ?leak_by=", "?leak_by=team&leak_sort=cacheHitRatio&leak_dir=asc"],
    ])("applies %s from the URL to the key ranking", async (_label, searchParams) => {
      serveTwoKeys();
      renderWith(oneModelDay(), {}, { searchParams });

      expect(await screen.findByText("alpha")).toBeInTheDocument();
      expect(screen.getByRole("tab", { name: "By Virtual Key", selected: true })).toBeInTheDocument();
      expect(firstDataRow()).toHaveTextContent("bravo");
    });

    it("replaces the sort in the URL and drops the direction once it is back to the column default", async () => {
      serveTwoKeys();
      const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
      renderWith([], {}, { onUrlUpdate });
      await screen.findByText("alpha");

      fireEvent.click(screen.getByText("Cache hit rate"));
      await waitFor(() => expect(lastUpdate(onUrlUpdate)?.searchParams.get("leak_sort")).toBe("cacheHitRatio"));
      expect(lastUpdate(onUrlUpdate)?.searchParams.get("leak_dir")).toBe("asc");
      expect(lastUpdate(onUrlUpdate)?.options.history).toBe("replace");

      fireEvent.click(screen.getByText("Cache hit rate"));
      await waitFor(() => expect(lastUpdate(onUrlUpdate)?.searchParams.has("leak_dir")).toBe(false));
      expect(lastUpdate(onUrlUpdate)?.searchParams.get("leak_sort")).toBe("cacheHitRatio");
      expect(firstDataRow()).toHaveTextContent("alpha");
    });

    it("opens the model view from ?leak_by=model", async () => {
      renderWith(oneModelDay(), {}, { searchParams: "?leak_by=model" });

      expect(screen.getByRole("tab", { name: "By model", selected: true })).toBeInTheDocument();
      expect(screen.getByText("Cache leakage by model")).toBeInTheDocument();
      expect(screen.getByText("claude-sonnet-5")).toBeInTheDocument();
    });

    it("replaces ?leak_by=model for the model view and drops it for the key view", async () => {
      serveTwoKeys();
      const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
      renderWith(oneModelDay(), {}, { onUrlUpdate });
      await screen.findByText("alpha");

      fireEvent.click(screen.getByRole("tab", { name: "By model" }));
      await waitFor(() => expect(lastUpdate(onUrlUpdate)?.searchParams.get("leak_by")).toBe("model"));
      expect(lastUpdate(onUrlUpdate)?.options.history).toBe("replace");
      expect(screen.getByText("claude-sonnet-5")).toBeInTheDocument();

      fireEvent.click(screen.getByRole("tab", { name: "By Virtual Key" }));
      await waitFor(() => expect(lastUpdate(onUrlUpdate)?.searchParams.has("leak_by")).toBe(false));
      expect(screen.getByText("alpha")).toBeInTheDocument();
    });
  });
});
