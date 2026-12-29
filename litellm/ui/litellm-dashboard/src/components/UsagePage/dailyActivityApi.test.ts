import { describe, expect, it, vi } from "vitest";
import {
  EMPTY_DAILY_ACTIVITY_METADATA,
  fetchDailyActivityPages,
  type DailyActivityAggregatedResponse,
} from "./dailyActivityApi";

describe("fetchDailyActivityPages", () => {
  const metrics = {
    api_requests: 0,
    autorouter_savings_spend: 0,
    cache_cost: 0,
    cache_creation_input_tokens: 0,
    cache_read_input_tokens: 0,
    completion_tokens: 0,
    compression_saved_tokens: 0,
    compression_savings_spend: 0,
    customer_margin_spend: 0,
    failed_requests: 0,
    flat_cost: 0,
    gateway_injected_caching_savings_spend: 0,
    guardrail_spend: 0,
    priced_cache_tokens: 0,
    prompt_caching_savings_spend: 0,
    prompt_tokens: 0,
    successful_requests: 0,
    timed_requests: 0,
    total_response_time_ms: 0,
    total_tokens: 0,
  };

  it("merges disjoint days and entity counts without summing range totals", async () => {
    const firstDay = { date: "2026-01-03", metrics: { ...metrics, spend: 11, ptu_hours: 1 } };
    const lastDay = { date: "2026-01-01", metrics: { ...metrics, spend: 22, ptu_hours: 2 } };
    const metadata = { ...EMPTY_DAILY_ACTIVITY_METADATA, total_spend: 33, total_api_keys: 3, total_pages: 3 };
    const fetchPage = vi
      .fn<(page?: number) => Promise<DailyActivityAggregatedResponse>>()
      .mockResolvedValueOnce({
        results: [firstDay],
        metadata: { ...metadata, page: 1, has_more: true, entity_total_api_keys: { a: 2 }, total_ptu_hours: 1 },
      })
      .mockResolvedValueOnce({
        results: [],
        metadata: { ...metadata, page: 2, has_more: true, entity_total_api_keys: {} },
      })
      .mockResolvedValueOnce({
        results: [lastDay],
        metadata: { ...metadata, page: 3, entity_total_api_keys: { b: 1 }, total_ptu_hours: 2 },
      });

    await expect(fetchDailyActivityPages(fetchPage)).resolves.toEqual({
      results: [firstDay, lastDay],
      metadata: { ...metadata, total_pages: 1, entity_total_api_keys: { a: 2, b: 1 }, total_ptu_hours: 3 },
    });
    expect(fetchPage.mock.calls).toEqual([[1], [2], [3]]);
  });

  it("returns the unpaged result without fetching later pages above the limit", async () => {
    const unpaged = { results: [], metadata: { ...EMPTY_DAILY_ACTIVITY_METADATA, total_spend: 42 } };
    const fetchPage = vi
      .fn<(page?: number) => Promise<DailyActivityAggregatedResponse>>()
      .mockResolvedValueOnce({
        results: [],
        metadata: { ...EMPTY_DAILY_ACTIVITY_METADATA, page: 1, total_pages: 106, has_more: true },
      })
      .mockResolvedValueOnce(unpaged);

    await expect(fetchDailyActivityPages(fetchPage)).resolves.toEqual(unpaged);
    expect(fetchPage.mock.calls).toEqual([[1], []]);
  });

  it("rejects overlapping days when the page count is unchanged", async () => {
    const day = { date: "2026-01-04", metrics: { ...metrics, spend: 11, ptu_hours: 1 } };
    const metadata = { ...EMPTY_DAILY_ACTIVITY_METADATA, total_pages: 2, total_ptu_hours: 1 };
    const fetchPage = vi
      .fn<(page?: number) => Promise<DailyActivityAggregatedResponse>>()
      .mockResolvedValueOnce({
        results: [day],
        metadata: { ...metadata, page: 1, has_more: true },
      })
      .mockResolvedValueOnce({
        results: [day],
        metadata: { ...metadata, page: 2 },
      });

    await expect(fetchDailyActivityPages(fetchPage)).rejects.toThrow(
      "Daily activity pagination changed during the request. Please retry.",
    );
  });

  it("fetches later pages in bounded batches and keeps newest-first order", async () => {
    const responseFor = (page: number): DailyActivityAggregatedResponse => ({
      results: [{ date: `2026-01-0${7 - page}`, metrics: { ...metrics, spend: page, ptu_hours: 0 } }],
      metadata: { ...EMPTY_DAILY_ACTIVITY_METADATA, page, total_pages: 6, has_more: page < 6 },
    });
    const secondPage = Promise.withResolvers<DailyActivityAggregatedResponse>();
    const fetchPage = vi.fn((page = 1) => (page === 2 ? secondPage.promise : Promise.resolve(responseFor(page))));

    const result = fetchDailyActivityPages(fetchPage);
    await Promise.resolve();

    expect(fetchPage.mock.calls).toEqual([[1], [2], [3], [4]]);
    secondPage.resolve(responseFor(2));
    expect((await result).results.map((day) => day.date)).toEqual([
      "2026-01-06",
      "2026-01-05",
      "2026-01-04",
      "2026-01-03",
      "2026-01-02",
      "2026-01-01",
    ]);
  });

  it("rejects a failed later page instead of exposing partial spend", async () => {
    const fetchPage = vi
      .fn<(page?: number) => Promise<DailyActivityAggregatedResponse>>()
      .mockResolvedValueOnce({
        results: [],
        metadata: { ...EMPTY_DAILY_ACTIVITY_METADATA, total_pages: 2, has_more: true },
      })
      .mockRejectedValueOnce(new Error("request failed"));

    await expect(fetchDailyActivityPages(fetchPage)).rejects.toThrow("request failed");
  });
});
