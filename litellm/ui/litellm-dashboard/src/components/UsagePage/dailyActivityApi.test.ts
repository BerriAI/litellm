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
      .fn<(page: number) => Promise<DailyActivityAggregatedResponse>>()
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

  it("rejects overlapping days when the page count is unchanged", async () => {
    const day = { date: "2026-01-04", metrics: { ...metrics, spend: 11, ptu_hours: 1 } };
    const metadata = { ...EMPTY_DAILY_ACTIVITY_METADATA, total_pages: 2, total_ptu_hours: 1 };
    const fetchPage = vi
      .fn<(page: number) => Promise<DailyActivityAggregatedResponse>>()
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

  it("rejects a failed later page instead of exposing partial spend", async () => {
    const fetchPage = vi
      .fn<(page: number) => Promise<DailyActivityAggregatedResponse>>()
      .mockResolvedValueOnce({
        results: [],
        metadata: { ...EMPTY_DAILY_ACTIVITY_METADATA, total_pages: 2, has_more: true },
      })
      .mockRejectedValueOnce(new Error("request failed"));

    await expect(fetchDailyActivityPages(fetchPage)).rejects.toThrow("request failed");
  });
});
