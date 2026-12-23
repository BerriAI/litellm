import { fireEvent, render, screen } from "@testing-library/react";
import React from "react";
import { beforeAll, describe, expect, it } from "vitest";
import type { ChartTooltipProps } from "@/components/shared/charts";
import { ModelSection } from "@/components/activity_metrics";
import { PROMPT_CACHE_HIT_RATE_FORMULA } from "../cacheMetrics";
import type { ModelActivityData } from "../types";
import { CacheHitRateTooltip } from "./PromptCachingPanel";

beforeAll(() => {
  if (typeof window !== "undefined" && !window.ResizeObserver) {
    window.ResizeObserver = class ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver;
  }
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
  daily_data: [],
  ...overrides,
});

describe("PromptCachingPanel integration", () => {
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
