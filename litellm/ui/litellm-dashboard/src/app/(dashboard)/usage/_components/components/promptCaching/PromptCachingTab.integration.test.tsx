import React from "react";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { DailyData } from "@/components/UsagePage/types";
import PromptCachingTab from "./PromptCachingTab";
import { computePromptCachingAnalytics } from "./promptCachingData";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, params?: Record<string, unknown>) => {
      if (!params) return key;
      return `${key}:${JSON.stringify(params)}`;
    },
  }),
}));

vi.mock("@/components/molecules/models/ProviderLogo", () => ({
  ProviderLogo: ({ provider }: { provider: string }) => <span data-testid={`provider-logo-${provider}`} />,
}));

const sampleResults: DailyData[] = [
  {
    date: "2026-11-29",
    metrics: {
      spend: 10,
      prompt_tokens: 2_000_000,
      completion_tokens: 100_000,
      cache_read_input_tokens: 820_000,
      cache_creation_input_tokens: 50_000,
      total_tokens: 2_100_000,
      api_requests: 100,
      successful_requests: 100,
      failed_requests: 0,
      prompt_caching_savings_spend: 20,
    },
    breakdown: {
      models: {},
      model_groups: {
        "gemini-hydrogen": {
          metrics: {
            spend: 5,
            prompt_tokens: 1_000_000,
            completion_tokens: 50_000,
            cache_read_input_tokens: 20_000,
            cache_creation_input_tokens: 30_000,
            total_tokens: 1_050_000,
            api_requests: 50,
            successful_requests: 50,
            failed_requests: 0,
            prompt_caching_savings_spend: 0.5,
          },
          metadata: {},
          api_key_breakdown: {
            "key-prod": {
              metrics: {
                spend: 5,
                prompt_tokens: 1_000_000,
                completion_tokens: 50_000,
                cache_read_input_tokens: 20_000,
                cache_creation_input_tokens: 30_000,
                total_tokens: 1_050_000,
                api_requests: 50,
                successful_requests: 50,
                failed_requests: 0,
              },
              metadata: { key_alias: "prod-search-agent", team_id: null },
            },
          },
        },
        "claude-sonnet-5-5": {
          metrics: {
            spend: 5,
            prompt_tokens: 1_000_000,
            completion_tokens: 50_000,
            cache_read_input_tokens: 800_000,
            cache_creation_input_tokens: 20_000,
            total_tokens: 1_050_000,
            api_requests: 50,
            successful_requests: 50,
            failed_requests: 0,
            prompt_caching_savings_spend: 19.5,
          },
          metadata: {},
          api_key_breakdown: {},
        },
      },
      mcp_servers: {},
      api_keys: {},
      providers: {},
      entities: {},
    },
  },
];

const analytics = computePromptCachingAnalytics(sampleResults);

describe("PromptCachingTab", () => {
  it("should render the prompt caching overview and model breakdown", () => {
    render(<PromptCachingTab analytics={analytics} loading={false} thresholdPct={20} onThresholdChange={vi.fn()} />);

    expect(screen.getByRole("heading", { name: "usage.pageView.promptCaching.barChartTitle" })).toBeInTheDocument();
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getAllByTestId("provider-logo-gemini").length).toBeGreaterThan(0);
    expect(screen.getAllByTestId("provider-logo-anthropic").length).toBeGreaterThan(0);
  });

  it("should open the selected model's metrics and virtual keys from Inspect", () => {
    render(<PromptCachingTab analytics={analytics} loading={false} thresholdPct={20} onThresholdChange={vi.fn()} />);

    const modelRow = screen.getByRole("row", { name: /gemini-hydrogen/ });
    act(() => {
      fireEvent.click(within(modelRow).getByRole("button", { name: "usage.pageView.promptCaching.inspect" }));
    });

    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText("prod-search-agent")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "usage.pageView.promptCaching.dialogSetupLink" })).toHaveAttribute(
      "href",
      "https://docs.litellm.ai/docs/completion/prompt_caching",
    );
  });

  it("should adjust the alert threshold with the chart's keyboard controls", () => {
    const onThresholdChange = vi.fn();
    render(
      <PromptCachingTab
        analytics={analytics}
        loading={false}
        thresholdPct={20}
        onThresholdChange={onThresholdChange}
      />,
    );

    const slider = screen.getByRole("slider", { name: "usage.pageView.promptCaching.dragThresholdAria" });
    expect(slider).toHaveAttribute("aria-valuenow", "20");

    act(() => {
      fireEvent.keyDown(slider, { key: "ArrowRight" });
    });
    expect(onThresholdChange).toHaveBeenCalledWith(25);

    act(() => {
      fireEvent.keyDown(slider, { key: "ArrowLeft" });
    });
    expect(onThresholdChange).toHaveBeenCalledWith(15);
  });

  it("should show available models when a refreshed range no longer contains the selected provider", () => {
    const { rerender } = render(
      <PromptCachingTab analytics={analytics} loading={false} thresholdPct={20} onThresholdChange={vi.fn()} />,
    );
    act(() => {
      fireEvent.click(screen.getByRole("button", { name: "Anthropic", exact: true }));
    });
    expect(screen.queryByRole("row", { name: /gemini-hydrogen/ })).not.toBeInTheDocument();
    expect(screen.getByRole("row", { name: /claude-sonnet-5-5/ })).toBeInTheDocument();

    const onlyGemini = sampleResults.map((day) => ({
      ...day,
      breakdown: {
        ...day.breakdown,
        model_groups: { "gemini-hydrogen": day.breakdown.model_groups["gemini-hydrogen"] },
      },
    }));
    rerender(
      <PromptCachingTab
        analytics={computePromptCachingAnalytics(onlyGemini)}
        loading={false}
        thresholdPct={20}
        onThresholdChange={vi.fn()}
      />,
    );

    expect(screen.getByRole("row", { name: /gemini-hydrogen/ })).toBeInTheDocument();
    expect(screen.queryByText("usage.pageView.promptCaching.noMatchingModels")).not.toBeInTheDocument();
  });

  it("should distinguish an unavailable trend from a newly active model", () => {
    render(<PromptCachingTab analytics={analytics} loading={false} thresholdPct={20} onThresholdChange={vi.fn()} />);

    const modelRow = screen.getByRole("row", { name: /claude-sonnet-5-5/ });
    expect(within(modelRow).getByText("—")).toBeInTheDocument();
    expect(within(modelRow).queryByText(/usage.pageView.promptCaching.newDays/)).not.toBeInTheDocument();
  });
});
