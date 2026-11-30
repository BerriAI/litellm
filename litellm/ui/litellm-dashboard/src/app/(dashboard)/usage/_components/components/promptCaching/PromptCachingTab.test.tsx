import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { DailyData } from "@/components/UsagePage/types";
import PromptCachingTab from "./PromptCachingTab";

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

vi.mock("../overview/Primitives", () => ({
  PANEL_INSET_X: "",
  ChartSkeleton: () => <div data-testid="chart-skeleton" />,
  Panel: ({ title, children, action }: { title: React.ReactNode; children: React.ReactNode; action?: React.ReactNode }) => (
    <section>
      <h2>{title}</h2>
      {action}
      {children}
    </section>
  ),
  Segmented: ({
    options,
    onChange,
  }: {
    options: readonly { value: string; label: string }[];
    onChange: (value: string) => void;
  }) => (
    <div>
      {options.map((opt) => (
        <button key={opt.value} type="button" onClick={() => onChange(opt.value)}>
          {opt.label}
        </button>
      ))}
    </div>
  ),
  Sparkline: () => <div data-testid="sparkline" />,
  Stat: ({ label, value }: { label: string; value: React.ReactNode }) => (
    <div>
      <span>{label}</span>
      <span>{value}</span>
    </div>
  ),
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
              metadata: { key_alias: "prod-search-agent" },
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

describe("PromptCachingTab", () => {
  it("opens the diagnostic dialog popup when clicking a model bar and renders provider logos", () => {
    render(
      <PromptCachingTab
        results={sampleResults}
        loading={false}
        thresholdPct={20}
        onThresholdChange={vi.fn()}
      />,
    );

    expect(screen.getAllByTestId("provider-logo-gemini").length).toBeGreaterThan(0);
    expect(screen.getAllByTestId("provider-logo-anthropic").length).toBeGreaterThan(0);

    const inspectButtons = screen.getAllByRole("button", { name: "usage.pageView.promptCaching.inspect" });
    fireEvent.click(inspectButtons[0]);

    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText("prod-search-agent")).toBeInTheDocument();
    expect(screen.getByText(/model: gemini\/gemini-hydrogen/)).toBeInTheDocument();
  });

  it("adjusts the alert threshold when using keyboard controls on the bar chart threshold slider", () => {
    const onThresholdChange = vi.fn();
    render(
      <PromptCachingTab
        results={sampleResults}
        loading={false}
        thresholdPct={20}
        onThresholdChange={onThresholdChange}
      />,
    );

    const slider = screen.getByRole("slider", { name: "usage.pageView.promptCaching.dragThresholdAria" });
    expect(slider).toHaveAttribute("aria-valuenow", "20");

    fireEvent.keyDown(slider, { key: "ArrowRight" });
    expect(onThresholdChange).toHaveBeenCalledWith(25);

    fireEvent.keyDown(slider, { key: "ArrowLeft" });
    expect(onThresholdChange).toHaveBeenCalledWith(15);
  });
});
