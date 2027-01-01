import React from "react";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { apiClient, getGeneralSettingsCall, modelCostMap } from "@/components/networking";
import type { DailyData } from "@/components/UsagePage/types";
import { renderWithProviders, testQueryClient } from "../../../../../../../tests/test-utils";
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

vi.mock("@/components/networking", () => ({
  apiClient: { get: vi.fn() },
  getGeneralSettingsCall: vi.fn(),
  modelCostMap: vi.fn(),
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

const settingsLabel = "usage.pageView.promptCaching.dialogClaudeSettingsLink";
const docsLabel = "usage.pageView.promptCaching.dialogSetupLink";
const claudeLabel = "claude-sonnet-5-5";
const claudeDeployment = (model: string, catalogProvider: string, supportsCaching: boolean | string = true) => ({
  litellm_params: { model },
  model_info: { litellm_provider: catalogProvider, supports_prompt_caching: supportsCaching },
});

function inspectClaude(accessToken: string | null = "test-token", view: "model_groups" | "models" = "model_groups") {
  const model = view === "models" ? `anthropic/${claudeLabel}` : claudeLabel;
  const deploymentView = sampleResults.map((day) => ({
    ...day,
    breakdown: { ...day.breakdown, models: { [model]: day.breakdown.model_groups[claudeLabel] } },
  }));
  renderWithProviders(
    <PromptCachingTab
      analytics={view === "models" ? computePromptCachingAnalytics(deploymentView, "models") : analytics}
      loading={false}
      thresholdPct={20}
      onThresholdChange={vi.fn()}
      claudeSettingsAccessToken={accessToken}
      dimension={view}
    />,
  );
  fireEvent.click(
    within(screen.getByRole("row", { name: new RegExp(model) })).getByRole("button", {
      name: "usage.pageView.promptCaching.inspect",
    }),
  );
}

describe("PromptCachingTab", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.resetAllMocks();
  });

  it.each([
    ["anthropic/claude-sonnet-5-5", "anthropic", true],
    ["bedrock/invoke/anthropic.claude-sonnet-5-5", "bedrock", false],
    ["bedrock/converse/us.anthropic.claude-sonnet-5-5", "bedrock_converse", false],
    ["vertex_ai/claude-sonnet-5-5", "vertex_ai-anthropic_models", true],
    ["azure_ai/claude-sonnet-5-5", "azure_ai", false],
  ])("links to settings and shows auto-injection state for %s", async (model, catalogProvider, flag) => {
    vi.mocked(apiClient.get).mockResolvedValue({ data: [claudeDeployment(model, catalogProvider)], total_count: 1 });
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([
      { field_name: "enable_anthropic_prompt_caching", field_value: flag },
    ]);

    inspectClaude();

    expect(await screen.findByRole("link", { name: settingsLabel })).toHaveAttribute(
      "href",
      "/ui/cost-optimization?tab=caching",
    );
    expect(screen.getByRole("link", { name: docsLabel })).toBeInTheDocument();
    const state = flag ? "dialogClaudeAutoInjectionOn" : "dialogClaudeAutoInjectionOff";
    expect(await screen.findByText(`usage.pageView.promptCaching.${state}`)).toBeInTheDocument();
  });

  it("links to settings for an eligible model group spanning multiple deployment pages", async () => {
    const deployment = claudeDeployment(`anthropic/${claudeLabel}`, "anthropic");
    const firstPage = { data: Array.from({ length: 50 }, () => deployment), total_count: 51, total_pages: 2 };
    const secondPage = { data: [deployment], total_count: 51, total_pages: 2 };
    vi.mocked(apiClient.get).mockImplementation(async (_path, options) =>
      options?.query?.page === 2 ? secondPage : firstPage,
    );
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([]);

    inspectClaude();

    expect(await screen.findByRole("link", { name: settingsLabel })).toBeInTheDocument();
  });

  it("resolves a provider-prefixed Anthropic model against the canonical catalog entry", async () => {
    vi.mocked(modelCostMap).mockResolvedValue({ [claudeLabel]: claudeDeployment(claudeLabel, "anthropic").model_info });
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([]);

    inspectClaude("test-token", "models");

    expect(await screen.findByRole("link", { name: settingsLabel })).toBeInTheDocument();
    expect(apiClient.get).not.toHaveBeenCalled();
  });

  it("keeps only docs for viewers who cannot review proxy-wide settings", () => {
    inspectClaude(null);

    expect(screen.getByRole("link", { name: docsLabel })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: settingsLabel })).not.toBeInTheDocument();
    expect(apiClient.get).not.toHaveBeenCalled();
  });

  it("does not offer Claude settings for a Claude-named alias backed by another model", async () => {
    const get = vi.mocked(apiClient.get).mockResolvedValue({
      data: [
        {
          litellm_params: { model: "openai/gpt-5.5" },
          model_info: { litellm_provider: "openai", supports_prompt_caching: true },
        },
      ],
      total_count: 1,
    });
    inspectClaude();
    await act(async () => {
      await get.mock.results[0].value;
    });

    expect(screen.getByRole("link", { name: docsLabel })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: settingsLabel })).not.toBeInTheDocument();
    expect(getGeneralSettingsCall).not.toHaveBeenCalled();
  });

  it.each([
    ["a separate Bedrock Mantle provider", [claudeDeployment("bedrock_mantle/anthropic.claude-sonnet-5-5", "bedrock")]],
    [
      "an OpenRouter provider override",
      [
        {
          ...claudeDeployment("claude-sonnet-5-5", "anthropic"),
          litellm_params: { model: "claude-sonnet-5-5", custom_llm_provider: "openrouter" },
        },
      ],
    ],
    [
      "a catalog label used as a routing prefix",
      [claudeDeployment("bedrock_converse/us.anthropic.claude-sonnet-5-5", "bedrock_converse")],
    ],
    [
      "a deployment that disables prompt caching",
      [claudeDeployment("anthropic/claude-sonnet-5-5", "anthropic", false)],
    ],
    [
      "a Bedrock Converse deployment that disables cache points",
      [
        {
          litellm_params: { model: "bedrock/converse/us.anthropic.claude-sonnet-5-5" },
          model_info: {
            litellm_provider: "bedrock_converse",
            supports_prompt_caching: true,
            supports_bedrock_converse_cache_point: false,
          },
        },
      ],
    ],
    ["a non-Claude model on a supported provider", [claudeDeployment("vertex_ai/gemini-hydrogen", "vertex_ai")]],
    [
      "a mixed deployment group",
      [
        claudeDeployment("anthropic/claude-sonnet-5-5", "anthropic"),
        claudeDeployment("openrouter/anthropic/claude-sonnet-5-5", "openrouter"),
      ],
    ],
  ])("keeps docs only for %s", async (_case, deployments) => {
    const get = vi.mocked(apiClient.get).mockResolvedValue({ data: deployments, total_count: deployments.length });
    inspectClaude();
    await act(async () => {
      await get.mock.results[0].value;
    });

    expect(screen.getByRole("link", { name: docsLabel })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: settingsLabel })).not.toBeInTheDocument();
    expect(getGeneralSettingsCall).not.toHaveBeenCalled();
  });

  it("keeps the settings link without claiming a state when settings cannot be read", async () => {
    const deployment = claudeDeployment("claude-sonnet-5-5", "anthropic", "true");
    vi.mocked(apiClient.get).mockResolvedValue({ data: [deployment], total_count: 1 });
    vi.mocked(getGeneralSettingsCall).mockRejectedValue(new Error("Settings unavailable"));

    inspectClaude();

    expect(await screen.findByRole("link", { name: settingsLabel })).toBeInTheDocument();
    expect(screen.queryByText(/dialogClaudeAutoInjection/)).not.toBeInTheDocument();
  });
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
