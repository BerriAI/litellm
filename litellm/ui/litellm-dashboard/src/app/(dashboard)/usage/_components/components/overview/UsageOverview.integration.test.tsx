import { screen, within } from "@testing-library/react";
import { renderWithProviders as render } from "@/../tests/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { DailyData, SpendMetrics } from "@/components/UsagePage/types";
import UsageOverview from "./UsageOverview";

const metrics: SpendMetrics = {
  spend: 9,
  total_tokens: 800,
  prompt_tokens: 600,
  completion_tokens: 200,
  api_requests: 3,
  successful_requests: 3,
  failed_requests: 0,
  cache_read_input_tokens: 0,
  cache_creation_input_tokens: 0,
};
const results: DailyData[] = [
  {
    date: "2026-01-01",
    metrics,
    breakdown: {
      model_groups: { "research-model": { metrics, metadata: {}, api_key_breakdown: {} } },
      models: {},
      mcp_servers: {},
      providers: {},
      api_keys: {},
      entities: {},
    },
  },
];
const totals = {
  spend: 9,
  requests: 3,
  successful: 3,
  failed: 0,
  tokens: 800,
  inputTokens: 600,
  outputTokens: 200,
  cacheReadTokens: 0,
  cacheWriteTokens: 0,
  avgCostPerRequest: 3,
  avgLatencyMs: null,
  successRate: 100,
};

describe("UsageOverview", () => {
  it("keeps KPI selection, trend controls, and the separate model ranking synchronized", async () => {
    const user = userEvent.setup();
    const openModels = vi.fn();
    render(
      <UsageOverview
        results={results}
        totals={totals}
        loading={false}
        requestCountsPending={false}
        onOpenModels={openModels}
        onOpenKeys={vi.fn()}
        onOpenUsers={vi.fn()}
        subscriptionCosts={null}
        topKeys={null}
        topUsers={null}
        topAgents={null}
        gatewayByEndpoint={null}
        providerBreakdown={null}
      />,
    );
    expect(within(screen.getByRole("listitem")).getByText("$9.00")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Total Tokens/ }));
    expect(within(screen.getByRole("listitem")).getByText("800")).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Tokens" })).toBeChecked();
    await user.click(screen.getByRole("radio", { name: "Requests" }));
    expect(within(screen.getByRole("listitem")).getByText("3")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Total Requests/ })).toHaveAttribute("aria-pressed", "true");
    await user.click(screen.getByRole("button", { name: "View all models" }));
    expect(openModels).toHaveBeenCalledOnce();
  });

  it("puts subscription costs below every usage breakdown", () => {
    render(
      <UsageOverview
        results={results}
        totals={totals}
        loading={false}
        requestCountsPending={false}
        onOpenModels={vi.fn()}
        onOpenKeys={vi.fn()}
        onOpenUsers={vi.fn()}
        subscriptionCosts={<div>subscription costs</div>}
        topKeys={<div>top keys</div>}
        topUsers={<div>top users</div>}
        topAgents={<div>top agents</div>}
        gatewayByEndpoint={<div>gateway endpoints</div>}
        providerBreakdown={<div>provider spend</div>}
      />,
    );
    const subscriptionCosts = screen.getByText("subscription costs");
    ["top agents", "top keys", "top users", "provider spend", "gateway endpoints"].forEach((label) => {
      expect(screen.getByText(label).compareDocumentPosition(subscriptionCosts)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    });
  });
});
