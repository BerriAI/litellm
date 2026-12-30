import { getUiSettings } from "@/components/networking";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import React, { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import { usePromptCacheAlertsEnabled, useSpendReconciliationEnabled } from "./useExperimentalCostFeatures";
import { useUISettings } from "./useUISettings";

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "http://localhost",
  getUiSettings: vi.fn(),
}));

describe("experimental cost feature hooks", () => {
  it.each([
    [{ values: { enable_spend_reconciliation: true, enable_prompt_cache_alerts: true } }, [true, true]],
    [{ values: { enable_spend_reconciliation: true, enable_prompt_cache_alerts: false } }, [true, false]],
    [{ values: { enable_spend_reconciliation: false, enable_prompt_cache_alerts: true } }, [false, true]],
    [{ values: { enable_spend_reconciliation: "true", enable_prompt_cache_alerts: "true" } }, [false, false]],
    [{ values: {} }, [false, false]],
  ])("reads %j as reconciliation and prompt cache alerts %j", async (settings, enabled) => {
    vi.mocked(getUiSettings).mockResolvedValue(settings);
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: ReactNode }) =>
      React.createElement(QueryClientProvider, { client: queryClient }, children);
    const { result } = renderHook(
      () => ({
        enabled: [useSpendReconciliationEnabled(), usePromptCacheAlertsEnabled()],
        query: useUISettings(),
      }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.query.isSuccess).toBe(true));
    expect(result.current.enabled).toEqual(enabled);
  });
});
